package com.luminagallery.drive.ui.screens.people

import android.net.Uri
import androidx.activity.compose.BackHandler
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
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroidSize
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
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
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items as lazyRowItems
import androidx.compose.foundation.lazy.itemsIndexed as lazyRowItemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.CenterFocusStrong
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.Favorite
import androidx.compose.material.icons.rounded.FullscreenExit
import androidx.compose.material.icons.rounded.Groups
import androidx.compose.material.icons.rounded.Merge
import androidx.compose.material.icons.rounded.PersonAdd
import androidx.compose.material.icons.rounded.PersonRemove
import androidx.compose.material.icons.rounded.PersonSearch
import androidx.compose.material.icons.rounded.Pets
import androidx.compose.material.icons.rounded.PhotoCamera
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.RadioButtonUnchecked
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Star
import androidx.compose.material.icons.rounded.StarOutline
import androidx.compose.material.icons.rounded.SwapHoriz
import androidx.compose.material.icons.rounded.SwapVert
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material.icons.rounded.ZoomIn
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import coil3.compose.AsyncImage
import coil3.request.ImageRequest
import coil3.request.crossfade
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.LocalGalleryImageLoader
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.DriveThumbnailRequest
import com.luminagallery.drive.data.repository.LocalThumbnailRequest
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PersonMergeSuggestionUi
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.ui.components.CollagePdfBottomSheet
import com.luminagallery.drive.ui.components.ExifMetadataBottomSheet
import com.luminagallery.drive.ui.screens.stories.StorySlideshowDialog
import com.luminagallery.drive.ui.screens.viewer.drawCameraFocusBrackets
import com.luminagallery.drive.ui.components.FastScrollThumb
import com.luminagallery.drive.ui.components.FormatUtils
import com.luminagallery.drive.ui.components.LuminaDialogActionRow
import com.luminagallery.drive.ui.components.LuminaHyperModalDialog
import com.luminagallery.drive.ui.components.LuminaSheetHandle
import com.luminagallery.drive.ui.components.LuminaSnackbarHost
import com.luminagallery.drive.ui.components.MediaGridItem
import com.luminagallery.drive.ui.components.MultiSelectActionBar
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.PersonAvatar
import com.luminagallery.drive.ui.components.PinchZoomGridContainer
import com.luminagallery.drive.ui.components.blockSystemEdgeBackHorizontalScroll
import com.luminagallery.drive.ui.components.oneUiClickable
import com.luminagallery.drive.ui.components.photoGridDragSelect
import java.io.File
import kotlinx.coroutines.launch
import kotlin.math.min
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PersonDetailScreen(
    personId: String,
    viewModel: PersonDetailViewModel,
    onNavigateBack: () -> Unit,
    onOpenViewer: (personIds: List<String>, itemId: String) -> Unit,
    onOpenPerson: (personId: String) -> Unit = {},
    onOpenCompare: (List<String>) -> Unit = {},
    lastViewedItemId: String? = null,
    onConsumedLastViewedItemId: () -> Unit = {}
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val container = LocalAppContainer.current
    val favoriteIds by container.galleryExtrasRepository.favoriteItemIdsFlow
        .collectAsStateWithLifecycle(initialValue = container.galleryExtrasRepository.latestFavoriteItemIds)
    val context = LocalContext.current
    val haptic = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()
    val gridState = rememberLazyGridState()
    val snackbarHostState = remember { SnackbarHostState() }

    var showRenameDialog by remember { mutableStateOf(false) }
    var showCombineSheet by remember { mutableStateOf(false) }
    var previewCombinePersonId by remember { mutableStateOf<String?>(null) }
    var showWrongPersonSheet by remember { mutableStateOf(false) }
    var showCoverPickerSheet by remember { mutableStateOf(false) }
    var showUnifiedReviewSheet by remember { mutableStateOf(false) }
    var showHighlightsStory by remember { mutableStateOf(false) }
    var showCollagePdfSheet by remember { mutableStateOf(false) }
    var folderSuggestionPreview by remember { mutableStateOf<Pair<PersonMergeSuggestionUi, Int>?>(null) }

    BackHandler(enabled = uiState.isSelectionMode) {
        viewModel.clearSelection()
    }
    BackHandler(enabled = !uiState.isSelectionMode && uiState.isSearchActive) {
        viewModel.clearSearch()
    }

    LaunchedEffect(uiState.isSelectionMode) {
        if (!uiState.isSelectionMode) {
            showWrongPersonSheet = false
        }
    }

    LaunchedEffect(uiState.personRemovedOrMerged) {
        if (uiState.personRemovedOrMerged) {
            onNavigateBack()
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

    LaunchedEffect(showUnifiedReviewSheet) {
        viewModel.setUnifiedReviewSheetOpen(showUnifiedReviewSheet)
    }
    LaunchedEffect(showUnifiedReviewSheet, uiState.unifiedReviewQueue.isEmpty()) {
        if (showUnifiedReviewSheet && uiState.unifiedReviewQueue.isEmpty()) {
            showUnifiedReviewSheet = false
        }
    }
    LaunchedEffect(showCombineSheet) {
        viewModel.setCombineSheetOpen(showCombineSheet)
    }
    DisposableEffect(Unit) {
        onDispose {
            viewModel.onLeavePersonDetail()
        }
    }

    val person = uiState.person
    // Auto-exit cleanly if this person/pet cluster disappeared externally (e.g. background consolidation/merge/delete)
    var sawPersonOnce by remember { mutableStateOf(person != null) }
    LaunchedEffect(person) {
        if (person != null) {
            sawPersonOnce = true
        } else if (sawPersonOnce && !uiState.personRemovedOrMerged) {
            onNavigateBack()
        }
    }
    val sameKindOtherPersons = remember(uiState.otherPersons, person) {
        if (person == null) emptyList()
        else uiState.otherPersons
            .filter { it.isPet == person.isPet }
            .sortedWith(
                compareBy<PersonSummary> { if (it.entityKind == person.entityKind) 0 else 1 }
                    .thenByDescending { it.isFavorite }
                    .thenBy { if (it.isNamed) 0 else 1 }
                    .thenByDescending { it.photoCount }
            )
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        snackbarHost = { LuminaSnackbarHost(snackbarHostState) },
        topBar = {
            TopAppBar(
                title = {
                    AnimatedContent(
                        targetState = uiState.isSelectionMode to (
                            if (uiState.isSelectionMode) {
                                "${uiState.selectedIds.size} selected"
                            } else {
                                person?.name?.takeIf { it.isNotBlank() }
                                    ?: if (person?.isPet == true) (person.petSpeciesLabel ?: "Pet") else "Person"
                            }
                            ),
                        transitionSpec = {
                            if (initialState.first != targetState.first) {
                                val dir = if (targetState.first) 1 else -1
                                (slideInVertically(tween(220, easing = OneUiMotion.FluidEasing)) { dir * 16 } +
                                    fadeIn(tween(180)))
                                    .togetherWith(
                                        slideOutVertically(tween(160, easing = OneUiMotion.FluidEasing)) { -dir * 12 } +
                                            fadeOut(tween(120))
                                    )
                            } else {
                                fadeIn(tween(120)).togetherWith(fadeOut(tween(100)))
                            }
                        },
                        label = "personDetailTitleTransition"
                    ) { (_, titleText) ->
                        Text(
                            text = titleText,
                            style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.SemiBold),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                },
                navigationIcon = {
                    IconButton(
                        onClick = {
                            if (uiState.isSelectionMode) viewModel.clearSelection() else onNavigateBack()
                        }
                    ) {
                        Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "Back")
                    }
                },
                actions = {
                    if (uiState.isSelectionMode) {
                        TextButton(
                            onClick = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                showWrongPersonSheet = true
                            }
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.PersonRemove,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(Modifier.width(5.dp))
                            Text(
                                text = if (person?.isPet == true) "Not this pet" else "Not this person",
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    } else if (person != null) {
                        IconButton(onClick = viewModel::toggleSearchActive) {
                            Icon(
                                imageVector = if (uiState.isSearchActive) Icons.Rounded.Close else Icons.Rounded.Search,
                                contentDescription = if (uiState.isSearchActive) "Close search" else "Search photos"
                            )
                        }
                        IconButton(onClick = { showRenameDialog = true }) {
                            Icon(Icons.Rounded.Edit, contentDescription = "Edit name")
                        }
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background
                )
            )
        }
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            Column(modifier = Modifier.fillMaxSize()) {
                AnimatedVisibility(
                    visible = uiState.isSearchActive && !uiState.isSelectionMode && person != null,
                    enter = expandVertically(OneUiMotion.fluidSpring()) + fadeIn(tween(200, easing = OneUiMotion.FluidEasing)),
                    exit = shrinkVertically(OneUiMotion.fluidSpring()) + fadeOut(tween(150))
                ) {
                    OutlinedTextField(
                        value = uiState.searchQuery,
                        onValueChange = viewModel::setSearchQuery,
                        placeholder = {
                            Text(
                                text = if (uiState.isSemanticSearchReady) {
                                    "AI search ${person?.displayTitle ?: ""}'s photos (e.g. beach, sunset)…"
                                } else {
                                    "Search ${person?.displayTitle ?: ""}'s photos, places, text…"
                                },
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        },
                        leadingIcon = {
                            Icon(
                                imageVector = if (uiState.isSemanticSearchReady) Icons.Rounded.AutoAwesome else Icons.Rounded.Search,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(18.dp)
                            )
                        },
                        trailingIcon = {
                            if (uiState.searchQuery.isNotEmpty()) {
                                IconButton(onClick = { viewModel.setSearchQuery("") }) {
                                    Icon(Icons.Rounded.Close, contentDescription = "Clear", modifier = Modifier.size(18.dp))
                                }
                            }
                        },
                        singleLine = true,
                        shape = RoundedCornerShape(18.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }

                PinchZoomGridContainer(
                    currentColumns = uiState.gridColumns,
                    onColumnsChange = viewModel::setGridColumns,
                    minColumns = 1,
                    maxColumns = 6,
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f)
                ) {
                    val orderedPhotoIds = remember(uiState.photos) { uiState.photos.map { it.id } }
                    val showTimelineHeaders = uiState.sortMode != PersonPhotoSort.BEST_SHOTS &&
                        uiState.searchQuery.isBlank() &&
                        uiState.photos.size >= 8
                    val gridEntries = remember(uiState.photos, showTimelineHeaders) {
                        buildPersonGridEntries(uiState.photos, includeMonthHeaders = showTimelineHeaders)
                    }
                    val returnMorphKeys = remember(gridEntries, person != null) {
                        buildList(gridEntries.size + 1) {
                            if (person != null) add("person_hero_header")
                            gridEntries.forEach { add(it.key) }
                        }
                    }
                    com.luminagallery.drive.ui.components.ReturnMorphScrollEffect(
                        gridState = gridState,
                        lastViewedItemId = lastViewedItemId,
                        itemIds = returnMorphKeys,
                        onConsumed = onConsumedLastViewedItemId
                    )
                    LazyVerticalGrid(
                        columns = GridCells.Fixed(uiState.gridColumns),
                        state = gridState,
                        contentPadding = PaddingValues(
                            start = 6.dp,
                            end = 6.dp,
                            top = 4.dp,
                            bottom = if (uiState.isSelectionMode) 116.dp else 28.dp
                        ),
                        horizontalArrangement = Arrangement.spacedBy(2.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                        modifier = Modifier
                            .fillMaxSize()
                            .photoGridDragSelect(
                                gridState = gridState,
                                orderedItemIds = orderedPhotoIds,
                                keyToItemId = { key ->
                                    (key as? String)?.takeUnless {
                                        it == "person_hero_header" ||
                                            it == "person_empty_filter" ||
                                            it.startsWith("month_hdr_")
                                    }
                                },
                                selectedIds = uiState.selectedIds,
                                onSetItemSelected = viewModel::setItemSelected,
                                onSetRangeSelected = viewModel::setItemsSelectedRange
                            )
                    ) {
                        if (person != null) {
                            item(key = "person_hero_header", span = { GridItemSpan(maxLineSpan) }) {
                                val actionsRowState = rememberLazyListState()
                                val companionsRowState = rememberLazyListState()
                                val filtersRowState = rememberLazyListState()
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(vertical = 12.dp),
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.spacedBy(10.dp)
                                ) {
                                    // Large circular portrait with 1-tap cover face picker badge
                                    Box(
                                        modifier = Modifier
                                            .clickable(enabled = uiState.personFaces.size > 1) {
                                                showCoverPickerSheet = true
                                            }
                                    ) {
                                        PersonAvatar(
                                            cropPath = person.coverCropPath,
                                            contentDescription = person.displayTitle,
                                            size = 96.dp,
                                            isPet = person.isPet,
                                            borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.55f)
                                        )
                                        if (uiState.personFaces.size > 1) {
                                            Box(
                                                modifier = Modifier
                                                    .align(Alignment.BottomEnd)
                                                    .size(28.dp)
                                                    .clip(CircleShape)
                                                    .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                                                    .border(1.5.dp, MaterialTheme.colorScheme.background, CircleShape),
                                                contentAlignment = Alignment.Center
                                            ) {
                                                Icon(
                                                    imageVector = Icons.Rounded.PhotoCamera,
                                                    contentDescription = "Change cover photo",
                                                    tint = MaterialTheme.colorScheme.onSurface,
                                                    modifier = Modifier.size(14.dp)
                                                )
                                            }
                                        }
                                    }

                                    Column(
                                        horizontalAlignment = Alignment.CenterHorizontally,
                                        modifier = Modifier.padding(horizontal = 12.dp)
                                    ) {
                                        Row(
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                                            modifier = Modifier
                                                .clip(RoundedCornerShape(12.dp))
                                                .clickable { showRenameDialog = true }
                                                .padding(horizontal = 10.dp, vertical = 4.dp)
                                        ) {
                                            Text(
                                                text = if (person.isNamed) person.name else "Add a name",
                                                style = MaterialTheme.typography.headlineSmall.copy(
                                                    fontWeight = FontWeight.SemiBold,
                                                    fontSize = 22.sp
                                                ),
                                                color = if (person.isNamed) {
                                                    MaterialTheme.colorScheme.onSurface
                                                } else {
                                                    MaterialTheme.colorScheme.primary
                                                },
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis
                                            )
                                            Icon(
                                                imageVector = Icons.Rounded.Edit,
                                                contentDescription = "Rename",
                                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                                modifier = Modifier.size(16.dp)
                                            )
                                        }
                                        val localCount = remember(uiState.photos) { uiState.photos.count { it.isLocal } }
                                        val driveCount = uiState.photos.size - localCount
                                        val originBase = when {
                                            uiState.hasActivePhotoFilters && uiState.allPhotosCount > 0 ->
                                                "${uiState.photos.size} of ${uiState.allPhotosCount} photos"
                                            localCount > 0 && driveCount > 0 ->
                                                "${uiState.photos.size} photos ($localCount local · $driveCount Drive)"
                                            driveCount > 0 ->
                                                "${uiState.photos.size} photos on Google Drive"
                                            else ->
                                                if (uiState.photos.size == 1) "1 photo" else "${uiState.photos.size} photos"
                                        }
                                        var detectedPetBreed by remember(person.personId, person.coverCropPath) {
                                            mutableStateOf<String?>(null)
                                        }
                                        LaunchedEffect(person.personId, person.coverCropPath, person.entityKind) {
                                            if (person.isPet) {
                                                detectedPetBreed = container.smartRecognitionManager.detectPetBreedLabel(
                                                    personId = person.personId,
                                                    cropPath = person.coverCropPath,
                                                    entityKind = person.entityKind
                                                )
                                            }
                                        }
                                        val originSummary = buildList {
                                            val petLabel = detectedPetBreed ?: person.petSpeciesLabel?.takeIf { person.isNamed }
                                            petLabel?.let { add(it) }
                                            add(originBase)
                                            person.yearSpanLabel?.let { add(it) }
                                        }.joinToString(" · ")
                                        Text(
                                            text = originSummary,
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                        if (person.hasLinkedMultiAgePrototypes) {
                                            Surface(
                                                shape = RoundedCornerShape(999.dp),
                                                color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f),
                                                modifier = Modifier.padding(top = 4.dp)
                                            ) {
                                                Row(
                                                    verticalAlignment = Alignment.CenterVertically,
                                                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp)
                                                ) {
                                                    Icon(
                                                        imageVector = Icons.Rounded.AutoAwesome,
                                                        contentDescription = null,
                                                        tint = MaterialTheme.colorScheme.primary,
                                                        modifier = Modifier.size(13.dp)
                                                    )
                                                    Text(
                                                        text = if (person.isPet) {
                                                            "Smart pet recognition"
                                                        } else {
                                                            "Multi-age recognition"
                                                        },
                                                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                                                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                                                        maxLines = 1,
                                                        overflow = TextOverflow.Ellipsis
                                                    )
                                                }
                                            }
                                        }
                                    }

                                    // Clean One UI quick-action chip bar (edge-to-edge with soft scroll feather fade)
                                    LazyRow(
                                        state = actionsRowState,
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .horizontalScrollEdgeFade(actionsRowState),
                                        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
                                        contentPadding = PaddingValues(horizontal = 10.dp)
                                    ) {
                                        if (uiState.highlightStory != null) {
                                            item(key = "act_highlights") {
                                                AssistChip(
                                                    onClick = {
                                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        showHighlightsStory = true
                                                    },
                                                    leadingIcon = {
                                                        Icon(
                                                            imageVector = Icons.Rounded.PlayArrow,
                                                            contentDescription = null,
                                                            tint = MaterialTheme.colorScheme.primary,
                                                            modifier = Modifier.size(17.dp)
                                                        )
                                                    },
                                                    label = { Text("Highlights") }
                                                )
                                            }
                                        }
                                        item(key = "act_find_more") {
                                            AssistChip(
                                                onClick = {
                                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                    viewModel.findMorePhotos(
                                                        onHasPossibleMatchesToReview = {
                                                            viewModel.setUnifiedReviewSheetOpen(true)
                                                            showUnifiedReviewSheet = true
                                                        }
                                                    )
                                                },
                                                enabled = !uiState.isFindingMorePhotos,
                                                leadingIcon = {
                                                    if (uiState.isFindingMorePhotos) {
                                                        CircularProgressIndicator(
                                                            strokeWidth = 1.8.dp,
                                                            modifier = Modifier.size(14.dp)
                                                        )
                                                    } else {
                                                        Icon(
                                                            imageVector = Icons.Rounded.PersonSearch,
                                                            contentDescription = null,
                                                            modifier = Modifier.size(16.dp)
                                                        )
                                                    }
                                                },
                                                label = { Text(if (uiState.isFindingMorePhotos) "Searching…" else "Find more") }
                                            )
                                        }
                                        item(key = "act_pin") {
                                            FilterChip(
                                                selected = person.isFavorite,
                                                onClick = {
                                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                    viewModel.toggleFavorite()
                                                },
                                                leadingIcon = {
                                                    Icon(
                                                        imageVector = if (person.isFavorite) Icons.Rounded.Star else Icons.Rounded.StarOutline,
                                                        contentDescription = null,
                                                        modifier = Modifier.size(16.dp)
                                                    )
                                                },
                                                label = { Text(if (person.isFavorite) "Pinned" else "Pin") }
                                            )
                                        }
                                        if (sameKindOtherPersons.isNotEmpty() || uiState.hasAnyCombineCandidate) {
                                            item(key = "act_combine") {
                                                AssistChip(
                                                    onClick = { showCombineSheet = true },
                                                    leadingIcon = {
                                                        Icon(
                                                            imageVector = Icons.Rounded.Merge,
                                                            contentDescription = null,
                                                            modifier = Modifier.size(16.dp)
                                                        )
                                                    },
                                                    label = { Text("Combine with…") }
                                                )
                                            }
                                        }
                                        item(key = "act_hide") {
                                            AssistChip(
                                                onClick = { viewModel.setHidden(!person.isHidden) },
                                                leadingIcon = {
                                                    Icon(
                                                        imageVector = if (person.isHidden) Icons.Rounded.Visibility else Icons.Rounded.VisibilityOff,
                                                        contentDescription = null,
                                                        modifier = Modifier.size(16.dp)
                                                    )
                                                },
                                                label = { Text(if (person.isHidden) "Unhide" else "Hide") }
                                            )
                                        }
                                    }

                                    // "Frequently with…" companion strip -> 1-tap filter to photos of BOTH together!
                                    if (uiState.frequentCompanions.isNotEmpty()) {
                                        Column(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(top = 4.dp),
                                            verticalArrangement = Arrangement.spacedBy(8.dp)
                                        ) {
                                            Row(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .padding(horizontal = 12.dp),
                                                horizontalArrangement = Arrangement.SpaceBetween,
                                                verticalAlignment = Alignment.CenterVertically
                                            ) {
                                                Text(
                                                    text = if (uiState.selectedCompanion != null) {
                                                        "Together with ${uiState.selectedCompanion?.displayTitle}"
                                                    } else {
                                                        "Frequently with"
                                                    },
                                                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                                    color = if (uiState.selectedCompanion != null) {
                                                        MaterialTheme.colorScheme.primary
                                                    } else {
                                                        MaterialTheme.colorScheme.onSurfaceVariant
                                                    }
                                                )
                                                if (uiState.selectedCompanion != null) {
                                                    Text(
                                                        text = "Show all",
                                                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                                        color = MaterialTheme.colorScheme.primary,
                                                        modifier = Modifier
                                                            .clickable(onClick = viewModel::clearCompanionFilter)
                                                            .padding(4.dp)
                                                    )
                                                }
                                            }
                                            LazyRow(
                                                state = companionsRowState,
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .horizontalScrollEdgeFade(companionsRowState),
                                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                                contentPadding = PaddingValues(horizontal = 10.dp)
                                            ) {
                                                lazyRowItems(
                                                    items = uiState.frequentCompanions,
                                                    key = { "comp_${it.personId}" }
                                                ) { comp ->
                                                    val isActiveComp = uiState.selectedCompanion?.personId == comp.personId
                                                    Column(
                                                        horizontalAlignment = Alignment.CenterHorizontally,
                                                        modifier = Modifier
                                                            .width(62.dp)
                                                            .clip(RoundedCornerShape(14.dp))
                                                            .clickable {
                                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                                viewModel.toggleCompanionFilter(comp.personId)
                                                            }
                                                            .padding(vertical = 3.dp, horizontal = 2.dp)
                                                    ) {
                                                        PersonAvatar(
                                                            cropPath = comp.coverCropPath,
                                                            contentDescription = comp.displayTitle,
                                                            size = 50.dp,
                                                            isSelected = isActiveComp
                                                        )
                                                        Spacer(Modifier.height(3.dp))
                                                        Text(
                                                            text = comp.displayTitle,
                                                            fontSize = 10.5.sp,
                                                            fontWeight = if (isActiveComp) FontWeight.SemiBold else FontWeight.Normal,
                                                            color = if (isActiveComp) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
                                                            maxLines = 1,
                                                            overflow = TextOverflow.Ellipsis,
                                                            textAlign = TextAlign.Center
                                                        )
                                                        Text(
                                                            text = "${comp.photoCount}",
                                                            fontSize = 9.5.sp,
                                                            color = MaterialTheme.colorScheme.onSurfaceVariant
                                                        )
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    val visiblePossible = if (uiState.possibleMatchesDismissed) emptyList() else uiState.possibleMatches
                                    val visibleUncertain = if (uiState.uncertainFacesDismissed) emptyList() else uiState.uncertainFaces
                                    val hasPossibleOrUncertain = visiblePossible.isNotEmpty() || visibleUncertain.isNotEmpty()
                                    val showInlineMergeOnly = !uiState.isSelectionMode &&
                                        !hasPossibleOrUncertain &&
                                        uiState.folderMergeSuggestions.isNotEmpty()

                                    // Fast inline "Same person?" / "Same pet?" card when merges are the only pending review
                                    AnimatedVisibility(
                                        visible = showInlineMergeOnly,
                                        enter = expandVertically(OneUiMotion.fluidSpring()) + fadeIn(tween(220, easing = OneUiMotion.FluidEasing)),
                                        exit = shrinkVertically(OneUiMotion.fluidSpring()) + fadeOut(tween(160)),
                                        modifier = Modifier.padding(horizontal = 10.dp)
                                    ) {
                                        val topFolderSuggestion = uiState.folderMergeSuggestions.firstOrNull()
                                        if (topFolderSuggestion != null) {
                                            MergeSuggestionCard(
                                                suggestion = topFolderSuggestion,
                                                totalCount = uiState.folderMergeSuggestions.size,
                                                onInspectPerson = { displayed, pickedIdx ->
                                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                    folderSuggestionPreview = displayed to pickedIdx
                                                },
                                                onCombine = { displayed ->
                                                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                                    viewModel.acceptFolderMergeSuggestion(displayed)
                                                },
                                                onDismiss = { displayed ->
                                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                    viewModel.dismissFolderMergeSuggestion(displayed)
                                                }
                                            )
                                        }
                                    }

                                    // Single unified back-to-back review banner (combines merges + possible matches + uncertain photos!)
                                    AnimatedVisibility(
                                        visible = !uiState.isSelectionMode && hasPossibleOrUncertain,
                                        enter = expandVertically(OneUiMotion.fluidSpring()) + fadeIn(tween(220, easing = OneUiMotion.FluidEasing)),
                                        exit = shrinkVertically(OneUiMotion.fluidSpring()) + fadeOut(tween(160)),
                                        modifier = Modifier.padding(horizontal = 10.dp)
                                    ) {
                                        val summary = remember(
                                            person.displayTitle,
                                            person.isPet,
                                            uiState.folderMergeSuggestions,
                                            visiblePossible,
                                            visibleUncertain
                                        ) {
                                            PersonReviewQueueMath.formatBannerSummary(
                                                personName = person.displayTitle,
                                                isPet = person.isPet,
                                                merges = uiState.folderMergeSuggestions,
                                                possibleMatches = visiblePossible,
                                                uncertainFaces = visibleUncertain
                                            )
                                        }
                                        UnifiedPersonReviewBannerCard(
                                            summary = summary,
                                            isPet = person.isPet,
                                            onReview = {
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                viewModel.setUnifiedReviewSheetOpen(true)
                                                showUnifiedReviewSheet = true
                                            },
                                            onDismiss = viewModel::dismissAllReviewBanners
                                        )
                                    }

                                    // Smart Filters · Years · Sort · Face Portraits View Toggle (edge-to-edge with soft fade)
                                    if (uiState.allPhotosCount > 1) {
                                        LazyRow(
                                            state = filtersRowState,
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(top = 2.dp)
                                                .horizontalScrollEdgeFade(filtersRowState),
                                            horizontalArrangement = Arrangement.spacedBy(7.dp),
                                            contentPadding = PaddingValues(horizontal = 10.dp)
                                        ) {
                                            item(key = "flt_all") {
                                                FilterChip(
                                                    selected = uiState.activeFilter == PersonPhotoFilter.ALL && uiState.selectedYear == null,
                                                    onClick = {
                                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        viewModel.setActiveFilter(PersonPhotoFilter.ALL)
                                                        if (uiState.selectedYear != null) {
                                                            uiState.selectedYear?.let(viewModel::toggleYearFilter)
                                                        }
                                                    },
                                                    label = { Text("All") }
                                                )
                                            }
                                            if (uiState.soloCount in 1 until uiState.allPhotosCount) {
                                                item(key = "flt_solo") {
                                                    FilterChip(
                                                        selected = uiState.activeFilter == PersonPhotoFilter.SOLO,
                                                        onClick = {
                                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                            viewModel.setActiveFilter(
                                                                if (uiState.activeFilter == PersonPhotoFilter.SOLO) PersonPhotoFilter.ALL else PersonPhotoFilter.SOLO
                                                            )
                                                        },
                                                        label = { Text("Solo (${uiState.soloCount})") }
                                                    )
                                                }
                                            }
                                            if (uiState.favoritesCount > 0) {
                                                item(key = "flt_fav") {
                                                    FilterChip(
                                                        selected = uiState.activeFilter == PersonPhotoFilter.FAVORITES,
                                                        onClick = {
                                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                            viewModel.setActiveFilter(
                                                                if (uiState.activeFilter == PersonPhotoFilter.FAVORITES) PersonPhotoFilter.ALL else PersonPhotoFilter.FAVORITES
                                                            )
                                                        },
                                                        leadingIcon = {
                                                            Icon(
                                                                imageVector = Icons.Rounded.Favorite,
                                                                contentDescription = null,
                                                                modifier = Modifier.size(14.dp)
                                                            )
                                                        },
                                                        label = { Text("${uiState.favoritesCount}") }
                                                    )
                                                }
                                            }
                                            if (uiState.videosCount > 0) {
                                                item(key = "flt_vid") {
                                                    FilterChip(
                                                        selected = uiState.activeFilter == PersonPhotoFilter.VIDEOS,
                                                        onClick = {
                                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                            viewModel.setActiveFilter(
                                                                if (uiState.activeFilter == PersonPhotoFilter.VIDEOS) PersonPhotoFilter.ALL else PersonPhotoFilter.VIDEOS
                                                            )
                                                        },
                                                        leadingIcon = {
                                                            Icon(
                                                                imageVector = Icons.Rounded.Videocam,
                                                                contentDescription = null,
                                                                modifier = Modifier.size(15.dp)
                                                            )
                                                        },
                                                        label = { Text("Videos (${uiState.videosCount})") }
                                                    )
                                                }
                                            }
                                            if (uiState.cameosCount > 0) {
                                                item(key = "flt_cameos") {
                                                    FilterChip(
                                                        selected = uiState.activeFilter == PersonPhotoFilter.CAMEOS,
                                                        onClick = {
                                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                            viewModel.setActiveFilter(
                                                                if (uiState.activeFilter == PersonPhotoFilter.CAMEOS) PersonPhotoFilter.ALL else PersonPhotoFilter.CAMEOS
                                                            )
                                                        },
                                                        leadingIcon = {
                                                            Icon(
                                                                imageVector = Icons.Rounded.PersonSearch,
                                                                contentDescription = null,
                                                                modifier = Modifier.size(15.dp)
                                                            )
                                                        },
                                                        label = { Text("In background (${uiState.cameosCount})") }
                                                    )
                                                }
                                            }
                                            lazyRowItems(
                                                items = uiState.availableYears,
                                                key = { "yr_$it" }
                                            ) { yr ->
                                                FilterChip(
                                                    selected = uiState.selectedYear == yr,
                                                    onClick = {
                                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        viewModel.toggleYearFilter(yr)
                                                    },
                                                    label = { Text("$yr") }
                                                )
                                            }
                                            item(key = "flt_sort") {
                                                AssistChip(
                                                    onClick = {
                                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        viewModel.cycleSortMode()
                                                    },
                                                    leadingIcon = {
                                                        Icon(
                                                            imageVector = Icons.Rounded.SwapVert,
                                                            contentDescription = null,
                                                            modifier = Modifier.size(15.dp)
                                                        )
                                                    },
                                                    label = { Text(uiState.sortMode.label) }
                                                )
                                            }
                                            if (uiState.faceCropByItemId.isNotEmpty()) {
                                                item(key = "flt_faces_mode") {
                                                    FilterChip(
                                                        selected = uiState.showFacePortraitsMode,
                                                        onClick = {
                                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                            viewModel.toggleFacePortraitsMode()
                                                        },
                                                        leadingIcon = {
                                                            Icon(
                                                                imageVector = Icons.Rounded.Face,
                                                                contentDescription = null,
                                                                modifier = Modifier.size(15.dp)
                                                            )
                                                        },
                                                        label = { Text(if (person.isPet) "Portraits" else "Faces") }
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if (gridEntries.isEmpty() && uiState.allPhotosCount > 0 && uiState.hasActivePhotoFilters) {
                            item(key = "person_empty_filter", span = { GridItemSpan(maxLineSpan) }) {
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 24.dp, vertical = 40.dp),
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    Text(
                                        text = "No matching photos",
                                        style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
                                    )
                                    Text(
                                        text = "Try a different filter, year, or search phrase.",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                    TextButton(onClick = viewModel::resetPhotoFilters) {
                                        Text("Reset filters", fontWeight = FontWeight.SemiBold)
                                    }
                                }
                            }
                        } else {
                            items(
                                items = gridEntries,
                                key = { it.key },
                                span = { entry ->
                                    when (entry) {
                                        is PersonGridEntry.MonthHeader -> GridItemSpan(maxLineSpan)
                                        is PersonGridEntry.Photo -> GridItemSpan(1)
                                    }
                                },
                                contentType = { entry ->
                                    when (entry) {
                                        is PersonGridEntry.MonthHeader -> "person_month_header"
                                        is PersonGridEntry.Photo -> if (uiState.showFacePortraitsMode) "person_face_tile" else "person_photo"
                                    }
                                }
                            ) { entry ->
                                when (entry) {
                                    is PersonGridEntry.MonthHeader -> {
                                        Row(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(start = 6.dp, end = 6.dp, top = 12.dp, bottom = 6.dp),
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.SpaceBetween
                                        ) {
                                            Text(
                                                text = entry.label,
                                                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                                                color = MaterialTheme.colorScheme.onSurface
                                            )
                                            Text(
                                                text = "${entry.count}",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant
                                            )
                                        }
                                    }
                                    is PersonGridEntry.Photo -> {
                                        val item = entry.item
                                        val faceCrop = if (uiState.showFacePortraitsMode) uiState.faceCropByItemId[item.id] else null
                                        val openOrToggle: () -> Unit = {
                                            if (uiState.isSelectionMode) {
                                                viewModel.toggleSelection(item.id)
                                            } else {
                                                val activeIds = buildList {
                                                    add(personId)
                                                    uiState.selectedCompanion?.personId?.let { add(it) }
                                                }
                                                onOpenViewer(activeIds, item.id)
                                            }
                                        }
                                        if (faceCrop != null) {
                                            FacePortraitGridTile(
                                                cropPath = faceCrop,
                                                isVideo = item.isVideo,
                                                isFavorite = item.id in favoriteIds,
                                                isSelectionMode = uiState.isSelectionMode,
                                                isSelected = item.id in uiState.selectedIds,
                                                onClick = openOrToggle,
                                                modifier = Modifier.animateItem(
                                                    fadeInSpec = tween(180, easing = OneUiMotion.FluidEasing),
                                                    fadeOutSpec = tween(140),
                                                    placementSpec = OneUiMotion.smoothPlacementSpring()
                                                )
                                            )
                                        } else {
                                            MediaGridItem(
                                                item = item,
                                                isUnmeteredWifi = uiState.isUnmeteredWifi,
                                                isSelectionMode = uiState.isSelectionMode,
                                                isSelected = item.id in uiState.selectedIds,
                                                isFavorite = item.id in favoriteIds,
                                                showCloudBadge = true,
                                                onClick = openOrToggle,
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
                        }
                    }

                    if (gridEntries.isNotEmpty()) {
                        FastScrollThumb(
                            gridState = gridState,
                            totalItemCount = gridEntries.size + (if (person != null) 1 else 0),
                            labelForIndex = { idx ->
                                when (val entry = gridEntries.getOrNull(idx - 1)) {
                                    is PersonGridEntry.MonthHeader -> entry.label
                                    is PersonGridEntry.Photo -> entry.item.monthYearLabel
                                    null -> null
                                }
                            },
                            modifier = Modifier.align(Alignment.CenterEnd)
                        )
                    }
                }
            }

            val selectedPhotos = remember(uiState.selectedIds, uiState.photos) {
                uiState.photos.filter { it.id in uiState.selectedIds && !it.isVideo }
            }
            val comparableIds = remember(selectedPhotos) { selectedPhotos.map { it.id } }

            MultiSelectActionBar(
                visible = uiState.isSelectionMode,
                selectedCount = uiState.selectedIds.size,
                isExporting = uiState.isExporting,
                exportProgressText = uiState.exportProgressText,
                onCompare = if (comparableIds.size in 2..4) {
                    {
                        viewModel.clearSelection()
                        onOpenCompare(comparableIds)
                    }
                } else null,
                onCreateCollagePdf = if (selectedPhotos.isNotEmpty()) {
                    { showCollagePdfSheet = true }
                } else null,
                onShare = viewModel::shareSelected,
                onSaveToDevice = viewModel::saveSelectedToDevice,
                onInfo = viewModel::openSelectedInfo,
                onClearSelection = viewModel::clearSelection,
                modifier = Modifier.align(Alignment.BottomCenter)
            )
        }
    }

    // Rename Dialog (with duplicate-name auto-merge option + 1-tap pet species selector!)
    if (showRenameDialog && person != null) {
        var draft by remember(person.name) { mutableStateOf(person.name) }
        var duplicateName by remember { mutableStateOf<String?>(null) }
        val initialSpecies = remember(person.entityKind) {
            PetRecognitionEngine.PetSpecies.fromEntityKind(person.entityKind)
        }
        var selectedSpecies by remember(person.entityKind) { mutableStateOf(initialSpecies) }
        val kindWord = if (person.isPet) "pet" else "person"

        LuminaHyperModalDialog(onDismissRequest = { showRenameDialog = false }) { dismissSmooth ->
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
                    duplicateName = null
                },
                label = { Text("Name") },
                placeholder = { Text(if (person.isPet) "e.g. Bella, Milo…" else "e.g. Emma, Dad…") },
                singleLine = true,
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier.fillMaxWidth()
            )
            if (person.isPet && selectedSpecies != null) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(
                        text = "Pet type",
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    val speciesRowState = rememberLazyListState()
                    LazyRow(
                        state = speciesRowState,
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScrollEdgeFade(speciesRowState),
                        horizontalArrangement = Arrangement.spacedBy(7.dp)
                    ) {
                        lazyRowItems(
                            items = PetRecognitionEngine.PetSpecies.entries,
                            key = { it.entityKind }
                        ) { sp ->
                            FilterChip(
                                selected = selectedSpecies == sp,
                                onClick = {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    selectedSpecies = sp
                                },
                                label = { Text(sp.displayLabel) }
                            )
                        }
                    }
                }
            }
            if (duplicateName != null) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = MaterialTheme.colorScheme.primary.copy(alpha = 0.12f),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        text = "\"$duplicateName\" already exists — combine both groups into one $kindWord?",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp)
                    )
                }
            }
            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = if (duplicateName != null) "Combine" else "Save",
                primaryIcon = if (duplicateName != null) Icons.Rounded.Merge else null,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    val speciesChanged = person.isPet && selectedSpecies != null && selectedSpecies != initialSpecies
                    val newSp = if (speciesChanged) selectedSpecies else null
                    val nameChanged = draft.trim() != person.name.trim()
                    if (duplicateName != null) {
                        dismissSmooth()
                        viewModel.renamePersonAndOptionalSpecies(draft, newSp, mergeIfDuplicate = true)
                    } else if (!nameChanged && newSp != null) {
                        dismissSmooth()
                        viewModel.updatePetSpecies(newSp)
                    } else {
                        scope.launch {
                            val dup = viewModel.findDuplicateNameTarget(draft)
                            if (dup != null) {
                                duplicateName = dup
                            } else {
                                dismissSmooth()
                                viewModel.renamePersonAndOptionalSpecies(draft, newSp, mergeIfDuplicate = false)
                            }
                        }
                    }
                }
            )
        }
    }

    folderSuggestionPreview?.let { (displayed, pickedIdx) ->
        PersonFullPhotoPreviewDialog(
            people = listOf(displayed.target, displayed.source),
            initialPersonIndex = pickedIdx,
            getPhotosForPerson = viewModel::getPhotosForPerson,
            onDismiss = { folderSuggestionPreview = null }
        )
    }

    // Unified back-to-back review sheet (Merges -> Possible Matches -> Uncertain Photos)
    if (showUnifiedReviewSheet && person != null) {
        PersonUnifiedReviewSheet(
            person = person,
            items = uiState.unifiedReviewQueue,
            sameKindOtherPersons = sameKindOtherPersons,
            isUnmeteredWifi = uiState.isUnmeteredWifi,
            loadRankedReassignTargets = viewModel::rankReassignCandidatesForFace,
            onInspectMergePerson = { suggestion, pickedIdx ->
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                folderSuggestionPreview = suggestion to pickedIdx
            },
            onAcceptMerge = { suggestion ->
                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                viewModel.acceptFolderMergeSuggestion(suggestion)
            },
            onDismissMerge = { suggestion ->
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                viewModel.dismissFolderMergeSuggestion(suggestion)
            },
            onConfirmPossible = { match ->
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                viewModel.confirmPossibleMatch(match)
            },
            onRejectPossible = { match ->
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                viewModel.rejectPossibleMatch(match)
            },
            onKeepUncertain = { match ->
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                viewModel.confirmUncertainFace(match)
            },
            onRemoveUncertain = { match ->
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                viewModel.rejectUncertainFace(match)
            },
            onReassignUncertain = { match, targetPersonId, newName ->
                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                viewModel.reassignUncertainFace(match, targetPersonId, newName)
            },
            onDismiss = { showUnifiedReviewSheet = false }
        )
    }

    // 1-Tap Person Highlights Slideshow Dialog
    val highlightStory = uiState.highlightStory
    if (showHighlightsStory && highlightStory != null) {
        StorySlideshowDialog(
            story = highlightStory,
            isUnmeteredWifi = uiState.isUnmeteredWifi,
            onOpenItem = { item ->
                showHighlightsStory = false
                val activeIds = buildList {
                    add(personId)
                    uiState.selectedCompanion?.personId?.let { add(it) }
                }
                onOpenViewer(activeIds, item.id)
            },
            onDismiss = { showHighlightsStory = false }
        )
    }

    // Unified AI-Ranked "Combine with…" Bottom Sheet (high-to-low match likelihood + multi-age linking!)
    if (showCombineSheet && person != null) {
        val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        val combineListState = rememberLazyListState()
        val isUsingRankedCandidates = uiState.combineCandidates.isNotEmpty()
        var pickedIds by remember { mutableStateOf<Set<String>>(emptySet()) }
        var searchQuery by remember { mutableStateOf("") }
        var hasResetForRanked by remember { mutableStateOf(false) }

        LaunchedEffect(isUsingRankedCandidates) {
            if (isUsingRankedCandidates && !hasResetForRanked) {
                hasResetForRanked = true
                if (!combineListState.isScrollInProgress) {
                    combineListState.scrollToItem(0, 0)
                }
            }
        }
        LaunchedEffect(searchQuery) {
            if (!combineListState.isScrollInProgress) {
                combineListState.scrollToItem(0, 0)
            }
        }

        val unifiedCombineCandidates = remember(uiState.combineCandidates, sameKindOtherPersons) {
            if (uiState.combineCandidates.isNotEmpty()) {
                uiState.combineCandidates
            } else {
                sameKindOtherPersons.map { other ->
                    val parts = buildList {
                        when {
                            other.isPet -> other.petSpeciesLabel?.let { add(it) }
                            other.isInfantOrToddler -> add("Baby / Toddler")
                            other.isYoungChild -> add("Child")
                        }
                        other.yearSpanLabel?.let { add(it) }
                        add(if (other.photoCount == 1) "1 photo" else "${other.photoCount} photos")
                    }
                    CombineCandidateUi(
                        person = other,
                        visualSimilarity = 0f,
                        similarityPercent = 0,
                        sharedFamilyCount = 0,
                        isEarlierEra = false,
                        isYouthCluster = other.isYouth,
                        sharesPhoto = person.photoIds.isNotEmpty() && other.photoIds.any { it in person.photoIds },
                        tier = FaceClusteringEngine.CombineMatchTier.OTHER,
                        subtitleHint = parts.joinToString(" · ")
                    )
                }
            }
        }
        LaunchedEffect(unifiedCombineCandidates) {
            val validIds = unifiedCombineCandidates.mapTo(HashSet(unifiedCombineCandidates.size)) { it.person.personId }
            if (pickedIds.any { it !in validIds }) {
                pickedIds = pickedIds.filterTo(LinkedHashSet()) { it in validIds }
            }
        }

        val filteredCombineCandidates = remember(unifiedCombineCandidates, searchQuery) {
            val q = searchQuery.trim()
            if (q.isEmpty()) {
                unifiedCombineCandidates
            } else {
                unifiedCombineCandidates.filter { cand ->
                    cand.person.displayTitle.contains(q, ignoreCase = true) ||
                        cand.subtitleHint.contains(q, ignoreCase = true) ||
                        (cand.person.yearSpanLabel?.contains(q, ignoreCase = true) == true)
                }
            }
        }
        val suggestedCandidates = remember(filteredCombineCandidates, searchQuery) {
            if (searchQuery.isNotBlank()) emptyList()
            else filteredCombineCandidates.filter { it.isSuggested }
        }
        val otherCandidates = remember(filteredCombineCandidates, suggestedCandidates, searchQuery) {
            if (searchQuery.isNotBlank() || suggestedCandidates.isEmpty()) filteredCombineCandidates
            else filteredCombineCandidates.filterNot { it.isSuggested }
        }

        ModalBottomSheet(
            onDismissRequest = {
                showCombineSheet = false
                previewCombinePersonId = null
            },
            sheetState = sheetState,
            dragHandle = { LuminaSheetHandle() },
            shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .padding(end = 10.dp),
                        verticalArrangement = Arrangement.spacedBy(3.dp)
                    ) {
                        Text(
                            text = "Combine with ${person.displayTitle}",
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
                        )
                        Text(
                            text = if (person.isPet) {
                                "Ranked highest to lowest AI match — keeps separate templates across ages & lighting."
                            } else {
                                "Ranked highest to lowest AI match (including earlier-age clusters) — separate age templates are kept."
                            },
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Button(
                        enabled = pickedIds.isNotEmpty(),
                        onClick = {
                            val selected = pickedIds.toList()
                            showCombineSheet = false
                            previewCombinePersonId = null
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            viewModel.combineWithPersons(selected)
                        },
                        shape = RoundedCornerShape(18.dp)
                    ) {
                        Text(
                            text = if (pickedIds.isEmpty()) "Combine" else "Combine (${pickedIds.size})",
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }

                if (unifiedCombineCandidates.size > 5) {
                    OutlinedTextField(
                        value = searchQuery,
                        onValueChange = { searchQuery = it },
                        placeholder = { Text(if (person.isPet) "Search pet name or year…" else "Search name or year (e.g. 2004)…") },
                        leadingIcon = {
                            Icon(
                                imageVector = Icons.Rounded.Search,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp)
                            )
                        },
                        trailingIcon = if (searchQuery.isNotEmpty()) {
                            {
                                IconButton(onClick = { searchQuery = "" }) {
                                    Icon(
                                        imageVector = Icons.Rounded.Close,
                                        contentDescription = "Clear search",
                                        modifier = Modifier.size(18.dp)
                                    )
                                }
                            }
                        } else null,
                        singleLine = true,
                        shape = RoundedCornerShape(16.dp),
                        modifier = Modifier.fillMaxWidth()
                    )
                }

                Text(
                    text = "Tap a row to select · tap a portrait or zoom icon to inspect full photos first",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.primary
                )

                if (filteredCombineCandidates.isEmpty()) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 28.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = "No matching groups found",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                } else {
                    LazyColumn(
                        state = combineListState,
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(max = 420.dp)
                    ) {
                        if (suggestedCandidates.isNotEmpty()) {
                            item(key = "hdr_suggested_combines") {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                    modifier = Modifier.padding(top = 2.dp, bottom = 2.dp, start = 2.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.AutoAwesome,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.primary,
                                        modifier = Modifier.size(14.dp)
                                    )
                                    Text(
                                        text = "Suggested matches (${suggestedCandidates.size})",
                                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                        color = MaterialTheme.colorScheme.primary
                                    )
                                }
                            }
                            lazyRowItems(
                                items = suggestedCandidates,
                                key = { "sug_${it.person.personId}" }
                            ) { cand ->
                                CombineCandidateRowCard(
                                    cand = cand,
                                    picked = cand.person.personId in pickedIds,
                                    onTogglePick = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        pickedIds = if (cand.person.personId in pickedIds) {
                                            pickedIds - cand.person.personId
                                        } else {
                                            pickedIds + cand.person.personId
                                        }
                                    },
                                    onPreview = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        previewCombinePersonId = cand.person.personId
                                    }
                                )
                            }
                            if (otherCandidates.isNotEmpty()) {
                                item(key = "hdr_other_combines") {
                                    Text(
                                        text = if (person.isPet) "All other pets (highest to lowest)" else "All other people (highest to lowest)",
                                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        modifier = Modifier.padding(top = 8.dp, bottom = 2.dp, start = 2.dp)
                                    )
                                }
                            }
                        }

                        lazyRowItems(
                            items = otherCandidates,
                            key = { if (isUsingRankedCandidates) "oth_${it.person.personId}" else "fb_${it.person.personId}" }
                        ) { cand ->
                            CombineCandidateRowCard(
                                cand = cand,
                                picked = cand.person.personId in pickedIds,
                                onTogglePick = {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    pickedIds = if (cand.person.personId in pickedIds) {
                                        pickedIds - cand.person.personId
                                    } else {
                                        pickedIds + cand.person.personId
                                    }
                                },
                                onPreview = {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    previewCombinePersonId = cand.person.personId
                                }
                            )
                        }
                    }
                }
                Spacer(Modifier.height(6.dp))
            }
        }

        previewCombinePersonId?.let { targetId ->
            val previewPeople = remember(filteredCombineCandidates, person) {
                listOf(person) + filteredCombineCandidates.map { it.person }
            }
            val startIdx = previewPeople.indexOfFirst { it.personId == targetId }
            if (startIdx >= 0) {
                PersonFullPhotoPreviewDialog(
                    people = previewPeople,
                    initialPersonIndex = startIdx,
                    getPhotosForPerson = viewModel::getPhotosForPerson,
                    onDismiss = { previewCombinePersonId = null }
                )
            }
        }
    }

    // "Not this person — move to right person / new person / just remove" Bottom Sheet
    if (showWrongPersonSheet && person != null && uiState.isSelectionMode) {
        val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        val kindWord = if (person.isPet) "pet" else "person"
        val selectedCount = uiState.selectedIds.size
        var searchQuery by remember { mutableStateOf("") }
        var showCreateNewField by remember { mutableStateOf(false) }
        var newPersonName by remember { mutableStateOf("") }
        var selectedFaceDetails by remember { mutableStateOf<List<SelectedWrongPersonPhotoInfo>>(emptyList()) }
        var rankedReassignTargets by remember { mutableStateOf<List<ReassignCandidateUi>>(emptyList()) }
        var inspectorInitialIndex by remember { mutableStateOf<Int?>(null) }

        LaunchedEffect(uiState.selectedIds) {
            selectedFaceDetails = viewModel.loadSelectedPhotoFaceDetails(uiState.selectedIds)
            rankedReassignTargets = viewModel.rankReassignCandidatesForSelectedPhotos(uiState.selectedIds)
        }

        val singlePhotoDetail = selectedFaceDetails.singleOrNull()
        val alreadyTaggedPersonIdsInSingle = remember(singlePhotoDetail) {
            singlePhotoDetail?.otherFacesInPhoto?.mapNotNullTo(HashSet()) { it.personId }.orEmpty()
        }

        val baseReassignCandidates = remember(rankedReassignTargets, sameKindOtherPersons, alreadyTaggedPersonIdsInSingle) {
            if (rankedReassignTargets.isNotEmpty()) {
                rankedReassignTargets
            } else {
                sameKindOtherPersons.map { p ->
                    ReassignCandidateUi(
                        person = p,
                        similarity = 0f,
                        similarityPercent = 0,
                        isLikelyMatch = false,
                        alreadyInPhoto = p.personId in alreadyTaggedPersonIdsInSingle
                    )
                }
            }
        }

        val filteredCandidates = remember(baseReassignCandidates, searchQuery) {
            val q = searchQuery.trim()
            if (q.isEmpty()) baseReassignCandidates
            else baseReassignCandidates.filter { it.person.displayTitle.contains(q, ignoreCase = true) }
        }

        ModalBottomSheet(
            onDismissRequest = { showWrongPersonSheet = false },
            sheetState = sheetState,
            shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                    Text(
                        text = "Not ${person.displayTitle}?",
                        style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold)
                    )
                    Text(
                        text = if (selectedCount == 1) {
                            "Check which face was detected as ${person.displayTitle}, then move it to the right $kindWord or remove it."
                        } else {
                            "Check the detected faces in these $selectedCount photos, then move them or remove them from ${person.displayTitle}."
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }

                // Clear visual proof of WHICH face was detected as this person (especially for group photos!)
                if (singlePhotoDetail != null) {
                    val primaryFace = singlePhotoDetail.primaryDetectedFace
                    val otherNamed = singlePhotoDetail.otherFacesInPhoto
                        .map { it.personName }
                        .filter { it.isNotBlank() }
                        .distinct()
                    Surface(
                        shape = RoundedCornerShape(20.dp),
                        color = MaterialTheme.colorScheme.surfaceContainer,
                        border = BorderStroke(0.8.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f)),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            modifier = Modifier.padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            if (singlePhotoDetail.isGroupPhoto) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(196.dp)
                                        .clip(RoundedCornerShape(14.dp))
                                        .background(Color(0xFF101318))
                                        .clickable {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            inspectorInitialIndex = 0
                                        }
                                ) {
                                    FaceHighlightedPhotoOverlay(
                                        info = singlePhotoDetail,
                                        currentPersonName = person.displayTitle,
                                        compactLabels = true,
                                        isCurrentPersonPet = person.isPet,
                                        modifier = Modifier.fillMaxSize()
                                    )
                                    Surface(
                                        shape = RoundedCornerShape(50),
                                        color = Color(0xAA000000),
                                        modifier = Modifier
                                            .align(Alignment.BottomEnd)
                                            .padding(8.dp)
                                    ) {
                                        Row(
                                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp),
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                                        ) {
                                            Icon(
                                                imageVector = Icons.Rounded.ZoomIn,
                                                contentDescription = null,
                                                tint = Color.White,
                                                modifier = Modifier.size(13.dp)
                                            )
                                            Text(
                                                text = "Tap to inspect",
                                                color = Color.White,
                                                fontSize = 10.5.sp,
                                                fontWeight = FontWeight.Medium
                                            )
                                        }
                                    }
                                }
                            }

                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(12.dp),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(12.dp))
                                    .clickable {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        inspectorInitialIndex = 0
                                    }
                                    .padding(horizontal = 2.dp, vertical = 2.dp)
                            ) {
                                PersonAvatar(
                                    cropPath = primaryFace?.cropPath ?: person.coverCropPath,
                                    contentDescription = "Detected face",
                                    size = 48.dp,
                                    isPet = person.isPet,
                                    borderColor = MaterialTheme.colorScheme.primary
                                )
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = "Detected as ${person.displayTitle}",
                                        style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                                        color = MaterialTheme.colorScheme.primary,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                    val detailSubtitle = when {
                                        singlePhotoDetail.isGroupPhoto && otherNamed.isNotEmpty() ->
                                            "Group photo (${singlePhotoDetail.totalFacesCount} faces) · Also tagged: ${otherNamed.joinToString(", ")}"
                                        singlePhotoDetail.isGroupPhoto ->
                                            "Group photo (${singlePhotoDetail.totalFacesCount} faces) · Highlighted face will be changed"
                                        else ->
                                            "1 face detected · Tap to inspect full photo"
                                    }
                                    Text(
                                        text = detailSubtitle,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        maxLines = 2,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        }
                    }
                } else if (selectedFaceDetails.size >= 2) {
                    val groupCount = selectedFaceDetails.count { it.isGroupPhoto }
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(
                            text = if (groupCount > 0) {
                                "Detected faces (${selectedFaceDetails.size} · $groupCount group) — tap to inspect, × to keep"
                            } else {
                                "Detected faces (${selectedFaceDetails.size}) — tap to inspect, × to keep"
                            },
                            style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Medium),
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        LazyRow(
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            contentPadding = PaddingValues(horizontal = 2.dp)
                        ) {
                            lazyRowItemsIndexed(
                                items = selectedFaceDetails,
                                key = { _, info -> "face_prev_${info.photo.id}" }
                            ) { idx, info ->
                                Surface(
                                    shape = RoundedCornerShape(16.dp),
                                    color = MaterialTheme.colorScheme.surfaceContainer,
                                    border = BorderStroke(
                                        width = if (info.isGroupPhoto) 1.1.dp else 0.75.dp,
                                        color = if (info.isGroupPhoto) MaterialTheme.colorScheme.primary.copy(alpha = 0.65f)
                                        else MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f)
                                    ),
                                    modifier = Modifier
                                        .width(86.dp)
                                        .clip(RoundedCornerShape(16.dp))
                                        .clickable {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            inspectorInitialIndex = idx
                                        }
                                ) {
                                    Box(modifier = Modifier.padding(6.dp)) {
                                        Column(
                                            horizontalAlignment = Alignment.CenterHorizontally,
                                            modifier = Modifier.fillMaxWidth()
                                        ) {
                                            Spacer(Modifier.height(4.dp))
                                            PersonAvatar(
                                                cropPath = info.primaryDetectedFace?.cropPath ?: person.coverCropPath,
                                                contentDescription = "Detected face",
                                                size = 54.dp,
                                                isPet = person.isPet,
                                                borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.55f)
                                            )
                                            Spacer(Modifier.height(4.dp))
                                            if (info.isGroupPhoto) {
                                                Row(
                                                    verticalAlignment = Alignment.CenterVertically,
                                                    horizontalArrangement = Arrangement.spacedBy(2.dp)
                                                ) {
                                                    Icon(
                                                        imageVector = Icons.Rounded.Groups,
                                                        contentDescription = null,
                                                        tint = MaterialTheme.colorScheme.primary,
                                                        modifier = Modifier.size(12.dp)
                                                    )
                                                    Text(
                                                        text = "${info.totalFacesCount} faces",
                                                        fontSize = 10.sp,
                                                        fontWeight = FontWeight.SemiBold,
                                                        color = MaterialTheme.colorScheme.primary,
                                                        maxLines = 1
                                                    )
                                                }
                                            } else {
                                                Text(
                                                    text = "1 face",
                                                    fontSize = 10.sp,
                                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                                    maxLines = 1
                                                )
                                            }
                                        }
                                        // 1-tap unselect if this face actually IS the right person!
                                        Box(
                                            modifier = Modifier
                                                .align(Alignment.TopEnd)
                                                .size(20.dp)
                                                .clip(CircleShape)
                                                .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                                                .clickable {
                                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                    viewModel.toggleSelection(info.photo.id)
                                                },
                                            contentAlignment = Alignment.Center
                                        ) {
                                            Icon(
                                                imageVector = Icons.Rounded.Close,
                                                contentDescription = "Keep in ${person.displayTitle}",
                                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                                modifier = Modifier.size(12.dp)
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Quick "+ New person" inline creation card
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = if (showCreateNewField) MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.35f)
                    else MaterialTheme.colorScheme.surfaceContainer,
                    border = BorderStroke(
                        width = if (showCreateNewField) 1.2.dp else 0.75.dp,
                        color = if (showCreateNewField) MaterialTheme.colorScheme.primary
                        else MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f)
                    ),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable(enabled = !showCreateNewField) { showCreateNewField = true }
                            .padding(horizontal = 14.dp, vertical = 11.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(34.dp)
                                    .clip(CircleShape)
                                    .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)),
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.PersonAdd,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(18.dp)
                                )
                            }
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "Move to a new $kindWord",
                                    style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold)
                                )
                                Text(
                                    text = "Create a separate $kindWord group (name optional)",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }

                        var selectedNewPetSpecies by remember(person.entityKind) {
                            mutableStateOf(PetRecognitionEngine.PetSpecies.fromEntityKind(person.entityKind))
                        }
                        AnimatedVisibility(visible = showCreateNewField) {
                            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                                if (person.isPet) {
                                    val newPetRowState = rememberLazyListState()
                                    LazyRow(
                                        state = newPetRowState,
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .horizontalScrollEdgeFade(newPetRowState),
                                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                                    ) {
                                        lazyRowItems(
                                            items = PetRecognitionEngine.PetSpecies.entries,
                                            key = { "new_pet_sp_${it.entityKind}" }
                                        ) { sp ->
                                            FilterChip(
                                                selected = selectedNewPetSpecies == sp,
                                                onClick = {
                                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                    selectedNewPetSpecies = sp
                                                },
                                                label = { Text(sp.displayLabel, fontSize = 12.sp) }
                                            )
                                        }
                                    }
                                }
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    OutlinedTextField(
                                        value = newPersonName,
                                        onValueChange = { newPersonName = it },
                                        placeholder = { Text("Name (optional)…") },
                                        singleLine = true,
                                        shape = RoundedCornerShape(14.dp),
                                        modifier = Modifier.weight(1f)
                                    )
                                    Button(
                                        onClick = {
                                            showWrongPersonSheet = false
                                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                            viewModel.reassignSelectedToPerson(
                                                targetPersonId = null,
                                                newPersonName = newPersonName,
                                                newEntityKind = if (person.isPet) selectedNewPetSpecies?.entityKind else null
                                            )
                                        },
                                        shape = RoundedCornerShape(14.dp)
                                    ) {
                                        Text("Move", fontWeight = FontWeight.SemiBold)
                                    }
                                }
                            }
                        }
                    }
                }

                // Existing people / pets picker grid ("It's this person instead")
                if (sameKindOtherPersons.isNotEmpty()) {
                    Text(
                        text = "It's this $kindWord instead",
                        style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                        color = MaterialTheme.colorScheme.primary
                    )

                    if (sameKindOtherPersons.size >= 6) {
                        OutlinedTextField(
                            value = searchQuery,
                            onValueChange = { searchQuery = it },
                            placeholder = { Text("Search ${if (person.isPet) "pets" else "people"}…") },
                            leadingIcon = { Icon(Icons.Rounded.Search, contentDescription = null) },
                            singleLine = true,
                            shape = RoundedCornerShape(14.dp),
                            modifier = Modifier.fillMaxWidth()
                        )
                    }

                    if (filteredCandidates.isEmpty()) {
                        Text(
                            text = "No matching ${if (person.isPet) "pets" else "people"} found.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(vertical = 8.dp)
                        )
                    } else {
                        LazyVerticalGrid(
                            columns = GridCells.Fixed(4),
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(max = 260.dp)
                        ) {
                            items(filteredCandidates, key = { "move_${it.person.personId}" }) { item ->
                                val candidate = item.person
                                val alreadyInPhoto = item.alreadyInPhoto || candidate.personId in alreadyTaggedPersonIdsInSingle
                                Column(
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(16.dp))
                                        .clickable {
                                            showWrongPersonSheet = false
                                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                            viewModel.reassignSelectedToPerson(targetPersonId = candidate.personId)
                                        }
                                        .padding(4.dp)
                                ) {
                                    PersonAvatar(
                                        cropPath = candidate.coverCropPath,
                                        contentDescription = candidate.displayTitle,
                                        size = 64.dp,
                                        isFavorite = candidate.isFavorite,
                                        isPet = candidate.isPet,
                                        borderColor = if (item.isLikelyMatch) MaterialTheme.colorScheme.primary else null
                                    )
                                    Spacer(Modifier.height(5.dp))
                                    Text(
                                        text = candidate.displayTitle,
                                        fontSize = 11.5.sp,
                                        fontWeight = if (item.isLikelyMatch) FontWeight.SemiBold else FontWeight.Medium,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        textAlign = TextAlign.Center
                                    )
                                    val sub = when {
                                        alreadyInPhoto -> "In photo"
                                        item.isLikelyMatch && item.similarityPercent >= 25 -> "${item.similarityPercent}% match"
                                        candidate.isPet && candidate.isNamed && !candidate.petSpeciesLabel.isNullOrBlank() ->
                                            "${candidate.petSpeciesLabel} · ${candidate.photoCount}"
                                        else -> "${candidate.photoCount}"
                                    }
                                    Text(
                                        text = sub,
                                        fontSize = 10.sp,
                                        fontWeight = if (alreadyInPhoto || item.isLikelyMatch) FontWeight.SemiBold else FontWeight.Normal,
                                        color = if (alreadyInPhoto || item.isLikelyMatch) MaterialTheme.colorScheme.primary
                                        else MaterialTheme.colorScheme.onSurfaceVariant,
                                        maxLines = 1
                                    )
                                }
                            }
                        }
                    }
                }

                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f))

                // Destructive fallback: just remove without assigning to anyone else
                Surface(
                    shape = RoundedCornerShape(16.dp),
                    color = MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.45f),
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(16.dp))
                        .clickable {
                            showWrongPersonSheet = false
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            viewModel.removeSelectedFromPerson()
                        }
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.Center
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.PersonRemove,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.error,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = "Just remove from ${person.displayTitle}",
                            style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                            color = MaterialTheme.colorScheme.error
                        )
                    }
                }

                Spacer(Modifier.height(4.dp))
            }
        }

        // Full-Screen Face Box Inspector Dialog (back returns straight to "Not <Name>?" sheet!)
        inspectorInitialIndex?.let { startIdx ->
            if (selectedFaceDetails.isNotEmpty()) {
                FaceBoxPhotoInspectorDialog(
                    photos = selectedFaceDetails,
                    initialIndex = startIdx.coerceIn(0, selectedFaceDetails.lastIndex),
                    currentPersonName = person.displayTitle,
                    onKeepPhoto = { photoId ->
                        viewModel.toggleSelection(photoId)
                        if (selectedFaceDetails.size <= 1) {
                            inspectorInitialIndex = null
                        }
                    },
                    onDismiss = { inspectorInitialIndex = null }
                )
            }
        }
    }

    // Choose Cover Portrait Bottom Sheet
    if (showCoverPickerSheet && person != null) {
        val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        ModalBottomSheet(
            onDismissRequest = { showCoverPickerSheet = false },
            sheetState = sheetState,
            shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Text(
                    text = "Choose profile photo",
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
                )
                val sortedCoverFaces = remember(uiState.personFaces, person.coverCropPath) {
                    uiState.personFaces.sortedWith(
                        compareByDescending<com.luminagallery.drive.data.local.dao.LightFaceRow> {
                            if (it.cropPath == person.coverCropPath) 1 else 0
                        }.thenByDescending { it.qualityScore }
                    )
                }
                LazyVerticalGrid(
                    columns = GridCells.Fixed(4),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(max = 360.dp)
                ) {
                    items(sortedCoverFaces, key = { it.faceId }) { face ->
                        val isCurrent = face.cropPath == person.coverCropPath
                        Box(
                            contentAlignment = Alignment.Center,
                            modifier = Modifier
                                .clip(CircleShape)
                                .clickable {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    viewModel.setCoverFace(face.faceId)
                                    showCoverPickerSheet = false
                                }
                        ) {
                            PersonAvatar(
                                cropPath = face.cropPath,
                                contentDescription = null,
                                size = 72.dp,
                                isPet = person.isPet,
                                isSelected = isCurrent
                            )
                        }
                    }
                }
                Spacer(Modifier.height(8.dp))
            }
        }
    }

    if (showCollagePdfSheet) {
        val photosForCreation = remember(uiState.selectedIds, uiState.photos) {
            uiState.photos.filter { it.id in uiState.selectedIds && !it.isVideo }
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

    uiState.infoItem?.let { item ->
        ExifMetadataBottomSheet(
            item = item,
            driveFolderPath = uiState.infoFolderPath,
            onDismiss = viewModel::closeInfoSheet,
            onCopiedMessage = viewModel::showMessage,
            onOpenPerson = { targetPid ->
                viewModel.closeInfoSheet()
                if (targetPid != personId) onOpenPerson(targetPid)
            }
        )
    }
}

internal data class FittedFaceRect(
    val left: Float,
    val top: Float,
    val width: Float,
    val height: Float
)

internal data class FaceZoomTransform(
    val scale: Float,
    val panX: Float,
    val panY: Float
)

/**
 * Computes the exact `(scale, panX, panY)` transform that frames [faceRect] smoothly in the
 * center of a `(containerW x containerH)` viewport at comfortable close-up magnification
 * (`1.85x..3.8x`), clamped cleanly so the image never detaches from the viewport borders.
 */
internal fun computeFocusFaceTransform(
    containerW: Float,
    containerH: Float,
    faceRect: FittedFaceRect
): FaceZoomTransform {
    if (containerW <= 1f || containerH <= 1f) return FaceZoomTransform(1f, 0f, 0f)
    val targetFrac = 0.42f
    val rawScale = min(
        (containerW * targetFrac) / faceRect.width.coerceAtLeast(12f),
        (containerH * targetFrac) / faceRect.height.coerceAtLeast(12f)
    )
    val scale = rawScale.coerceIn(1.85f, 3.8f)
    val faceCx = faceRect.left + faceRect.width * 0.5f
    val faceCy = faceRect.top + faceRect.height * 0.5f
    val maxPanX = (containerW * (scale - 1f)) * 0.5f
    val maxPanY = (containerH * (scale - 1f)) * 0.5f
    val panX = ((containerW * 0.5f - faceCx) * scale).coerceIn(-maxPanX, maxPanX)
    val panY = ((containerH * 0.5f - faceCy) * scale).coerceIn(-maxPanY, maxPanY)
    return FaceZoomTransform(scale = scale, panX = panX, panY = panY)
}

@Composable
private fun CombineCandidateRowCard(
    cand: CombineCandidateUi,
    picked: Boolean,
    onTogglePick: () -> Unit,
    onPreview: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = if (picked) {
            MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)
        } else {
            MaterialTheme.colorScheme.surfaceContainerLowest
        },
        border = BorderStroke(
            width = if (picked) 1.5.dp else if (cand.tier == FaceClusteringEngine.CombineMatchTier.STRONG) 1.1.dp else 1.dp,
            color = when {
                picked -> MaterialTheme.colorScheme.primary
                cand.tier == FaceClusteringEngine.CombineMatchTier.STRONG -> MaterialTheme.colorScheme.primary.copy(alpha = 0.45f)
                else -> MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.35f)
            }
        ),
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onTogglePick)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Box(
                modifier = Modifier
                    .clip(CircleShape)
                    .clickable(onClick = onPreview)
            ) {
                PersonAvatar(
                    cropPath = cand.person.coverCropPath,
                    contentDescription = "Preview ${cand.person.displayTitle}",
                    size = 54.dp,
                    isSelected = picked,
                    isPet = cand.person.isPet,
                    borderColor = if (cand.tier == FaceClusteringEngine.CombineMatchTier.STRONG) {
                        MaterialTheme.colorScheme.primary.copy(alpha = 0.7f)
                    } else null
                )
            }

            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(3.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = cand.person.displayTitle,
                        style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f, fill = false)
                    )
                    when {
                        cand.tier == FaceClusteringEngine.CombineMatchTier.STRONG -> {
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = MaterialTheme.colorScheme.primary
                            ) {
                                Text(
                                    text = if (cand.similarityPercent >= 20) "Best · ${cand.similarityPercent}%" else "Best match",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onPrimary,
                                    modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                                )
                            }
                        }
                        cand.tier == FaceClusteringEngine.CombineMatchTier.LIKELY -> {
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = MaterialTheme.colorScheme.primaryContainer
                            ) {
                                Text(
                                    text = if (cand.similarityPercent >= 20) "${cand.similarityPercent}% match" else "Likely",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                                    modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                                )
                            }
                        }
                        cand.tier == FaceClusteringEngine.CombineMatchTier.EARLIER_ERA -> {
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.85f)
                            ) {
                                Text(
                                    text = if (cand.person.isInfantOrToddler) "Baby" else "Earlier",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onTertiaryContainer,
                                    modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                                )
                            }
                        }
                        !cand.sharesPhoto && cand.similarityPercent >= 18 -> {
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = MaterialTheme.colorScheme.surfaceContainerHighest
                            ) {
                                Text(
                                    text = "${cand.similarityPercent}%",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                                )
                            }
                        }
                    }
                }
                Text(
                    text = cand.subtitleHint,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }

            IconButton(
                onClick = onPreview,
                modifier = Modifier.size(34.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.ZoomIn,
                    contentDescription = "Inspect full photos",
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(19.dp)
                )
            }

            Icon(
                imageVector = if (picked) Icons.Rounded.CheckCircle else Icons.Rounded.RadioButtonUnchecked,
                contentDescription = if (picked) "Selected" else "Not selected",
                tint = if (picked) {
                    MaterialTheme.colorScheme.primary
                } else {
                    MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.5f)
                },
                modifier = Modifier.size(22.dp)
            )
        }
    }
}

/**
 * Projects a normalized `[0..1]` face bounding box onto the exact pixel rectangle of a
 * `ContentScale.Fit` image drawn inside a `(containerW x containerH)` box.
 */
internal fun computeFittedFaceRect(
    containerW: Float,
    containerH: Float,
    imageW: Float,
    imageH: Float,
    bboxLeft: Float,
    bboxTop: Float,
    bboxRight: Float,
    bboxBottom: Float
): FittedFaceRect? {
    if (!containerW.isFinite() || !containerH.isFinite() || !imageW.isFinite() || !imageH.isFinite()) return null
    if (!bboxLeft.isFinite() || !bboxTop.isFinite() || !bboxRight.isFinite() || !bboxBottom.isFinite()) return null
    if (containerW <= 0f || containerH <= 0f || imageW <= 0f || imageH <= 0f) return null
    if (bboxRight <= bboxLeft || bboxBottom <= bboxTop) return null
    val scale = min(containerW / imageW, containerH / imageH)
    val drawnW = imageW * scale
    val drawnH = imageH * scale
    val offsetX = (containerW - drawnW) * 0.5f
    val offsetY = (containerH - drawnH) * 0.5f
    val l = offsetX + bboxLeft.coerceIn(0f, 1f) * drawnW
    val t = offsetY + bboxTop.coerceIn(0f, 1f) * drawnH
    val r = offsetX + bboxRight.coerceIn(0f, 1f) * drawnW
    val b = offsetY + bboxBottom.coerceIn(0f, 1f) * drawnH
    val w = (r - l).coerceAtLeast(1f)
    val h = (b - t).coerceAtLeast(1f)
    return FittedFaceRect(left = l, top = t, width = w, height = h)
}

@Composable
private fun FaceHighlightedPhotoOverlay(
    info: SelectedWrongPersonPhotoInfo,
    currentPersonName: String,
    compactLabels: Boolean,
    isCurrentPersonPet: Boolean = false,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val container = LocalAppContainer.current
    val imageLoader = LocalGalleryImageLoader.current
    val density = LocalDensity.current
    val activePersonBlue = Color(0xFF3B8BFF)
    val otherFaceGray = Color(0xFFA8B0BC)

    val item = info.photo
    val decodeMaxPx = if (compactLabels) 900 else 1440
    val imageModel = remember(item.id, item.localContentUri, item.thumbnailLink, item.isVideo, decodeMaxPx) {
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
                    isUnmeteredWifi = true,
                    isVideo = item.isVideo,
                    sizeBytes = item.sizeBytes,
                    requestedMaxPx = decodeMaxPx
                )
            }
        }
        ImageRequest.Builder(context)
            .data(data)
            .size(decodeMaxPx)
            .crossfade(true)
            .build()
    }

    var intrinsicSize by remember(item.id) {
        val fallbackW = (item.effectiveWidth ?: 0).toFloat()
        val fallbackH = (item.effectiveHeight ?: 0).toFloat()
        mutableStateOf(
            if (fallbackW > 0f && fallbackH > 0f) Size(fallbackW, fallbackH) else Size.Unspecified
        )
    }

    BoxWithConstraints(modifier = modifier) {
        val containerW = constraints.maxWidth.toFloat()
        val containerH = constraints.maxHeight.toFloat()

        AsyncImage(
            model = imageModel,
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

        if (intrinsicSize != Size.Unspecified && intrinsicSize.width > 0f && intrinsicSize.height > 0f) {
            val fittedImageRect = remember(containerW, containerH, intrinsicSize) {
                val scale = min(containerW / intrinsicSize.width, containerH / intrinsicSize.height)
                val drawnW = intrinsicSize.width * scale
                val drawnH = intrinsicSize.height * scale
                val ox = (containerW - drawnW) * 0.5f
                val oy = (containerH - drawnH) * 0.5f
                androidx.compose.ui.geometry.Rect(ox, oy, ox + drawnW, oy + drawnH)
            }
            val otherRects = remember(info.otherFacesInPhoto, containerW, containerH, intrinsicSize) {
                info.otherFacesInPhoto.mapNotNull { f ->
                    computeFittedFaceRect(
                        containerW = containerW,
                        containerH = containerH,
                        imageW = intrinsicSize.width,
                        imageH = intrinsicSize.height,
                        bboxLeft = f.bboxLeft,
                        bboxTop = f.bboxTop,
                        bboxRight = f.bboxRight,
                        bboxBottom = f.bboxBottom
                    )?.let { f to it }
                }
            }
            val currentRects = remember(info.detectedFacesForCurrentPerson, containerW, containerH, intrinsicSize) {
                info.detectedFacesForCurrentPerson.mapNotNull { f ->
                    computeFittedFaceRect(
                        containerW = containerW,
                        containerH = containerH,
                        imageW = intrinsicSize.width,
                        imageH = intrinsicSize.height,
                        bboxLeft = f.bboxLeft,
                        bboxTop = f.bboxTop,
                        bboxRight = f.bboxRight,
                        bboxBottom = f.bboxBottom
                    )?.let { f to it }
                }
            }

            Canvas(modifier = Modifier.fillMaxSize()) {
                for ((face, rect) in otherRects) {
                    val faceRect = androidx.compose.ui.geometry.Rect(rect.left, rect.top, rect.left + rect.width, rect.top + rect.height)
                    val isPet = face.faceId.contains("_pet")
                    drawCameraFocusBrackets(
                        rect = faceRect,
                        isAccent = false,
                        isPet = isPet,
                        bounds = fittedImageRect
                    )
                }

                for ((face, rect) in currentRects) {
                    val faceRect = androidx.compose.ui.geometry.Rect(rect.left, rect.top, rect.left + rect.width, rect.top + rect.height)
                    val isPet = face.faceId.contains("_pet") || isCurrentPersonPet
                    drawCameraFocusBrackets(
                        rect = faceRect,
                        isAccent = true,
                        isPet = isPet,
                        bounds = fittedImageRect
                    )
                }
            }

            // Muted gray name tags under other faces in group photos
            val pillMarginPx = with(density) { 4.dp.toPx() }
            val approxPillW = with(density) { if (compactLabels) 90.dp.toPx() else 120.dp.toPx() }
            val approxPillH = with(density) { 22.dp.toPx() }

            for ((face, rect) in otherRects) {
                val label = face.personName.takeIf { it.isNotBlank() } ?: continue
                val pillX = (rect.left + rect.width * 0.5f - approxPillW * 0.5f)
                    .coerceIn(pillMarginPx, (containerW - approxPillW - pillMarginPx).coerceAtLeast(pillMarginPx))
                val belowY = rect.top + rect.height + pillMarginPx
                val pillY = if (belowY + approxPillH <= containerH - pillMarginPx) {
                    belowY
                } else {
                    (rect.top - approxPillH - pillMarginPx).coerceAtLeast(pillMarginPx)
                }
                Surface(
                    shape = RoundedCornerShape(50),
                    color = Color(0xCC242830),
                    modifier = Modifier
                        .offset { IntOffset(pillX.roundToInt(), pillY.roundToInt()) }
                        .border(0.7.dp, otherFaceGray.copy(alpha = 0.45f), RoundedCornerShape(50))
                ) {
                    Text(
                        text = label,
                        color = Color(0xFFD5DAE2),
                        fontSize = if (compactLabels) 9.5.sp else 11.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                    )
                }
            }

            // Vibrant blue pill on the exact face detected as the current person
            val targetPillW = with(density) { if (compactLabels) 118.dp.toPx() else 168.dp.toPx() }
            for ((_, rect) in currentRects) {
                val pillX = (rect.left + rect.width * 0.5f - targetPillW * 0.5f)
                    .coerceIn(pillMarginPx, (containerW - targetPillW - pillMarginPx).coerceAtLeast(pillMarginPx))
                val belowY = rect.top + rect.height + pillMarginPx
                val pillY = if (belowY + approxPillH <= containerH - pillMarginPx) {
                    belowY
                } else {
                    (rect.top - approxPillH - pillMarginPx).coerceAtLeast(pillMarginPx)
                }
                Surface(
                    shape = RoundedCornerShape(50),
                    color = activePersonBlue,
                    shadowElevation = 4.dp,
                    modifier = Modifier.offset { IntOffset(pillX.roundToInt(), pillY.roundToInt()) }
                ) {
                    Text(
                        text = if (compactLabels) currentPersonName else "Detected as $currentPersonName",
                        color = Color.White,
                        fontSize = if (compactLabels) 10.sp else 11.5.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                }
            }
        }
    }
}

@Composable
private fun FaceBoxPhotoInspectorDialog(
    photos: List<SelectedWrongPersonPhotoInfo>,
    initialIndex: Int,
    currentPersonName: String,
    onKeepPhoto: (photoId: String) -> Unit,
    onDismiss: () -> Unit
) {
    val pagerState = rememberPagerState(
        initialPage = initialIndex.coerceIn(0, (photos.size - 1).coerceAtLeast(0)),
        pageCount = { photos.size }
    )
    val activeInfo = photos.getOrNull(pagerState.currentPage) ?: photos.firstOrNull() ?: return
    val scope = rememberCoroutineScope()
    val dialogReveal = remember { Animatable(0f) }
    var isDismissing by remember { mutableStateOf(false) }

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

    Dialog(
        onDismissRequest = ::dismissSmooth,
        properties = DialogProperties(
            usePlatformDefaultWidth = false,
            decorFitsSystemWindows = false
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
            HorizontalPager(
                state = pagerState,
                key = { idx -> photos.getOrNull(idx)?.photo?.id ?: idx },
                modifier = Modifier
                    .fillMaxSize()
                    .blockSystemEdgeBackHorizontalScroll()
            ) { page ->
                val info = photos.getOrNull(page) ?: return@HorizontalPager
                val pageScope = rememberCoroutineScope()
                val scaleAnim = remember(info.photo.id) { Animatable(1f) }
                val panXAnim = remember(info.photo.id) { Animatable(0f) }
                val panYAnim = remember(info.photo.id) { Animatable(0f) }
                var boxSize by remember { mutableStateOf(IntSize.Zero) }
                val zoomSpring = remember { spring<Float>(dampingRatio = 0.84f, stiffness = 440f) }

                fun animateFocusOrReset() {
                    if (scaleAnim.value > 1.08f) {
                        pageScope.launch { scaleAnim.animateTo(1f, zoomSpring) }
                        pageScope.launch { panXAnim.animateTo(0f, zoomSpring) }
                        pageScope.launch { panYAnim.animateTo(0f, zoomSpring) }
                    } else {
                        val primary = info.primaryDetectedFace
                        val imgW = (info.photo.effectiveWidth ?: 0).toFloat()
                        val imgH = (info.photo.effectiveHeight ?: 0).toFloat()
                        val fitted = if (primary != null && imgW > 0f && imgH > 0f && boxSize.width > 0 && boxSize.height > 0) {
                            computeFittedFaceRect(
                                containerW = boxSize.width.toFloat(),
                                containerH = boxSize.height.toFloat(),
                                imageW = imgW,
                                imageH = imgH,
                                bboxLeft = primary.bboxLeft,
                                bboxTop = primary.bboxTop,
                                bboxRight = primary.bboxRight,
                                bboxBottom = primary.bboxBottom
                            )
                        } else null
                        val tf = if (fitted != null) {
                            computeFocusFaceTransform(boxSize.width.toFloat(), boxSize.height.toFloat(), fitted)
                        } else {
                            FaceZoomTransform(2.5f, 0f, 0f)
                        }
                        pageScope.launch { scaleAnim.animateTo(tf.scale, zoomSpring) }
                        pageScope.launch { panXAnim.animateTo(tf.panX, zoomSpring) }
                        pageScope.launch { panYAnim.animateTo(tf.panY, zoomSpring) }
                    }
                }

                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(top = 84.dp, bottom = 112.dp, start = 8.dp, end = 8.dp)
                        .onSizeChanged { boxSize = it }
                        .pointerInput(info.photo.id) {
                            detectTapGestures(onDoubleTap = { animateFocusOrReset() })
                        }
                        .pointerInput(info.photo.id) {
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
                                        curScale = (curScale * zoomChange).coerceIn(1f, 5f)
                                        val maxX = (boxSize.width * (curScale - 1f)) * 0.5f
                                        val maxY = (boxSize.height * (curScale - 1f)) * 0.5f
                                        if (curScale <= 1.02f) {
                                            curPanX = 0f
                                            curPanY = 0f
                                        } else {
                                            curPanX = (curPanX + panChange.x).coerceIn(-maxX, maxX)
                                            curPanY = (curPanY + panChange.y).coerceIn(-maxY, maxY)
                                        }
                                        val ts = curScale; val tx = curPanX; val ty = curPanY
                                        pageScope.launch {
                                            scaleAnim.snapTo(ts)
                                            panXAnim.snapTo(tx)
                                            panYAnim.snapTo(ty)
                                        }
                                        event.changes.forEach { it.consume() }
                                    }
                                }
                            }
                        }
                ) {
                    FaceHighlightedPhotoOverlay(
                        info = info,
                        currentPersonName = currentPersonName,
                        compactLabels = false,
                        modifier = Modifier
                            .fillMaxSize()
                            .graphicsLayer {
                                scaleX = scaleAnim.value
                                scaleY = scaleAnim.value
                                translationX = panXAnim.value
                                translationY = panYAnim.value
                            }
                    )
                }
            }

            // Top bar
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.TopCenter)
                    .background(Color.Black.copy(alpha = 0.65f))
                    .statusBarsPadding()
                    .padding(horizontal = 8.dp, vertical = 8.dp)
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
                        text = if (activeInfo.isGroupPhoto) {
                            "Group photo · ${activeInfo.totalFacesCount} faces"
                        } else {
                            "Detected face"
                        },
                        style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                        color = Color.White,
                        maxLines = 1
                    )
                    Text(
                        text = if (photos.size > 1) {
                            "Photo ${pagerState.currentPage + 1} of ${photos.size} · Highlighted face is tagged as $currentPersonName"
                        } else {
                            "Highlighted face is tagged as $currentPersonName"
                        },
                        style = MaterialTheme.typography.labelSmall,
                        color = Color.White.copy(alpha = 0.78f),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }

            // Bottom legend & quick "Actually this IS <Name> — keep it" action
            Surface(
                color = Color.Black.copy(alpha = 0.72f),
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.BottomCenter)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .navigationBarsPadding()
                        .padding(horizontal = 16.dp, vertical = 12.dp)
                ) {
                    PersonAvatar(
                        cropPath = activeInfo.primaryDetectedFace?.cropPath,
                        contentDescription = null,
                        size = 44.dp,
                        borderColor = MaterialTheme.colorScheme.primary
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Boxed face = $currentPersonName",
                            style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                            color = Color.White
                        )
                        val others = activeInfo.otherFacesInPhoto.map { it.personName }.filter { it.isNotBlank() }.distinct()
                        if (others.isNotEmpty()) {
                            Text(
                                text = "Also in photo: ${others.joinToString(", ")}",
                                style = MaterialTheme.typography.labelSmall,
                                color = Color.White.copy(alpha = 0.76f),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                    TextButton(onClick = { onKeepPhoto(activeInfo.photo.id) }) {
                        Text(
                            text = "Keep in $currentPersonName",
                            color = MaterialTheme.colorScheme.primary,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun UnifiedPersonReviewBannerCard(
    summary: PersonReviewBannerSummary,
    isPet: Boolean,
    onReview: () -> Unit,
    onDismiss: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.42f),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.24f)),
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 4.dp)
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onReview)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 12.dp, end = 6.dp, top = 10.dp, bottom = 10.dp)
        ) {
            val preview = summary.previewCropPaths.take(3)
            if (preview.isNotEmpty()) {
                Box(modifier = Modifier.width((34 + (preview.size - 1).coerceAtLeast(0) * 18).dp)) {
                    preview.forEachIndexed { idx, cropPath ->
                        Box(modifier = Modifier.offset(x = (idx * 18).dp)) {
                            PersonAvatar(
                                cropPath = cropPath,
                                contentDescription = null,
                                size = 34.dp,
                                isPet = isPet,
                                borderColor = MaterialTheme.colorScheme.background
                            )
                        }
                    }
                }
            }
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = summary.title,
                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = summary.subtitle,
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
                    text = summary.actionLabel,
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onPrimary,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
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

/**
 * Unified Samsung/Apple Photos–grade back-to-back review sheet for a person or pet:
 * flows continuously through Same-Person Merge Suggestions -> Possible Matches -> Uncertain
 * Auto-Grouped Photos without closing, then performs an automatic in-sheet follow-up check if
 * confirmations unlocked any additional matches!
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun PersonUnifiedReviewSheet(
    person: PersonSummary,
    items: List<PersonReviewItem>,
    sameKindOtherPersons: List<PersonSummary>,
    isUnmeteredWifi: Boolean,
    loadRankedReassignTargets: suspend (faceId: String, itemId: String) -> List<ReassignCandidateUi>,
    onInspectMergePerson: (PersonMergeSuggestionUi, Int) -> Unit,
    onAcceptMerge: (PersonMergeSuggestionUi) -> Unit,
    onDismissMerge: (PersonMergeSuggestionUi) -> Unit,
    onConfirmPossible: (PossibleFaceMatchUi) -> Unit,
    onRejectPossible: (PossibleFaceMatchUi) -> Unit,
    onKeepUncertain: (UncertainFaceMatchUi) -> Unit,
    onRemoveUncertain: (UncertainFaceMatchUi) -> Unit,
    onReassignUncertain: (UncertainFaceMatchUi, targetPersonId: String?, newPersonName: String) -> Unit,
    onDismiss: () -> Unit
) {
    val active = items.firstOrNull() ?: return
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val haptic = LocalHapticFeedback.current
    val displayName = person.displayTitle
    val activeKey = active.key

    var showZoomInspector by remember(activeKey) { mutableStateOf(false) }
    var showNotThisChooser by remember(activeKey) { mutableStateOf(false) }
    var rankedReassignTargets by remember(activeKey) { mutableStateOf<List<ReassignCandidateUi>>(emptyList()) }

    val firstItemKeyHolder = remember { arrayOfNulls<String>(1) }
    val isInitialItem = remember(activeKey) {
        if (firstItemKeyHolder[0] == null) {
            firstItemKeyHolder[0] = activeKey
            true
        } else {
            firstItemKeyHolder[0] == activeKey
        }
    }
    val activeShownAtMs = remember(activeKey) {
        if (isInitialItem) 0L else android.os.SystemClock.uptimeMillis()
    }
    var isTapReady by remember(activeKey) { mutableStateOf(isInitialItem) }
    LaunchedEffect(activeKey) {
        if (!isInitialItem) {
            kotlinx.coroutines.delay(REVIEW_CARD_TAP_GUARD_MS)
            isTapReady = true
        }
    }
    val actionRowAlpha by animateFloatAsState(
        targetValue = if (isTapReady) 1f else 0.58f,
        animationSpec = tween(durationMillis = 160),
        label = "UnifiedReviewActionSettleAlpha"
    )
    var tappedKey by remember(activeKey) { mutableStateOf<String?>(null) }
    LaunchedEffect(tappedKey) {
        if (tappedKey != null) {
            kotlinx.coroutines.delay(900L)
            tappedKey = null
        }
    }
    fun guardTap(action: () -> Unit) {
        if (tappedKey == active.key) return
        if (activeShownAtMs > 0L && android.os.SystemClock.uptimeMillis() - activeShownAtMs < REVIEW_CARD_TAP_GUARD_MS) return
        tappedKey = active.key
        action()
    }

    LaunchedEffect(activeKey, showNotThisChooser) {
        if (showNotThisChooser && active is PersonReviewItem.Uncertain && rankedReassignTargets.isEmpty() && sameKindOtherPersons.isNotEmpty()) {
            rankedReassignTargets = loadRankedReassignTargets(active.match.faceId, active.match.item.id)
        }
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
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            val titleText = when (active) {
                is PersonReviewItem.Merge -> if (person.isPet) "Same pet?" else "Same person?"
                is PersonReviewItem.Possible -> "Is this $displayName?"
                is PersonReviewItem.Uncertain -> "Still $displayName?"
            }
            val subtitleText = when (active) {
                is PersonReviewItem.Merge -> {
                    val pct = ((active.suggestion.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
                    "${items.size} left · Combine ${active.suggestion.target.photoCount} + ${active.suggestion.source.photoCount} photos ($pct%)"
                }
                is PersonReviewItem.Possible -> {
                    val pct = ((active.match.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
                    val datePart = active.match.item.fullDateLabel.takeIf { it.isNotBlank() }
                    buildString {
                        append("${items.size} left · $pct% match")
                        if (datePart != null) append(" · $datePart")
                    }
                }
                is PersonReviewItem.Uncertain -> {
                    val pct = ((active.match.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
                    val datePart = active.match.item.fullDateLabel.takeIf { it.isNotBlank() }
                    buildString {
                        append("${items.size} left · $pct% confidence")
                        if (datePart != null) append(" · $datePart")
                    }
                }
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
                        cropPath = person.coverCropPath,
                        contentDescription = displayName,
                        size = 40.dp,
                        isPet = person.isPet
                    )
                    Column {
                        Text(
                            text = titleText,
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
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
                }
                IconButton(onClick = onDismiss) {
                    Icon(Icons.Rounded.Close, contentDescription = "Close")
                }
            }

            AnimatedContent(
                targetState = active,
                contentKey = { it.key },
                transitionSpec = {
                    (fadeIn(tween(200, easing = FastOutSlowInEasing)) +
                        slideInHorizontally(tween(220, easing = FastOutSlowInEasing)) { (it * 0.12f).toInt() }) togetherWith
                        (fadeOut(tween(150)) + slideOutHorizontally(tween(170)) { -(it * 0.12f).toInt() })
                },
                label = "UnifiedPersonReviewCard"
            ) { displayed ->
                when (displayed) {
                    is PersonReviewItem.Merge -> {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 22.dp),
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
                    }

                    is PersonReviewItem.Possible -> {
                        ReviewPhotoFacePreviewBox(
                            item = displayed.match.item,
                            targetFaceId = displayed.match.faceId,
                            targetLabel = if (person.isPet) "This pet?" else "This face?",
                            bboxLeft = displayed.match.bboxLeft,
                            bboxTop = displayed.match.bboxTop,
                            bboxRight = displayed.match.bboxRight,
                            bboxBottom = displayed.match.bboxBottom,
                            cropPath = displayed.match.cropPath,
                            isPet = person.isPet,
                            isUnmeteredWifi = isUnmeteredWifi,
                            accentColor = Color(0xFF3B8BFF),
                            onOpenZoom = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                showZoomInspector = true
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(280.dp)
                        )
                    }

                    is PersonReviewItem.Uncertain -> {
                        ReviewPhotoFacePreviewBox(
                            item = displayed.match.item,
                            targetFaceId = displayed.match.faceId,
                            targetLabel = "Tagged as $displayName",
                            bboxLeft = displayed.match.bboxLeft,
                            bboxTop = displayed.match.bboxTop,
                            bboxRight = displayed.match.bboxRight,
                            bboxBottom = displayed.match.bboxBottom,
                            cropPath = displayed.match.cropPath,
                            isPet = person.isPet,
                            isUnmeteredWifi = isUnmeteredWifi,
                            accentColor = Color(0xFF3B8BFF),
                            onOpenZoom = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                showZoomInspector = true
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(280.dp)
                        )
                    }
                }
            }

            val helperText = when (active) {
                is PersonReviewItem.Merge -> "Tap either circle to inspect full photos. Combining merges all photos into one group."
                is PersonReviewItem.Possible -> "Tap the photo to zoom in on the highlighted ${if (person.isPet) "pet" else "face"}. Confirming teaches AI new looks; rejecting repels look-alikes."
                is PersonReviewItem.Uncertain -> "Tap the photo to zoom in. Keeping locks this photo in $displayName; choosing Not ${if (person.isPet) "this pet" else displayName} lets you move it or keep it separate."
            }
            Text(
                text = helperText,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                textAlign = TextAlign.Center
            )

            val negativeLabel = when (active) {
                is PersonReviewItem.Merge -> "Different"
                is PersonReviewItem.Possible -> if (person.isPet) "Not this pet" else "Not $displayName"
                is PersonReviewItem.Uncertain -> if (person.isPet) "Not this pet" else "Not $displayName"
            }
            val positiveLabel = when (active) {
                is PersonReviewItem.Merge -> "Yes, combine"
                is PersonReviewItem.Possible -> "Yes, it's $displayName"
                is PersonReviewItem.Uncertain -> "Keep"
            }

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
                        .oneUiClickable(pressedScale = 0.95f) {
                            when (active) {
                                is PersonReviewItem.Merge -> guardTap { onDismissMerge(active.suggestion) }
                                is PersonReviewItem.Possible -> guardTap { onRejectPossible(active.match) }
                                is PersonReviewItem.Uncertain -> {
                                    if (activeShownAtMs <= 0L || android.os.SystemClock.uptimeMillis() - activeShownAtMs >= REVIEW_CARD_TAP_GUARD_MS) {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        showNotThisChooser = true
                                    }
                                }
                            }
                        }
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = if (active is PersonReviewItem.Uncertain) Icons.Rounded.PersonRemove else Icons.Rounded.Close,
                            contentDescription = null,
                            tint = if (active is PersonReviewItem.Uncertain) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface,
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
                        .oneUiClickable(pressedScale = 0.95f) {
                            guardTap {
                                when (active) {
                                    is PersonReviewItem.Merge -> onAcceptMerge(active.suggestion)
                                    is PersonReviewItem.Possible -> onConfirmPossible(active.match)
                                    is PersonReviewItem.Uncertain -> onKeepUncertain(active.match)
                                }
                            }
                        }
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

    if (showNotThisChooser && active is PersonReviewItem.Uncertain) {
        val chooserCandidates = remember(rankedReassignTargets, sameKindOtherPersons, person.entityKind) {
            if (rankedReassignTargets.isNotEmpty()) {
                rankedReassignTargets
            } else {
                sameKindOtherPersons
                    .sortedByDescending { it.entityKind == person.entityKind }
                    .map { ReassignCandidateUi(it, 0f, 0, isLikelyMatch = false, alreadyInPhoto = false) }
            }
        }
        ReviewWrongPersonChooserDialog(
            ownerPerson = person,
            faceCropPath = active.match.cropPath,
            candidates = chooserCandidates,
            onSelectExisting = { targetId ->
                showNotThisChooser = false
                guardTap { onReassignUncertain(active.match, targetId, "") }
            },
            onKeepSeparate = {
                showNotThisChooser = false
                guardTap { onReassignUncertain(active.match, null, "") }
            },
            onDiscardDetection = {
                showNotThisChooser = false
                guardTap { onRemoveUncertain(active.match) }
            },
            onDismiss = { showNotThisChooser = false }
        )
    }

    if (showZoomInspector && active !is PersonReviewItem.Merge) {
        when (active) {
            is PersonReviewItem.Possible -> {
                val matchPct = ((active.match.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
                ReviewFaceZoomInspectorDialog(
                    item = active.match.item,
                    targetFaceId = active.match.faceId,
                    title = "Is this $displayName?",
                    subtitle = buildString {
                        append("$matchPct% match")
                        active.match.item.fullDateLabel.takeIf { it.isNotBlank() }?.let { append(" · $it") }
                    },
                    targetLabel = if (person.isPet) "This pet?" else "This face?",
                    bboxLeft = active.match.bboxLeft,
                    bboxTop = active.match.bboxTop,
                    bboxRight = active.match.bboxRight,
                    bboxBottom = active.match.bboxBottom,
                    cropPath = active.match.cropPath,
                    isPet = person.isPet,
                    isUnmeteredWifi = isUnmeteredWifi,
                    accentColor = Color(0xFF3B8BFF),
                    negativeLabel = if (person.isPet) "Not this pet" else "Not $displayName",
                    positiveLabel = "Yes",
                    onNegative = {
                        showZoomInspector = false
                        guardTap { onRejectPossible(active.match) }
                    },
                    onPositive = {
                        showZoomInspector = false
                        guardTap { onConfirmPossible(active.match) }
                    },
                    onDismiss = { showZoomInspector = false }
                )
            }

            is PersonReviewItem.Uncertain -> {
                val matchPct = ((active.match.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
                ReviewFaceZoomInspectorDialog(
                    item = active.match.item,
                    targetFaceId = active.match.faceId,
                    title = "Still $displayName?",
                    subtitle = buildString {
                        append("$matchPct% confidence")
                        active.match.item.fullDateLabel.takeIf { it.isNotBlank() }?.let { append(" · $it") }
                    },
                    targetLabel = "Tagged as $displayName",
                    bboxLeft = active.match.bboxLeft,
                    bboxTop = active.match.bboxTop,
                    bboxRight = active.match.bboxRight,
                    bboxBottom = active.match.bboxBottom,
                    cropPath = active.match.cropPath,
                    isPet = person.isPet,
                    isUnmeteredWifi = isUnmeteredWifi,
                    accentColor = Color(0xFF3B8BFF),
                    negativeLabel = if (person.isPet) "Not this pet" else "Not $displayName",
                    positiveLabel = "Keep",
                    onNegative = {
                        showZoomInspector = false
                        showNotThisChooser = true
                    },
                    onPositive = {
                        showZoomInspector = false
                        guardTap { onKeepUncertain(active.match) }
                    },
                    onDismiss = { showZoomInspector = false }
                )
            }

            is PersonReviewItem.Merge -> Unit
        }
    }
}

/**
 * Clean modal chooser opened when the user taps "Not this pet" / "Not <Name>" on an uncertain
 * review card: lets them pick an existing pet/person from the AI-ranked list, keep it separate in
 * its own 1-photo group so future scans match & remember it, or discard a true false detection.
 */
@Composable
internal fun ReviewWrongPersonChooserDialog(
    ownerPerson: PersonSummary,
    faceCropPath: String?,
    candidates: List<ReassignCandidateUi>,
    onSelectExisting: (targetPersonId: String) -> Unit,
    onKeepSeparate: () -> Unit,
    onDiscardDetection: () -> Unit,
    onDismiss: () -> Unit
) {
    val isPet = ownerPerson.isPet
    val petNoun = when (ownerPerson.entityKind) {
        PersonClusterEntity.KIND_PET_CAT -> "cat"
        PersonClusterEntity.KIND_PET_DOG -> "dog"
        PersonClusterEntity.KIND_PET_BIRD -> "bird"
        else -> "pet"
    }
    val ownerName = ownerPerson.displayTitle
    var searchQuery by remember { mutableStateOf("") }
    val filtered = remember(candidates, searchQuery) {
        val q = searchQuery.trim()
        if (q.isEmpty()) candidates
        else candidates.filter { it.person.displayTitle.contains(q, ignoreCase = true) }
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            shape = RoundedCornerShape(28.dp),
            color = MaterialTheme.colorScheme.surfaceContainerHigh,
            tonalElevation = 6.dp,
            border = BorderStroke(0.8.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f)),
            modifier = Modifier
                .padding(horizontal = 18.dp, vertical = 24.dp)
                .fillMaxWidth()
                .widthIn(max = 420.dp)
                .heightIn(max = 580.dp)
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 18.dp, vertical = 16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    PersonAvatar(
                        cropPath = faceCropPath ?: ownerPerson.coverCropPath,
                        contentDescription = null,
                        size = 44.dp,
                        isPet = isPet,
                        borderColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.55f)
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = if (isPet) "Is it another $petNoun?" else "Is it someone else?",
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = "Move out of $ownerName or keep separate for future scans",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    IconButton(
                        onClick = onDismiss,
                        modifier = Modifier.size(32.dp)
                    ) {
                        Icon(Icons.Rounded.Close, contentDescription = "Close", modifier = Modifier.size(20.dp))
                    }
                }

                if (candidates.size > 6) {
                    OutlinedTextField(
                        value = searchQuery,
                        onValueChange = { searchQuery = it },
                        singleLine = true,
                        placeholder = { Text(if (isPet) "Search pets…" else "Search people…") },
                        leadingIcon = {
                            Icon(Icons.Rounded.Search, contentDescription = null, modifier = Modifier.size(18.dp))
                        },
                        shape = RoundedCornerShape(16.dp),
                        modifier = Modifier.fillMaxWidth()
                    )
                }

                if (filtered.isNotEmpty()) {
                    LazyColumn(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f, fill = false)
                            .heightIn(max = 260.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        lazyRowItems(
                            items = filtered,
                            key = { "choose_${it.person.personId}" }
                        ) { cand ->
                            Surface(
                                shape = RoundedCornerShape(16.dp),
                                color = if (cand.isLikelyMatch) {
                                    MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.35f)
                                } else {
                                    MaterialTheme.colorScheme.surfaceContainer
                                },
                                border = BorderStroke(
                                    width = if (cand.isLikelyMatch) 1.dp else 0.6.dp,
                                    color = if (cand.isLikelyMatch) {
                                        MaterialTheme.colorScheme.primary.copy(alpha = 0.45f)
                                    } else {
                                        MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.25f)
                                    }
                                ),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(16.dp))
                                    .clickable { onSelectExisting(cand.person.personId) }
                            ) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 12.dp, vertical = 9.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                                ) {
                                    PersonAvatar(
                                        cropPath = cand.person.coverCropPath,
                                        contentDescription = cand.person.displayTitle,
                                        size = 40.dp,
                                        isPet = cand.person.isPet,
                                        borderColor = if (cand.isLikelyMatch) MaterialTheme.colorScheme.primary else null
                                    )
                                    Column(modifier = Modifier.weight(1f)) {
                                        Text(
                                            text = cand.person.displayTitle,
                                            style = MaterialTheme.typography.bodyMedium.copy(
                                                fontWeight = if (cand.isLikelyMatch) FontWeight.SemiBold else FontWeight.Medium
                                            ),
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                        Text(
                                            text = if (cand.alreadyInPhoto) {
                                                "${cand.person.photoCount} photos · already in photo"
                                            } else {
                                                "${cand.person.photoCount} photos"
                                            },
                                            style = MaterialTheme.typography.labelSmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                    if (cand.isLikelyMatch && cand.similarityPercent >= 25) {
                                        Surface(
                                            shape = RoundedCornerShape(50),
                                            color = MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)
                                        ) {
                                            Text(
                                                text = "${cand.similarityPercent}%",
                                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                                color = MaterialTheme.colorScheme.primary,
                                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                                            )
                                        }
                                    } else {
                                        Icon(
                                            imageVector = Icons.Rounded.ChevronRight,
                                            contentDescription = null,
                                            tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.7f),
                                            modifier = Modifier.size(18.dp)
                                        )
                                    }
                                }
                            }
                        }
                    }
                } else if (searchQuery.isNotBlank()) {
                    Text(
                        text = if (isPet) "No matching pets found" else "No matching people found",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        textAlign = TextAlign.Center,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 8.dp)
                    )
                }

                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.35f))

                // Prominent "Neither — keep separate" option: puts in a single group & remembers for future scans
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.65f),
                    border = BorderStroke(0.9.dp, MaterialTheme.colorScheme.secondary.copy(alpha = 0.38f)),
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(18.dp))
                        .clickable(onClick = onKeepSeparate)
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 14.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(40.dp)
                                .clip(CircleShape)
                                .background(MaterialTheme.colorScheme.secondary.copy(alpha = 0.18f)),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = if (isPet) Icons.Rounded.Pets else Icons.Rounded.PersonAdd,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.secondary,
                                modifier = Modifier.size(20.dp)
                            )
                        }
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = "Neither — keep separate",
                                style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.onSecondaryContainer
                            )
                            Text(
                                text = "Starts a single group & remembers it for future scans",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSecondaryContainer.copy(alpha = 0.8f)
                            )
                        }
                    }
                }

                // Subtle escape hatch for genuine false detections (posters, toys, shadows)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .clickable(onClick = onDiscardDetection)
                        .padding(vertical = 6.dp, horizontal = 8.dp),
                    horizontalArrangement = Arrangement.Center,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        imageVector = Icons.Rounded.DeleteOutline,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.error.copy(alpha = 0.85f),
                        modifier = Modifier.size(16.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = if (isPet) "Not a $petNoun — remove detection" else "Not a face — remove detection",
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Medium),
                        color = MaterialTheme.colorScheme.error.copy(alpha = 0.9f)
                    )
                }
            }
        }
    }
}

@Composable
private fun PossibleMatchesBannerCard(
    personName: String,
    isPet: Boolean,
    matches: List<PossibleFaceMatchUi>,
    onReview: () -> Unit,
    onDismiss: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.42f),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.24f)),
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 4.dp)
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onReview)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 12.dp, end = 6.dp, top = 10.dp, bottom = 10.dp)
        ) {
            val preview = matches.take(3)
            Box(modifier = Modifier.width((34 + (preview.size - 1).coerceAtLeast(0) * 18).dp)) {
                preview.forEachIndexed { idx, m ->
                    Box(modifier = Modifier.offset(x = (idx * 18).dp)) {
                        PersonAvatar(
                            cropPath = m.cropPath,
                            contentDescription = null,
                            size = 34.dp,
                            isPet = isPet,
                            borderColor = MaterialTheme.colorScheme.background
                        )
                    }
                }
            }
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = if (matches.size == 1) {
                        "1 possible match for $personName"
                    } else {
                        "${matches.size} possible matches for $personName"
                    },
                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = "Confirm or reject to make AI smarter",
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
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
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
private fun PossibleMatchesReviewSheet(
    person: PersonSummary,
    matches: List<PossibleFaceMatchUi>,
    isUnmeteredWifi: Boolean,
    onConfirm: (PossibleFaceMatchUi) -> Unit,
    onReject: (PossibleFaceMatchUi) -> Unit,
    onDismiss: () -> Unit
) {
    val active = matches.firstOrNull()
    if (active == null) {
        LaunchedEffect(Unit) { onDismiss() }
        return
    }
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val haptic = LocalHapticFeedback.current
    val displayName = person.displayTitle
    var showZoomInspector by remember(active.faceId) { mutableStateOf(false) }
    val firstFaceIdHolder = remember { arrayOfNulls<String>(1) }
    val isInitialFace = remember(active.faceId) {
        if (firstFaceIdHolder[0] == null) {
            firstFaceIdHolder[0] = active.faceId
            true
        } else {
            firstFaceIdHolder[0] == active.faceId
        }
    }
    val activeShownAtMs = remember(active.faceId) {
        if (isInitialFace) 0L else android.os.SystemClock.uptimeMillis()
    }
    var isTapReady by remember(active.faceId) { mutableStateOf(isInitialFace) }
    LaunchedEffect(active.faceId) {
        if (!isInitialFace) {
            kotlinx.coroutines.delay(REVIEW_CARD_TAP_GUARD_MS)
            isTapReady = true
        }
    }
    val actionRowAlpha by animateFloatAsState(
        targetValue = if (isTapReady) 1f else 0.58f,
        animationSpec = tween(durationMillis = 160),
        label = "SheetMatchActionSettleAlpha"
    )
    var tappedFaceId by remember(active.faceId) { mutableStateOf<String?>(null) }
    LaunchedEffect(tappedFaceId) {
        if (tappedFaceId != null) {
            kotlinx.coroutines.delay(900L)
            tappedFaceId = null
        }
    }
    fun guardMatchTap(action: () -> Unit) {
        if (tappedFaceId == active.faceId) return
        if (activeShownAtMs > 0L && android.os.SystemClock.uptimeMillis() - activeShownAtMs < REVIEW_CARD_TAP_GUARD_MS) return
        tappedFaceId = active.faceId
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
                        cropPath = person.coverCropPath,
                        contentDescription = displayName,
                        size = 40.dp,
                        isPet = person.isPet
                    )
                    Column {
                        Text(
                            text = "Is this $displayName?",
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        val matchPct = ((active.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
                        val datePart = active.item.fullDateLabel.takeIf { it.isNotBlank() }
                        Text(
                            text = buildString {
                                append("${matches.size} left · $matchPct% match")
                                if (datePart != null) append(" · $datePart")
                            },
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
                contentKey = { it.faceId },
                transitionSpec = {
                    (fadeIn(tween(200, easing = FastOutSlowInEasing)) +
                        slideInHorizontally(tween(220, easing = FastOutSlowInEasing)) { (it * 0.12f).toInt() }) togetherWith
                        (fadeOut(tween(150)) + slideOutHorizontally(tween(170)) { -(it * 0.12f).toInt() })
                },
                label = "PossibleMatchCard"
            ) { displayed ->
                ReviewPhotoFacePreviewBox(
                    item = displayed.item,
                    targetFaceId = displayed.faceId,
                    targetLabel = if (person.isPet) "This pet?" else "This face?",
                    bboxLeft = displayed.bboxLeft,
                    bboxTop = displayed.bboxTop,
                    bboxRight = displayed.bboxRight,
                    bboxBottom = displayed.bboxBottom,
                    cropPath = displayed.cropPath,
                    isPet = person.isPet,
                    isUnmeteredWifi = isUnmeteredWifi,
                    accentColor = Color(0xFF3B8BFF),
                    onOpenZoom = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        showZoomInspector = true
                    },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(280.dp)
                )
            }

            Text(
                text = "Tap the photo to zoom in on the highlighted ${if (person.isPet) "pet" else "face"}. Confirming teaches AI new looks; rejecting repels look-alikes.",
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
                        .oneUiClickable(pressedScale = 0.95f) { guardMatchTap { onReject(active) } }
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Close,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onSurface,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(Modifier.width(6.dp))
                        Text(
                            text = if (person.isPet) "Not this pet" else "Not $displayName",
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
                        .oneUiClickable(pressedScale = 0.95f) { guardMatchTap { onConfirm(active) } }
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
                            text = "Yes, it's $displayName",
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

    if (showZoomInspector) {
        val matchPct = ((active.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
        ReviewFaceZoomInspectorDialog(
            item = active.item,
            targetFaceId = active.faceId,
            title = "Is this $displayName?",
            subtitle = buildString {
                append("$matchPct% match")
                active.item.fullDateLabel.takeIf { it.isNotBlank() }?.let { append(" · $it") }
            },
            targetLabel = if (person.isPet) "This pet?" else "This face?",
            bboxLeft = active.bboxLeft,
            bboxTop = active.bboxTop,
            bboxRight = active.bboxRight,
            bboxBottom = active.bboxBottom,
            cropPath = active.cropPath,
            isPet = person.isPet,
            isUnmeteredWifi = isUnmeteredWifi,
            accentColor = Color(0xFF3B8BFF),
            negativeLabel = if (person.isPet) "Not this pet" else "Not $displayName",
            positiveLabel = "Yes",
            onNegative = {
                showZoomInspector = false
                guardMatchTap { onReject(active) }
            },
            onPositive = {
                showZoomInspector = false
                guardMatchTap { onConfirm(active) }
            },
            onDismiss = { showZoomInspector = false }
        )
    }
}

private sealed interface PersonGridEntry {
    val key: String
    data class MonthHeader(val label: String, val count: Int, override val key: String) : PersonGridEntry
    data class Photo(val item: MediaItem, override val key: String = item.id) : PersonGridEntry
}

private fun buildPersonGridEntries(
    photos: List<MediaItem>,
    includeMonthHeaders: Boolean
): List<PersonGridEntry> {
    if (photos.isEmpty()) return emptyList()
    if (!includeMonthHeaders) return photos.map { PersonGridEntry.Photo(it) }
    val out = ArrayList<PersonGridEntry>(photos.size + 12)
    var i = 0
    while (i < photos.size) {
        val label = photos[i].monthYearLabel.ifBlank { "Photos" }
        var end = i + 1
        while (end < photos.size && photos[end].monthYearLabel.ifBlank { "Photos" } == label) {
            end++
        }
        val groupCount = end - i
        out.add(PersonGridEntry.MonthHeader(label = label, count = groupCount, key = "month_hdr_${i}_$label"))
        for (j in i until end) {
            out.add(PersonGridEntry.Photo(photos[j]))
        }
        i = end
    }
    return out
}

@Composable
private fun FacePortraitGridTile(
    cropPath: String,
    isVideo: Boolean,
    isFavorite: Boolean,
    isSelectionMode: Boolean,
    isSelected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val imageLoader = LocalGalleryImageLoader.current
    val request = remember(cropPath) {
        ImageRequest.Builder(context)
            .data(File(cropPath))
            .size(256)
            .crossfade(true)
            .build()
    }
    Box(
        modifier = modifier
            .fillMaxWidth()
            .aspectRatio(1f)
            .clip(RoundedCornerShape(8.dp))
            .background(MaterialTheme.colorScheme.surfaceContainerHigh)
            .clickable(onClick = onClick)
    ) {
        AsyncImage(
            model = request,
            imageLoader = imageLoader,
            contentDescription = null,
            contentScale = ContentScale.Crop,
            modifier = Modifier
                .fillMaxSize()
                .then(
                    if (isSelected) {
                        Modifier
                            .padding(5.dp)
                            .clip(RoundedCornerShape(6.dp))
                    } else Modifier
                )
        )
        if (isVideo) {
            Box(
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .padding(5.dp)
                    .clip(CircleShape)
                    .background(Color.Black.copy(alpha = 0.58f))
                    .padding(3.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Videocam,
                    contentDescription = "Video",
                    tint = Color.White,
                    modifier = Modifier.size(12.dp)
                )
            }
        }
        if (isFavorite) {
            Icon(
                imageVector = Icons.Rounded.Favorite,
                contentDescription = "Favorite",
                tint = Color(0xFFFF5E7E),
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .padding(5.dp)
                    .size(14.dp)
            )
        }
        if (isSelectionMode) {
            Icon(
                imageVector = if (isSelected) Icons.Rounded.CheckCircle else Icons.Rounded.RadioButtonUnchecked,
                contentDescription = null,
                tint = if (isSelected) MaterialTheme.colorScheme.primary else Color.White.copy(alpha = 0.85f),
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(5.dp)
                    .size(20.dp)
            )
        }
    }
}

@Composable
private fun UncertainFacesBannerCard(
    personName: String,
    isPet: Boolean,
    matches: List<UncertainFaceMatchUi>,
    onReview: () -> Unit,
    onDismiss: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.42f),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.secondary.copy(alpha = 0.25f)),
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 2.dp)
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onReview)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 12.dp, end = 6.dp, top = 10.dp, bottom = 10.dp)
        ) {
            val preview = matches.take(3)
            Box(modifier = Modifier.width((34 + (preview.size - 1).coerceAtLeast(0) * 18).dp)) {
                preview.forEachIndexed { idx, m ->
                    Box(modifier = Modifier.offset(x = (idx * 18).dp)) {
                        PersonAvatar(
                            cropPath = m.cropPath,
                            contentDescription = null,
                            size = 34.dp,
                            isPet = isPet,
                            borderColor = MaterialTheme.colorScheme.background
                        )
                    }
                }
            }
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = if (matches.size == 1) {
                        "Check 1 auto-grouped photo"
                    } else {
                        "Check ${matches.size} auto-grouped photos"
                    },
                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = "Verify uncertain auto-matches in $personName",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Surface(
                shape = RoundedCornerShape(999.dp),
                color = MaterialTheme.colorScheme.secondary
            ) {
                Text(
                    text = "Audit",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSecondary,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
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
private fun UncertainFacesReviewSheet(
    person: PersonSummary,
    matches: List<UncertainFaceMatchUi>,
    sameKindOtherPersons: List<PersonSummary>,
    isUnmeteredWifi: Boolean,
    loadRankedReassignTargets: suspend (faceId: String, itemId: String) -> List<ReassignCandidateUi>,
    onKeep: (UncertainFaceMatchUi) -> Unit,
    onRemove: (UncertainFaceMatchUi) -> Unit,
    onReassign: (UncertainFaceMatchUi, targetPersonId: String?, newPersonName: String) -> Unit,
    onDismiss: () -> Unit
) {
    val active = matches.firstOrNull()
    if (active == null) {
        LaunchedEffect(Unit) { onDismiss() }
        return
    }
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val haptic = LocalHapticFeedback.current
    val displayName = person.displayTitle
    var showZoomInspector by remember(active.faceId) { mutableStateOf(false) }
    var showMovePicker by remember(active.faceId) { mutableStateOf(false) }
    var rankedReassignTargets by remember(active.faceId) { mutableStateOf<List<ReassignCandidateUi>>(emptyList()) }
    val firstFaceIdHolder = remember { arrayOfNulls<String>(1) }
    val isInitialFace = remember(active.faceId) {
        if (firstFaceIdHolder[0] == null) {
            firstFaceIdHolder[0] = active.faceId
            true
        } else {
            firstFaceIdHolder[0] == active.faceId
        }
    }
    val activeShownAtMs = remember(active.faceId) {
        if (isInitialFace) 0L else android.os.SystemClock.uptimeMillis()
    }
    var isTapReady by remember(active.faceId) { mutableStateOf(isInitialFace) }
    LaunchedEffect(active.faceId) {
        if (!isInitialFace) {
            kotlinx.coroutines.delay(REVIEW_CARD_TAP_GUARD_MS)
            isTapReady = true
        }
    }
    val actionRowAlpha by animateFloatAsState(
        targetValue = if (isTapReady) 1f else 0.58f,
        animationSpec = tween(durationMillis = 160),
        label = "UncertainActionSettleAlpha"
    )
    var tappedFaceId by remember(active.faceId) { mutableStateOf<String?>(null) }
    LaunchedEffect(tappedFaceId) {
        if (tappedFaceId != null) {
            kotlinx.coroutines.delay(900L)
            tappedFaceId = null
        }
    }
    fun guardMatchTap(action: () -> Unit) {
        if (tappedFaceId == active.faceId) return
        if (activeShownAtMs > 0L && android.os.SystemClock.uptimeMillis() - activeShownAtMs < REVIEW_CARD_TAP_GUARD_MS) return
        tappedFaceId = active.faceId
        action()
    }

    LaunchedEffect(active.faceId, showMovePicker) {
        if (showMovePicker && rankedReassignTargets.isEmpty() && sameKindOtherPersons.isNotEmpty()) {
            rankedReassignTargets = loadRankedReassignTargets(active.faceId, active.item.id)
        }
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
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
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
                        cropPath = person.coverCropPath,
                        contentDescription = displayName,
                        size = 40.dp,
                        isPet = person.isPet
                    )
                    Column {
                        Text(
                            text = "Still $displayName?",
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        val matchPct = ((active.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
                        val datePart = active.item.fullDateLabel.takeIf { it.isNotBlank() }
                        Text(
                            text = buildString {
                                append("${matches.size} to check · $matchPct% confidence")
                                if (datePart != null) append(" · $datePart")
                            },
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
                contentKey = { it.faceId },
                transitionSpec = {
                    (fadeIn(tween(200, easing = FastOutSlowInEasing)) +
                        slideInHorizontally(tween(220, easing = FastOutSlowInEasing)) { (it * 0.12f).toInt() }) togetherWith
                        (fadeOut(tween(150)) + slideOutHorizontally(tween(170)) { -(it * 0.12f).toInt() })
                },
                label = "UncertainFaceCard"
            ) { displayed ->
                ReviewPhotoFacePreviewBox(
                    item = displayed.item,
                    targetFaceId = displayed.faceId,
                    targetLabel = if (person.isPet) "Tagged as $displayName" else "Tagged as $displayName",
                    bboxLeft = displayed.bboxLeft,
                    bboxTop = displayed.bboxTop,
                    bboxRight = displayed.bboxRight,
                    bboxBottom = displayed.bboxBottom,
                    cropPath = displayed.cropPath,
                    isPet = person.isPet,
                    isUnmeteredWifi = isUnmeteredWifi,
                    accentColor = Color(0xFF3B8BFF),
                    onOpenZoom = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        showZoomInspector = true
                    },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(280.dp)
                )
            }

            // Quick "Move to someone else…" strip so misattributed faces can be reassigned in 1 tap!
            if (sameKindOtherPersons.isNotEmpty()) {
                val moveCandidates = remember(rankedReassignTargets, sameKindOtherPersons) {
                    if (rankedReassignTargets.isNotEmpty()) {
                        rankedReassignTargets
                    } else {
                        sameKindOtherPersons.map {
                            ReassignCandidateUi(it, 0f, 0, isLikelyMatch = false, alreadyInPhoto = false)
                        }
                    }
                }
                Surface(
                    shape = RoundedCornerShape(16.dp),
                    color = MaterialTheme.colorScheme.surfaceContainer,
                    border = BorderStroke(
                        width = if (showMovePicker) 1.dp else 0.7.dp,
                        color = if (showMovePicker) MaterialTheme.colorScheme.primary.copy(alpha = 0.45f)
                        else MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.35f)
                    ),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(10.dp))
                                .clickable {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    showMovePicker = !showMovePicker
                                }
                                .padding(vertical = 2.dp)
                        ) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.SwapHoriz,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(18.dp)
                                )
                                Text(
                                    text = if (person.isPet) "Actually another pet? Move to…" else "Actually someone else? Move to…",
                                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Medium),
                                    color = MaterialTheme.colorScheme.onSurface
                                )
                            }
                            Text(
                                text = if (showMovePicker) "Hide" else "Pick",
                                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.primary
                            )
                        }
                        AnimatedVisibility(
                            visible = showMovePicker,
                            enter = expandVertically(OneUiMotion.fluidSpring()) + fadeIn(tween(200, easing = OneUiMotion.FluidEasing)),
                            exit = shrinkVertically(OneUiMotion.fluidSpring()) + fadeOut(tween(150))
                        ) {
                            LazyRow(
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                contentPadding = PaddingValues(vertical = 4.dp)
                            ) {
                                lazyRowItems(
                                    items = moveCandidates.take(18),
                                    key = { "mv_unc_${it.person.personId}" }
                                ) { cand ->
                                    Column(
                                        horizontalAlignment = Alignment.CenterHorizontally,
                                        modifier = Modifier
                                            .width(62.dp)
                                            .clip(RoundedCornerShape(12.dp))
                                            .clickable {
                                                showMovePicker = false
                                                guardMatchTap {
                                                    onReassign(active, cand.person.personId, "")
                                                }
                                            }
                                            .padding(vertical = 3.dp, horizontal = 2.dp)
                                    ) {
                                        PersonAvatar(
                                            cropPath = cand.person.coverCropPath,
                                            contentDescription = cand.person.displayTitle,
                                            size = 46.dp,
                                            isPet = cand.person.isPet,
                                            borderColor = if (cand.isLikelyMatch) MaterialTheme.colorScheme.primary else null
                                        )
                                        Spacer(Modifier.height(3.dp))
                                        Text(
                                            text = cand.person.displayTitle,
                                            fontSize = 10.5.sp,
                                            fontWeight = if (cand.isLikelyMatch) FontWeight.SemiBold else FontWeight.Normal,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                            textAlign = TextAlign.Center
                                        )
                                        if (cand.isLikelyMatch && cand.similarityPercent >= 25) {
                                            Text(
                                                text = "${cand.similarityPercent}%",
                                                fontSize = 9.5.sp,
                                                fontWeight = FontWeight.SemiBold,
                                                color = MaterialTheme.colorScheme.primary
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            Text(
                text = "Tap the photo to zoom into the highlighted ${if (person.isPet) "pet" else "face"}. Removing repels look-alikes; keeping locks this photo in $displayName.",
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
                        .oneUiClickable(pressedScale = 0.95f) { guardMatchTap { onRemove(active) } }
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.PersonRemove,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.error,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(Modifier.width(6.dp))
                        Text(
                            text = if (person.isPet) "Not this pet" else "Not $displayName",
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
                        .oneUiClickable(pressedScale = 0.95f) { guardMatchTap { onKeep(active) } }
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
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
                            text = "Keep",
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

    if (showZoomInspector) {
        val matchPct = ((active.similarity.takeIf { it.isFinite() } ?: 0f) * 100f).roundToInt().coerceIn(1, 99)
        ReviewFaceZoomInspectorDialog(
            item = active.item,
            targetFaceId = active.faceId,
            title = "Still $displayName?",
            subtitle = buildString {
                append("$matchPct% confidence")
                active.item.fullDateLabel.takeIf { it.isNotBlank() }?.let { append(" · $it") }
            },
            targetLabel = "Tagged as $displayName",
            bboxLeft = active.bboxLeft,
            bboxTop = active.bboxTop,
            bboxRight = active.bboxRight,
            bboxBottom = active.bboxBottom,
            cropPath = active.cropPath,
            isPet = person.isPet,
            isUnmeteredWifi = isUnmeteredWifi,
            accentColor = Color(0xFF3B8BFF),
            negativeLabel = if (person.isPet) "Not this pet" else "Not $displayName",
            positiveLabel = "Keep",
            onNegative = {
                showZoomInspector = false
                guardMatchTap { onRemove(active) }
            },
            onPositive = {
                showZoomInspector = false
                guardMatchTap { onKeep(active) }
            },
            onDismiss = { showZoomInspector = false }
        )
    }
}

/**
 * Shared interactive photo preview box for all People & Pets review/audit sheets:
 *  - Highlights the exact audited face/pet with crisp Option A camera focus brackets (and subtle
 *    muted brackets on other faces in group photos so you instantly see WHICH face AI means!).
 *  - Shows the circular face crop badge + `"Tap to zoom"` indicator.
 *  - Tapping anywhere opens [ReviewFaceZoomInspectorDialog] for full-screen pinch & focus zoom.
 */
@Composable
internal fun ReviewPhotoFacePreviewBox(
    item: MediaItem,
    targetFaceId: String,
    targetLabel: String,
    bboxLeft: Float,
    bboxTop: Float,
    bboxRight: Float,
    bboxBottom: Float,
    cropPath: String?,
    isPet: Boolean,
    isUnmeteredWifi: Boolean,
    accentColor: Color,
    onOpenZoom: () -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val container = LocalAppContainer.current
    val imageLoader = LocalGalleryImageLoader.current
    val density = LocalDensity.current

    val photoFaces by remember(item.id) {
        container.smartRecognitionManager.observeFaceBoxesForPhoto(item.id)
    }.collectAsStateWithLifecycle(initialValue = emptyList())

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
            .size(1080)
            .crossfade(true)
            .build()
    }

    var intrinsicSize by remember(item.id) {
        val fw = (item.effectiveWidth ?: 0).toFloat()
        val fh = (item.effectiveHeight ?: 0).toFloat()
        mutableStateOf(if (fw > 0f && fh > 0f) Size(fw, fh) else Size.Unspecified)
    }

    val resolvedTargetBox = remember(targetFaceId, bboxLeft, bboxTop, bboxRight, bboxBottom, photoFaces) {
        val explicit = PersonMemoryEngine.FaceBox(bboxLeft, bboxTop, bboxRight, bboxBottom)
        if (explicit.isValidBox && !explicit.isLegacyWholePhotoPlaceholder) {
            explicit
        } else {
            photoFaces.firstOrNull { it.faceId == targetFaceId }?.let { f ->
                PersonMemoryEngine.FaceBox(f.bboxLeft, f.bboxTop, f.bboxRight, f.bboxBottom)
                    .takeIf { it.isValidBox && !it.isLegacyWholePhotoPlaceholder }
            }
        }
    }

    BoxWithConstraints(
        modifier = modifier
            .clip(RoundedCornerShape(20.dp))
            .background(Color.Black)
            .clickable(onClick = onOpenZoom),
        contentAlignment = Alignment.Center
    ) {
        val containerW = constraints.maxWidth.toFloat()
        val containerH = constraints.maxHeight.toFloat()

        AsyncImage(
            model = imageModel,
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

        if (intrinsicSize != Size.Unspecified && intrinsicSize.width > 0f && intrinsicSize.height > 0f) {
            val fittedImageRect = remember(containerW, containerH, intrinsicSize) {
                val scale = min(containerW / intrinsicSize.width, containerH / intrinsicSize.height)
                val drawnW = intrinsicSize.width * scale
                val drawnH = intrinsicSize.height * scale
                val ox = (containerW - drawnW) * 0.5f
                val oy = (containerH - drawnH) * 0.5f
                androidx.compose.ui.geometry.Rect(ox, oy, ox + drawnW, oy + drawnH)
            }

            val otherFaceRects = remember(photoFaces, targetFaceId, containerW, containerH, intrinsicSize) {
                photoFaces
                    .filter { it.faceId != targetFaceId && !it.isExcludedByUser }
                    .mapNotNull { f ->
                        val b = PersonMemoryEngine.FaceBox(f.bboxLeft, f.bboxTop, f.bboxRight, f.bboxBottom)
                        if (!b.isValidBox || b.isLegacyWholePhotoPlaceholder) return@mapNotNull null
                        computeFittedFaceRect(
                            containerW, containerH, intrinsicSize.width, intrinsicSize.height,
                            b.left, b.top, b.right, b.bottom
                        )?.let { f to it }
                    }
            }

            val targetRect = remember(resolvedTargetBox, containerW, containerH, intrinsicSize) {
                resolvedTargetBox?.let { b ->
                    computeFittedFaceRect(
                        containerW, containerH, intrinsicSize.width, intrinsicSize.height,
                        b.left, b.top, b.right, b.bottom
                    )
                }
            }

            Canvas(modifier = Modifier.fillMaxSize()) {
                for ((f, r) in otherFaceRects) {
                    drawCameraFocusBrackets(
                        rect = androidx.compose.ui.geometry.Rect(r.left, r.top, r.left + r.width, r.top + r.height),
                        isAccent = false,
                        isPet = f.faceId.contains("_pet"),
                        bounds = fittedImageRect
                    )
                }
                if (targetRect != null) {
                    drawCameraFocusBrackets(
                        rect = androidx.compose.ui.geometry.Rect(
                            targetRect.left,
                            targetRect.top,
                            targetRect.left + targetRect.width,
                            targetRect.top + targetRect.height
                        ),
                        isAccent = true,
                        isPet = isPet,
                        bounds = fittedImageRect
                    )
                }
            }

            // Show floating pill directly next to the audited face whenever multiple faces exist in the frame
            if (targetRect != null && otherFaceRects.isNotEmpty()) {
                val pillMarginPx = with(density) { 5.dp.toPx() }
                val estW = with(density) { (targetLabel.length.coerceIn(6, 18) * 6.2f + 16f).dp.toPx() }
                val estH = with(density) { 21.dp.toPx() }
                val px = (targetRect.left + targetRect.width * 0.5f - estW * 0.5f)
                    .coerceIn(pillMarginPx, (containerW - estW - pillMarginPx).coerceAtLeast(pillMarginPx))
                val belowY = targetRect.top + targetRect.height + pillMarginPx
                val py = if (belowY + estH <= containerH - with(density) { 40.dp.toPx() }) {
                    belowY
                } else {
                    (targetRect.top - estH - pillMarginPx).coerceAtLeast(pillMarginPx)
                }
                Box(modifier = Modifier.fillMaxSize()) {
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = accentColor,
                        shadowElevation = 4.dp,
                        modifier = Modifier.offset { IntOffset(px.roundToInt(), py.roundToInt()) }
                    ) {
                        Text(
                            text = targetLabel,
                            color = Color.White,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp)
                        )
                    }
                }
            }
        }

        // Bottom-left "Tap to zoom" cue (plus group face count when 2+ faces exist)
        Surface(
            shape = RoundedCornerShape(999.dp),
            color = Color(0xB8000000),
            modifier = Modifier
                .align(Alignment.BottomStart)
                .padding(10.dp)
                .border(0.6.dp, Color.White.copy(alpha = 0.22f), RoundedCornerShape(999.dp))
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 9.dp, vertical = 5.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.ZoomIn,
                    contentDescription = null,
                    tint = Color.White,
                    modifier = Modifier.size(14.dp)
                )
                val totalFaces = photoFaces.count { !it.isExcludedByUser }
                Text(
                    text = if (totalFaces >= 2) "Tap to zoom · $totalFaces faces" else "Tap to zoom",
                    color = Color.White,
                    fontSize = 10.5.sp,
                    fontWeight = FontWeight.Medium
                )
            }
        }

        if (!cropPath.isNullOrBlank()) {
            Box(
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .padding(10.dp)
            ) {
                PersonAvatar(
                    cropPath = cropPath,
                    contentDescription = null,
                    size = 60.dp,
                    isPet = isPet,
                    borderColor = accentColor
                )
            }
        }
    }
}

/**
 * Full-screen pinch-zoomable & double-tap-focusable lightbox opened when tapping a photo inside
 * "Check uncertain photos", "Review possible matches", or "Teach AI".
 *  - Highlights the exact audited face/pet with Option A camera focus brackets + shows muted name
 *    pills on any other recognized people in the same group photo.
 *  - Offers a 1-tap **"Focus face" / "Fit photo"** pill in the top bar that smoothly springs the
 *    camera right onto the audited face at `1.85×..3.8×` magnification!
 *  - Includes direct bottom-bar decision buttons so you can decide right while zoomed in.
 */
@Composable
internal fun ReviewFaceZoomInspectorDialog(
    item: MediaItem,
    targetFaceId: String,
    title: String,
    subtitle: String,
    targetLabel: String,
    bboxLeft: Float,
    bboxTop: Float,
    bboxRight: Float,
    bboxBottom: Float,
    cropPath: String?,
    isPet: Boolean,
    isUnmeteredWifi: Boolean,
    accentColor: Color,
    negativeLabel: String,
    positiveLabel: String,
    onNegative: () -> Unit,
    onPositive: () -> Unit,
    onDismiss: () -> Unit
) {
    val context = LocalContext.current
    val container = LocalAppContainer.current
    val imageLoader = LocalGalleryImageLoader.current
    val density = LocalDensity.current
    val haptic = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()

    val dialogReveal = remember { Animatable(0f) }
    var isDismissing by remember { mutableStateOf(false) }
    val scaleAnim = remember(item.id, targetFaceId) { Animatable(1f) }
    val panXAnim = remember(item.id, targetFaceId) { Animatable(0f) }
    val panYAnim = remember(item.id, targetFaceId) { Animatable(0f) }
    var boxSize by remember { mutableStateOf(IntSize.Zero) }
    val zoomSpring = remember { spring<Float>(dampingRatio = 0.84f, stiffness = 440f) }

    val personNameMap by container.smartRecognitionManager.personNamesByIdFlow
        .collectAsStateWithLifecycle()
    val photoFaces by remember(item.id) {
        container.smartRecognitionManager.observeFaceBoxesForPhoto(item.id)
    }.collectAsStateWithLifecycle(initialValue = emptyList())

    val resolvedTargetBox = remember(targetFaceId, bboxLeft, bboxTop, bboxRight, bboxBottom, photoFaces) {
        val explicit = PersonMemoryEngine.FaceBox(bboxLeft, bboxTop, bboxRight, bboxBottom)
        if (explicit.isValidBox && !explicit.isLegacyWholePhotoPlaceholder) {
            explicit
        } else {
            photoFaces.firstOrNull { it.faceId == targetFaceId }?.let { f ->
                PersonMemoryEngine.FaceBox(f.bboxLeft, f.bboxTop, f.bboxRight, f.bboxBottom)
                    .takeIf { it.isValidBox && !it.isLegacyWholePhotoPlaceholder }
            }
        }
    }

    var intrinsicSize by remember(item.id) {
        val fw = (item.effectiveWidth ?: 0).toFloat()
        val fh = (item.effectiveHeight ?: 0).toFloat()
        mutableStateOf(if (fw > 0f && fh > 0f) Size(fw, fh) else Size.Unspecified)
    }

    val highResModel = remember(item.id, item.localContentUri, item.thumbnailLink, item.isVideo, isUnmeteredWifi) {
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

    LaunchedEffect(Unit) {
        dialogReveal.animateTo(1f, tween(210, easing = OneUiMotion.FluidEasing))
    }

    fun dismissSmooth() {
        if (isDismissing) return
        isDismissing = true
        scope.launch {
            dialogReveal.animateTo(0f, tween(160, easing = OneUiMotion.FluidEasing))
            onDismiss()
        }
    }

    fun focusTargetFaceOrReset() {
        if (scaleAnim.value > 1.08f) {
            scope.launch { scaleAnim.animateTo(1f, zoomSpring) }
            scope.launch { panXAnim.animateTo(0f, zoomSpring) }
            scope.launch { panYAnim.animateTo(0f, zoomSpring) }
        } else {
            val box = resolvedTargetBox
            val fitted = if (box != null && intrinsicSize != Size.Unspecified &&
                intrinsicSize.width > 0f && intrinsicSize.height > 0f &&
                boxSize.width > 0 && boxSize.height > 0
            ) {
                computeFittedFaceRect(
                    boxSize.width.toFloat(), boxSize.height.toFloat(),
                    intrinsicSize.width, intrinsicSize.height,
                    box.left, box.top, box.right, box.bottom
                )
            } else null
            val tf = if (fitted != null) {
                computeFocusFaceTransform(boxSize.width.toFloat(), boxSize.height.toFloat(), fitted)
            } else {
                FaceZoomTransform(2.6f, 0f, 0f)
            }
            scope.launch { scaleAnim.animateTo(tf.scale, zoomSpring) }
            scope.launch { panXAnim.animateTo(tf.panX, zoomSpring) }
            scope.launch { panYAnim.animateTo(tf.panY, zoomSpring) }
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
            // Pinch-to-zoom, pan & double-tap focusable photo viewport
            BoxWithConstraints(
                modifier = Modifier
                    .fillMaxSize()
                    .onSizeChanged { boxSize = it }
                    .pointerInput(item.id, targetFaceId) {
                        detectTapGestures(
                            onDoubleTap = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                focusTargetFaceOrReset()
                            }
                        )
                    }
                    .pointerInput(item.id, targetFaceId) {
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
                                    curScale = (curScale * zoomChange).coerceIn(1f, 5f)
                                    val maxX = (boxSize.width * (curScale - 1f)) * 0.5f
                                    val maxY = (boxSize.height * (curScale - 1f)) * 0.5f
                                    if (curScale <= 1.02f) {
                                        curPanX = 0f
                                        curPanY = 0f
                                    } else {
                                        curPanX = (curPanX + panChange.x).coerceIn(-maxX, maxX)
                                        curPanY = (curPanY + panChange.y).coerceIn(-maxY, maxY)
                                    }
                                    val ts = curScale; val tx = curPanX; val ty = curPanY
                                    scope.launch {
                                        scaleAnim.snapTo(ts)
                                        panXAnim.snapTo(tx)
                                        panYAnim.snapTo(ty)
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
                        model = highResModel,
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

                    if (intrinsicSize != Size.Unspecified && intrinsicSize.width > 0f && intrinsicSize.height > 0f) {
                        val fittedImageRect = remember(containerW, containerH, intrinsicSize) {
                            val scale = min(containerW / intrinsicSize.width, containerH / intrinsicSize.height)
                            val drawnW = intrinsicSize.width * scale
                            val drawnH = intrinsicSize.height * scale
                            val ox = (containerW - drawnW) * 0.5f
                            val oy = (containerH - drawnH) * 0.5f
                            androidx.compose.ui.geometry.Rect(ox, oy, ox + drawnW, oy + drawnH)
                        }
                        val otherFaceRects = remember(photoFaces, targetFaceId, containerW, containerH, intrinsicSize) {
                            photoFaces
                                .filter { it.faceId != targetFaceId && !it.isExcludedByUser }
                                .mapNotNull { f ->
                                    val b = PersonMemoryEngine.FaceBox(f.bboxLeft, f.bboxTop, f.bboxRight, f.bboxBottom)
                                    if (!b.isValidBox || b.isLegacyWholePhotoPlaceholder) return@mapNotNull null
                                    computeFittedFaceRect(
                                        containerW, containerH, intrinsicSize.width, intrinsicSize.height,
                                        b.left, b.top, b.right, b.bottom
                                    )?.let { f to it }
                                }
                        }
                        val targetRect = remember(resolvedTargetBox, containerW, containerH, intrinsicSize) {
                            resolvedTargetBox?.let { b ->
                                computeFittedFaceRect(
                                    containerW, containerH, intrinsicSize.width, intrinsicSize.height,
                                    b.left, b.top, b.right, b.bottom
                                )
                            }
                        }

                        Canvas(modifier = Modifier.fillMaxSize()) {
                            for ((f, r) in otherFaceRects) {
                                drawCameraFocusBrackets(
                                    rect = androidx.compose.ui.geometry.Rect(r.left, r.top, r.left + r.width, r.top + r.height),
                                    isAccent = false,
                                    isPet = f.faceId.contains("_pet"),
                                    bounds = fittedImageRect
                                )
                            }
                            if (targetRect != null) {
                                drawCameraFocusBrackets(
                                    rect = androidx.compose.ui.geometry.Rect(
                                        targetRect.left,
                                        targetRect.top,
                                        targetRect.left + targetRect.width,
                                        targetRect.top + targetRect.height
                                    ),
                                    isAccent = true,
                                    isPet = isPet,
                                    bounds = fittedImageRect
                                )
                            }
                        }

                        val pillGapPx = with(density) { 6.dp.toPx() }
                        val pillH = with(density) { 24.dp.toPx() }
                        val topSafe = with(density) { 92.dp.toPx() }
                        val bottomSafe = with(density) { 126.dp.toPx() }

                        for ((f, r) in otherFaceRects) {
                            val name = f.personId?.let { personNameMap[it] }?.takeIf { it.isNotBlank() } ?: continue
                            val estW = with(density) { (name.length.coerceIn(4, 15) * 7f + 20f).dp.toPx() }
                            val px = (r.left + r.width * 0.5f - estW * 0.5f)
                                .coerceIn(pillGapPx, (containerW - estW - pillGapPx).coerceAtLeast(pillGapPx))
                            val belowY = r.top + r.height + pillGapPx
                            val py = if (belowY + pillH <= containerH - bottomSafe) {
                                belowY
                            } else {
                                (r.top - pillH - pillGapPx).coerceAtLeast(topSafe)
                            }
                            Surface(
                                shape = RoundedCornerShape(50),
                                color = Color(0xCC242830),
                                modifier = Modifier
                                    .offset { IntOffset(px.roundToInt(), py.roundToInt()) }
                                    .border(0.7.dp, Color(0xFFA8B0BC).copy(alpha = 0.45f), RoundedCornerShape(50))
                            ) {
                                Text(
                                    text = name,
                                    color = Color(0xFFD5DAE2),
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.Medium,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                                )
                            }
                        }

                        if (targetRect != null) {
                            val estW = with(density) { (targetLabel.length.coerceIn(6, 20) * 7.2f + 22f).dp.toPx() }
                            val px = (targetRect.left + targetRect.width * 0.5f - estW * 0.5f)
                                .coerceIn(pillGapPx, (containerW - estW - pillGapPx).coerceAtLeast(pillGapPx))
                            val belowY = targetRect.top + targetRect.height + pillGapPx
                            val py = if (belowY + pillH <= containerH - bottomSafe) {
                                belowY
                            } else {
                                (targetRect.top - pillH - pillGapPx).coerceAtLeast(topSafe)
                            }
                            Surface(
                                shape = RoundedCornerShape(50),
                                color = accentColor,
                                shadowElevation = 5.dp,
                                modifier = Modifier
                                    .offset { IntOffset(px.roundToInt(), py.roundToInt()) }
                                    .border(1.dp, Color.White.copy(alpha = 0.55f), RoundedCornerShape(50))
                            ) {
                                Text(
                                    text = targetLabel,
                                    color = Color.White,
                                    fontSize = 11.5.sp,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp)
                                )
                            }
                        }
                    }
                }
            }

            // Top bar with Back, info, and 1-tap "Focus face / Fit photo" toggle
            val isZoomedIn = scaleAnim.value > 1.08f
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.TopCenter)
                    .background(
                        Brush.verticalGradient(listOf(Color.Black.copy(alpha = 0.78f), Color.Transparent))
                    )
                    .statusBarsPadding()
                    .padding(horizontal = 8.dp, vertical = 8.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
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
                            text = title,
                            style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                            color = Color.White,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = subtitle,
                            style = MaterialTheme.typography.labelSmall,
                            color = Color.White.copy(alpha = 0.78f),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = if (isZoomedIn) accentColor else Color.White.copy(alpha = 0.16f),
                        modifier = Modifier
                            .clip(RoundedCornerShape(999.dp))
                            .border(0.7.dp, Color.White.copy(alpha = 0.28f), RoundedCornerShape(999.dp))
                            .clickable {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                focusTargetFaceOrReset()
                            }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            Icon(
                                imageVector = if (isZoomedIn) Icons.Rounded.FullscreenExit else Icons.Rounded.CenterFocusStrong,
                                contentDescription = null,
                                tint = Color.White,
                                modifier = Modifier.size(16.dp)
                            )
                            Text(
                                text = if (isZoomedIn) "Fit" else if (isPet) "Focus pet" else "Focus face",
                                color = Color.White,
                                fontSize = 11.5.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }
                }
            }

            // Bottom action bar: face crop + direct 1-tap decision buttons
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.BottomCenter)
                    .background(
                        Brush.verticalGradient(listOf(Color.Transparent, Color.Black.copy(alpha = 0.84f)))
                    )
                    .navigationBarsPadding()
                    .padding(horizontal = 16.dp, vertical = 14.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    if (!cropPath.isNullOrBlank()) {
                        PersonAvatar(
                            cropPath = cropPath,
                            contentDescription = null,
                            size = 44.dp,
                            isPet = isPet,
                            borderColor = accentColor
                        )
                    }
                    Surface(
                        shape = RoundedCornerShape(14.dp),
                        color = Color.White.copy(alpha = 0.14f),
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(14.dp))
                            .border(0.7.dp, Color.White.copy(alpha = 0.22f), RoundedCornerShape(14.dp))
                            .clickable(onClick = onNegative)
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 12.dp, horizontal = 10.dp),
                            horizontalArrangement = Arrangement.Center,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Close,
                                contentDescription = null,
                                tint = Color(0xFFFF8A80),
                                modifier = Modifier.size(17.dp)
                            )
                            Spacer(Modifier.width(5.dp))
                            Text(
                                text = negativeLabel,
                                color = Color.White,
                                fontSize = 13.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                    Button(
                        onClick = onPositive,
                        shape = RoundedCornerShape(14.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.CheckCircle,
                            contentDescription = null,
                            modifier = Modifier.size(17.dp)
                        )
                        Spacer(Modifier.width(5.dp))
                        Text(
                            text = positiveLabel,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }
        }
    }
}

/**
 * Subtle GPU-composited edge feather for horizontal chip strips: feathers ONLY the edges that can
 * actually scroll so off-screen chips fade gracefully instead of slicing mid-word.
 */
private fun Modifier.horizontalScrollEdgeFade(
    listState: LazyListState,
    fadeWidthDp: androidx.compose.ui.unit.Dp = 22.dp
): Modifier = this
    .graphicsLayer { compositingStrategy = CompositingStrategy.Offscreen }
    .drawWithContent {
        drawContent()
        val fadePx = fadeWidthDp.toPx().coerceAtMost(size.width * 0.25f)
        if (fadePx <= 1f) return@drawWithContent
        if (listState.canScrollBackward) {
            drawRect(
                brush = Brush.horizontalGradient(
                    colors = listOf(Color.Transparent, Color.Black),
                    startX = 0f,
                    endX = fadePx
                ),
                topLeft = Offset.Zero,
                size = Size(fadePx, size.height),
                blendMode = BlendMode.DstIn
            )
        }
        if (listState.canScrollForward) {
            drawRect(
                brush = Brush.horizontalGradient(
                    colors = listOf(Color.Black, Color.Transparent),
                    startX = size.width - fadePx,
                    endX = size.width
                ),
                topLeft = Offset(size.width - fadePx, 0f),
                size = Size(fadePx, size.height),
                blendMode = BlendMode.DstIn
            )
        }
    }
