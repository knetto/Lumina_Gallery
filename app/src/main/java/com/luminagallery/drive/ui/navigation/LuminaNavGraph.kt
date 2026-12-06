package com.luminagallery.drive.ui.navigation

import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.scaleOut
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavBackStackEntry
import androidx.navigation.NavDestination
import androidx.navigation.NavDestination.Companion.hasRoute
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import androidx.navigation.toRoute
import androidx.navigationevent.NavigationEvent
import androidx.navigationevent.NavigationEventTransitionState
import androidx.navigationevent.compose.LocalNavigationEventDispatcherOwner
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.LocalGalleryImageLoader
import com.luminagallery.drive.data.local.LocalMediaRepository
import com.luminagallery.drive.domain.model.AlbumMediaFilter
import com.luminagallery.drive.domain.model.AlbumMediaSort
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.domain.model.SpecialGalleryFilter
import com.luminagallery.drive.ui.components.AlbumTransitionOriginTracker
import com.luminagallery.drive.ui.components.BiometricLockHelper
import com.luminagallery.drive.ui.components.HyperOsRectMorphFrame
import com.luminagallery.drive.ui.components.HyperOsTransitionFrame
import com.luminagallery.drive.ui.components.LocalAlbumTransitionOrigin
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.PopTransitionMode
import com.luminagallery.drive.ui.components.findActivity
import com.luminagallery.drive.ui.components.prefetchAlbumThumbnails
import com.luminagallery.drive.ui.components.prefetchDriveAlbumCovers
import com.luminagallery.drive.ui.components.prefetchPersonAvatars
import com.luminagallery.drive.ui.screens.cleanout.CleanOutScreen
import com.luminagallery.drive.ui.screens.cleanout.CleanOutViewModel
import com.luminagallery.drive.ui.screens.collection.CollectionScreen
import com.luminagallery.drive.ui.screens.collection.CollectionViewModel
import com.luminagallery.drive.ui.screens.compare.CompareScreen
import com.luminagallery.drive.ui.screens.editor.PhotoEditorScreen
import com.luminagallery.drive.ui.screens.folder.FolderScreen
import com.luminagallery.drive.ui.screens.folder.FolderViewModel
import com.luminagallery.drive.ui.screens.home.HomeScreen
import com.luminagallery.drive.ui.screens.home.HomeViewModel
import com.luminagallery.drive.ui.screens.people.PeopleScreen
import com.luminagallery.drive.ui.screens.people.PeopleViewModel
import com.luminagallery.drive.ui.screens.people.PersonDetailScreen
import com.luminagallery.drive.ui.screens.people.PersonDetailViewModel
import com.luminagallery.drive.ui.screens.search.SearchScreen
import com.luminagallery.drive.ui.screens.search.SearchViewModel
import com.luminagallery.drive.ui.screens.settings.SettingsScreen
import com.luminagallery.drive.ui.screens.settings.SettingsViewModel
import com.luminagallery.drive.ui.screens.special.LocationsScreen
import com.luminagallery.drive.ui.screens.special.SpecialCollectionScreen
import com.luminagallery.drive.ui.screens.viewer.ExternalMediaViewerOverlay
import com.luminagallery.drive.ui.screens.viewer.ViewerLaunchContext
import com.luminagallery.drive.ui.screens.viewer.ViewerScreen
import com.luminagallery.drive.ui.screens.viewer.ViewerViewModel
import kotlinx.coroutines.delay
import kotlinx.serialization.Serializable

@Serializable
data object HomeRoute

@Serializable
data class FolderRoute(
    val folderId: String,
    val folderName: String
)

@Serializable
data class CollectionRoute(
    val collectionId: String,
    val collectionName: String
)

@Serializable
data class SpecialCollectionRoute(
    val filterName: String
)

@Serializable
data object LocationsRoute

@Serializable
data object PeopleRoute

@Serializable
data class PersonDetailRoute(
    val personId: String
)

@Serializable
data object CleanOutRoute

@Serializable
data class ViewerRoute(
    val folderId: String,
    val initialItemId: String,
    val isFlattened: Boolean = false,
    val isSearchMode: Boolean = false,
    val searchQuery: String = "",
    val mediaTypeName: String? = null,
    val fromEpochMs: Long? = null,
    val toEpochMs: Long? = null,
    val onlyWithText: Boolean = false,
    val specialFilterName: String? = null,
    val albumFilterName: String? = null,
    val albumSortName: String? = null,
    val locationKey: String? = null,
    val personId: String? = null
)

@Serializable
data class SearchRoute(
    val initialQuery: String = "",
    val similarToItemId: String? = null
)

@Serializable
data object SettingsRoute

@Serializable
data class EditorRoute(
    val itemId: String,
    val sourceUri: String,
    val displayName: String,
    val isLocal: Boolean,
    val isLocked: Boolean = false
)

@Serializable
data class CompareRoute(
    val itemIdsCsv: String
)

private const val KEY_LAST_VIEWED_ITEM_ID = "last_viewed_item_id"
private const val KEY_LAST_VIEWED_ALBUM_ID = "last_viewed_album_id"
private const val KEY_LAST_VIEWED_PERSON_ID = "last_viewed_person_id"

private fun pageSlideSpec() = tween<IntOffset>(
    durationMillis = OneUiMotion.PAGE_SLIDE_MS,
    easing = OneUiMotion.PageSlideEasing
)

private fun linearPageSlideSpec() = tween<IntOffset>(
    durationMillis = OneUiMotion.PAGE_SLIDE_MS,
    easing = LinearEasing
)

/**
 * Keeps the outgoing screen fully composed & untouched until every transition (including the
 * morph frame's own draw-phase animation) has finished. Unlike the old near-opaque fadeOut hold
 * trick this never pushes the whole page into an offscreen alpha layer (a sub-pixel RenderNode
 * scale is free), so grids stay at 120 Hz.
 */
private fun holdStillExit(durationMs: Int = OneUiMotion.MORPH_CLOSE_MS): ExitTransition =
    scaleOut(tween(durationMs, easing = LinearEasing), targetScale = 0.9999f)

/** Incoming morph screen: HyperOsRectMorphFrame drives all visuals (and the transition duration). */
private fun holdStillEnter(): EnterTransition = EnterTransition.None

/**
 * If the NavHost still reports more than one visible entry this long after the last change (and no
 * back gesture is being held), the transition is considered stuck (e.g. a tiny cancelled predictive
 * back flick). Back presses then go straight through instead of being queued forever.
 */
private const val NAV_TRANSITION_STUCK_TIMEOUT_MS = 900L

private fun NavDestination.isMorphRoute(parentDestination: NavDestination? = null): Boolean =
    hasRoute<ViewerRoute>() ||
        hasRoute<FolderRoute>() ||
        hasRoute<CollectionRoute>() ||
        (hasRoute<PersonDetailRoute>() && (
            parentDestination == null ||
                parentDestination.hasRoute<PeopleRoute>() ||
                parentDestination.hasRoute<SearchRoute>()
            ))


@Composable
private fun NavBackStackEntry.lastViewedItemIdState(): State<String?> =
    savedStateHandle.getStateFlow<String?>(KEY_LAST_VIEWED_ITEM_ID, null).collectAsStateWithLifecycle()

private fun NavBackStackEntry.clearLastViewedItemId() {
    savedStateHandle[KEY_LAST_VIEWED_ITEM_ID] = null
}

@Composable
private fun NavBackStackEntry.lastViewedAlbumIdState(): State<String?> =
    savedStateHandle.getStateFlow<String?>(KEY_LAST_VIEWED_ALBUM_ID, null).collectAsStateWithLifecycle()

private fun NavBackStackEntry.clearLastViewedAlbumId() {
    savedStateHandle[KEY_LAST_VIEWED_ALBUM_ID] = null
}

@Composable
private fun NavBackStackEntry.lastViewedPersonIdState(): State<String?> =
    savedStateHandle.getStateFlow<String?>(KEY_LAST_VIEWED_PERSON_ID, null).collectAsStateWithLifecycle()

private fun NavBackStackEntry.clearLastViewedPersonId() {
    savedStateHandle[KEY_LAST_VIEWED_PERSON_ID] = null
}

private fun NavBackStackEntry.isLockedDestination(lockedIds: Set<String>): Boolean {
    if (destination.hasRoute<EditorRoute>()) {
        val route = runCatching { toRoute<EditorRoute>() }.getOrNull()
        if (route?.isLocked == true || route?.sourceUri?.startsWith("file://") == true) {
            return true
        }
    }
    if (lockedIds.isEmpty()) return false
    if (destination.hasRoute<FolderRoute>()) {
        val route = runCatching { toRoute<FolderRoute>() }.getOrNull()
        if (route != null && route.folderId in lockedIds) return true
    }
    if (destination.hasRoute<ViewerRoute>()) {
        val route = runCatching { toRoute<ViewerRoute>() }.getOrNull()
        if (route != null && route.folderId in lockedIds) return true
    }
    return false
}

@Composable
fun LuminaNavGraph(
    externalViewUri: String? = null,
    externalViewMime: String? = null,
    onConsumedExternalView: () -> Unit = {},
    shortcutTarget: String? = null,
    onConsumedShortcut: () -> Unit = {},
    widgetOpenItemId: String? = null,
    onConsumedWidgetItem: () -> Unit = {}
) {
    val navController = rememberNavController()
    val container = LocalAppContainer.current
    val imageLoader = LocalGalleryImageLoader.current
    val activityContext = LocalContext.current
    val appContext = activityContext.applicationContext
    val lifecycleOwner = LocalLifecycleOwner.current
    val lockedAlbumIds by container.galleryExtrasRepository.lockedAlbumIdsFlow
        .collectAsStateWithLifecycle(initialValue = container.galleryExtrasRepository.latestLockedAlbumIds)
    val originTracker = remember { AlbumTransitionOriginTracker() }

    fun findParentEntryId(entryId: String): String? {
        val stack = navController.currentBackStack.value
        val myIdx = stack.indexOfLast { it.id == entryId }
        return if (myIdx > 0) stack[myIdx - 1].id else navController.previousBackStackEntry?.id
    }

    fun writeToParentSavedState(parentEntryId: String?, key: String, value: String) {
        val targetEntry = if (parentEntryId != null) {
            navController.currentBackStack.value.lastOrNull { it.id == parentEntryId }
        } else {
            navController.previousBackStackEntry
        }
        targetEntry?.savedStateHandle?.set(key, value)
    }

    // Track active NavHost transitions so back-to-back closes (e.g. close photo then immediately
    // close album) play BOTH animations cleanly one after the other instead of NavHost cancelling
    // the second route's exit transition mid-flight!
    val visibleEntries by navController.visibleEntries.collectAsStateWithLifecycle()
    var pendingBackPops by remember { mutableIntStateOf(0) }

    // Self-healing guard: a transition that never reports completion (cancelled micro back-flick,
    // interrupted seek, app backgrounded mid-animation...) must never swallow back presses forever.
    val transitionInFlight = visibleEntries.size > 1
    var navTransitionStuck by remember { mutableStateOf(false) }
    LaunchedEffect(transitionInFlight, visibleEntries.lastOrNull()?.id, originTracker.backGestureActive) {
        navTransitionStuck = false
        if (transitionInFlight && !originTracker.backGestureActive) {
            delay(NAV_TRANSITION_STUCK_TIMEOUT_MS)
            navTransitionStuck = true
        }
    }

    fun safePopBackStack() {
        if (navController.previousBackStackEntry == null) {
            pendingBackPops = 0
            return
        }
        val inFlight = navController.visibleEntries.value.size > 1
        if (inFlight && !navTransitionStuck) {
            if (pendingBackPops < 2) {
                pendingBackPops += 1
            }
        } else {
            pendingBackPops = 0
            navController.popBackStack()
        }
    }

    // Passive observer of the system back gesture (never consumes it): lets the page frames switch
    // to direct finger tracking while the NavHost seeks its predictive-back transition.
    val navigationEventOwner = LocalNavigationEventDispatcherOwner.current
    LaunchedEffect(navigationEventOwner) {
        navigationEventOwner?.navigationEventDispatcher?.transitionState?.collect { state ->
            if (state is NavigationEventTransitionState.InProgress) {
                originTracker.onBackGesture(
                    active = true,
                    swipeEdge = state.latestEvent.swipeEdge,
                    touchY = state.latestEvent.touchY
                )
            } else {
                originTracker.onBackGesture(active = false, swipeEdge = 0)
            }
        }
    }

    LaunchedEffect(visibleEntries.size, pendingBackPops, navTransitionStuck) {
        if (pendingBackPops <= 0) return@LaunchedEffect
        if (navController.previousBackStackEntry == null) {
            pendingBackPops = 0
            return@LaunchedEffect
        }
        if (visibleEntries.size <= 1 || navTransitionStuck) {
            withFrameNanos { }
            val settled = navController.visibleEntries.value.size <= 1
            if (navController.previousBackStackEntry != null && (settled || navTransitionStuck)) {
                pendingBackPops -= 1
                navController.popBackStack()
            } else if (navController.previousBackStackEntry == null) {
                pendingBackPops = 0
            }
        }
    }

    // Auto-relock private albums whenever the app goes to background (home / recents / screen lock),
    // while ignoring transient configuration changes like device rotation.
    DisposableEffect(lifecycleOwner, navController, activityContext) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                val activity = activityContext.findActivity()
                if (activity?.isChangingConfigurations == true) return@LifecycleEventObserver
                val currentLocked = container.galleryExtrasRepository.latestLockedAlbumIds
                val entriesToCheck = buildList {
                    navController.currentBackStackEntry?.let(::add)
                    navController.previousBackStackEntry?.let(::add)
                    addAll(navController.visibleEntries.value)
                }
                if (entriesToCheck.any { it.isLockedDestination(currentLocked) }) {
                    pendingBackPops = 0
                    navController.popBackStack(route = HomeRoute, inclusive = false)
                }
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    // Handle static launcher shortcuts (Search, Favorites, Trash, Clean Out)
    LaunchedEffect(shortcutTarget) {
        val target = shortcutTarget ?: return@LaunchedEffect
        pendingBackPops = 0
        when (target) {
            "search" -> navController.navigate(SearchRoute()) { launchSingleTop = true }
            "favorites" -> navController.navigate(SpecialCollectionRoute(SpecialGalleryFilter.FAVORITES.name))
            "trash" -> navController.navigate(SpecialCollectionRoute(SpecialGalleryFilter.TRASH.name))
            "cleanout" -> navController.navigate(CleanOutRoute) { launchSingleTop = true }
        }
        onConsumedShortcut()
    }

    // Handle Home Screen Photo Widget tap deep-link
    LaunchedEffect(widgetOpenItemId) {
        val itemId = widgetOpenItemId ?: return@LaunchedEffect
        pendingBackPops = 0
        navController.navigate(
            ViewerRoute(
                folderId = LocalMediaRepository.LOCAL_BUCKET_ALL,
                initialItemId = itemId
            )
        )
        onConsumedWidgetItem()
    }

    fun isAlbumLocked(folderId: String): Boolean =
        folderId in lockedAlbumIds || folderId in container.galleryExtrasRepository.latestLockedAlbumIds

    fun prewarmFolderAndNavigate(folderId: String, folderName: String) {
        val navigateNow: () -> Unit = {
            pendingBackPops = 0
            val prefs = container.preferencesManager.latestPreferences
            val highRes = container.networkMonitor.networkState.value.isUnmeteredWifi || !prefs.wifiOnlyHighRes
            val cachedItems = if (LocalMediaRepository.isLocalFolderId(folderId)) {
                container.localMediaRepository.getCachedAlbumMedia(folderId)
            } else {
                container.galleryRepository.getCachedFolderMedia(folderId).orEmpty()
            }
            if (cachedItems.isNotEmpty()) {
                prefetchAlbumThumbnails(
                    context = appContext,
                    imageLoader = imageLoader,
                    items = cachedItems,
                    isUnmeteredWifi = highRes,
                    maxItems = 24
                )
            }
            if (!LocalMediaRepository.isLocalFolderId(folderId)) {
                val cachedSubs = container.galleryRepository.getCachedSubfolders(folderId).orEmpty()
                if (cachedSubs.isNotEmpty()) {
                    prefetchDriveAlbumCovers(
                        context = appContext,
                        imageLoader = imageLoader,
                        folders = cachedSubs,
                        isUnmeteredWifi = highRes,
                        maxCovers = 16
                    )
                }
            }
            navController.navigate(FolderRoute(folderId, folderName))
        }

        if (isAlbumLocked(folderId)) {
            BiometricLockHelper.authenticate(
                context = activityContext,
                title = "Unlock \"$folderName\"",
                subtitle = "Verify your identity to open locked album",
                onSuccess = navigateNow,
                onFailure = { msg ->
                    Toast.makeText(activityContext, msg, Toast.LENGTH_SHORT).show()
                }
            )
        } else {
            navigateNow()
        }
    }

    CompositionLocalProvider(LocalAlbumTransitionOrigin provides originTracker) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(MaterialTheme.colorScheme.background)
        ) {
            NavHost(
                navController = navController,
                startDestination = HomeRoute,
                enterTransition = {
                    // Xiaomi HyperOS crisp full-width page push
                    slideInHorizontally(pageSlideSpec()) { it }
                },
                exitTransition = {
                    // Never run card-morph on a screen moving to background behind a newly pushed child route
                    originTracker.setMorphEnabled(initialState.id, false)
                    originTracker.setPredictivePopEntry(initialState.id, false)
                    val toMorphRoute = targetState.destination.isMorphRoute(parentDestination = initialState.destination)
                    originTracker.notePush(dimBackground = !toMorphRoute)
                    if (toMorphRoute) {
                        // Grid / album / people list stays perfectly still while the tapped card blooms open
                        // (exact HyperOS behaviour, keeps the recorded tile rects valid for the return trip).
                        holdStillExit(OneUiMotion.MORPH_OPEN_MS)
                    } else {
                        // Underlying page drifts left a quarter width under a soft depth scrim
                        slideOutHorizontally(pageSlideSpec()) { -it / 4 }
                    }
                },
                popEnterTransition = {
                    // Never run card-morph on a screen returning from background as a child route pops above it
                    originTracker.setMorphEnabled(targetState.id, false)
                    originTracker.setPredictivePopEntry(targetState.id, false)
                    val fromMorphRoute = initialState.destination.isMorphRoute(parentDestination = targetState.destination)
                    originTracker.notePop(
                        dimBackground = !fromMorphRoute,
                        mode = if (fromMorphRoute) PopTransitionMode.MORPH else PopTransitionMode.SLIDE_BUTTON
                    )
                    if (fromMorphRoute) {
                        // Grid stays rock-solid so the photo / album / person lands pixel-for-pixel on its slot
                        EnterTransition.None
                    } else {
                        slideInHorizontally(pageSlideSpec()) { -it / 4 }
                    }
                },
                popExitTransition = {
                    originTracker.setPredictivePopEntry(initialState.id, false)
                    slideOutHorizontally(pageSlideSpec()) { it }
                },
                predictivePopEnterTransition = { swipeEdge ->
                    // Explicit predictive-back override so Navigation Compose 2.10+ NEVER substitutes
                    // DefaultNavTransitions.fadeIn() over black on gesture back!
                    originTracker.setMorphEnabled(targetState.id, false)
                    originTracker.setPredictivePopEntry(targetState.id, false)
                    val fromMorphRoute = initialState.destination.isMorphRoute(parentDestination = targetState.destination)
                    when {
                        fromMorphRoute -> {
                            originTracker.notePop(
                                dimBackground = false,
                                mode = PopTransitionMode.MORPH,
                                swipeEdge = swipeEdge
                            )
                            EnterTransition.None
                        }
                        swipeEdge == NavigationEvent.EDGE_RIGHT -> {
                            originTracker.notePop(
                                dimBackground = true,
                                mode = PopTransitionMode.PREDICTIVE_RIGHT_CARD,
                                swipeEdge = swipeEdge
                            )
                            EnterTransition.None
                        }
                        else -> {
                            originTracker.notePop(
                                dimBackground = true,
                                mode = PopTransitionMode.PREDICTIVE_LEFT_SLIDE,
                                swipeEdge = swipeEdge
                            )
                            slideInHorizontally(linearPageSlideSpec()) { -it / 4 }
                        }
                    }
                },
                predictivePopExitTransition = { swipeEdge ->
                    // Explicit predictive-back override so Navigation Compose 2.10+ NEVER applies
                    // DefaultNavTransitions.scaleOut(0.7f) on top of our morph frames or slides!
                    val isMorphExit = initialState.destination.isMorphRoute(parentDestination = targetState.destination)
                    when {
                        isMorphExit -> {
                            originTracker.setMorphEnabled(initialState.id, true)
                            originTracker.setPredictivePopEntry(initialState.id, true)
                            originTracker.notePop(
                                dimBackground = false,
                                mode = PopTransitionMode.MORPH,
                                swipeEdge = swipeEdge
                            )
                            holdStillExit(OneUiMotion.PREDICTIVE_MORPH_CLOSE_MS)
                        }
                        swipeEdge == NavigationEvent.EDGE_RIGHT -> {
                            originTracker.setMorphEnabled(initialState.id, false)
                            originTracker.setPredictivePopEntry(initialState.id, true)
                            originTracker.notePop(
                                dimBackground = true,
                                mode = PopTransitionMode.PREDICTIVE_RIGHT_CARD,
                                swipeEdge = swipeEdge
                            )
                            holdStillExit(OneUiMotion.PREDICTIVE_PAGE_POP_MS)
                        }
                        else -> {
                            originTracker.setMorphEnabled(initialState.id, false)
                            originTracker.setPredictivePopEntry(initialState.id, true)
                            originTracker.notePop(
                                dimBackground = true,
                                mode = PopTransitionMode.PREDICTIVE_LEFT_SLIDE,
                                swipeEdge = swipeEdge
                            )
                            slideOutHorizontally(linearPageSlideSpec()) { it }
                        }
                    }
                }
            ) {
                composable<HomeRoute> { backStackEntry ->
                    val homeViewModel: HomeViewModel = viewModel(
                        factory = HomeViewModel.Factory(container)
                    )
                    val lastViewedItemId by backStackEntry.lastViewedItemIdState()
                    val lastViewedAlbumId by backStackEntry.lastViewedAlbumIdState()

                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        HomeScreen(
                            viewModel = homeViewModel,
                            lastViewedItemId = lastViewedItemId,
                            onConsumedLastViewedItemId = { backStackEntry.clearLastViewedItemId() },
                            lastViewedAlbumId = lastViewedAlbumId,
                            onConsumedLastViewedAlbumId = { backStackEntry.clearLastViewedAlbumId() },
                            onOpenFolder = { folderId, folderName ->
                                prewarmFolderAndNavigate(folderId, folderName)
                            },
                            onOpenCollection = { collectionId, collectionName ->
                                navController.navigate(CollectionRoute(collectionId, collectionName))
                            },
                            onOpenPictureViewer = { itemId ->
                                navController.navigate(
                                    ViewerRoute(
                                        folderId = LocalMediaRepository.LOCAL_BUCKET_ALL,
                                        initialItemId = itemId
                                    )
                                )
                            },
                            onOpenSearch = {
                                navController.navigate(SearchRoute())
                            },
                            onOpenSettings = {
                                navController.navigate(SettingsRoute)
                            },
                            onOpenSpecialFilter = { filter ->
                                val prefs = container.preferencesManager.latestPreferences
                                val highRes = container.networkMonitor.networkState.value.isUnmeteredWifi || !prefs.wifiOnlyHighRes
                                val blocked = container.galleryRepository.expandBlockedFolderIds(
                                    container.galleryExtrasRepository.latestLockedAlbumIds +
                                        container.galleryExtrasRepository.latestHiddenAlbumIds
                                )
                                val previewItems = when (filter) {
                                    SpecialGalleryFilter.FAVORITES -> {
                                        val localById = container.localMediaRepository.getCachedMediaById()
                                        val driveById = container.galleryRepository.getCachedMediaById()
                                        container.galleryExtrasRepository.latestFavoriteItemIds
                                            .mapNotNull { id ->
                                                val item = localById[id] ?: driveById[id]
                                                if (item != null && item.parentId !in blocked) item else null
                                            }
                                            .sortedByDescending { it.createdTimeEpochMs }
                                            .take(24)
                                    }
                                    SpecialGalleryFilter.VIDEOS ->
                                        com.luminagallery.drive.data.repository.GalleryRepository.mergeSortedMediaDesc(
                                            first = container.localMediaRepository.getCachedAlbumMedia(LocalMediaRepository.LOCAL_BUCKET_VIDEOS),
                                            second = container.galleryRepository.getCachedAllVideos(),
                                            blockedIds = blocked,
                                            limit = 24
                                        )
                                    SpecialGalleryFilter.RECENT ->
                                        com.luminagallery.drive.data.repository.GalleryRepository.mergeSortedMediaDesc(
                                            first = container.localMediaRepository.getCachedAllMedia(),
                                            second = container.galleryRepository.getCachedAllMedia(),
                                            blockedIds = blocked,
                                            limit = 24
                                        )
                                    SpecialGalleryFilter.TRASH ->
                                        container.localMediaRepository.getCachedTrashedMedia().take(24)
                                }
                                prefetchAlbumThumbnails(
                                    context = appContext,
                                    imageLoader = imageLoader,
                                    items = previewItems,
                                    isUnmeteredWifi = highRes,
                                    maxItems = 24,
                                    isTrashed = filter == SpecialGalleryFilter.TRASH
                                )
                                navController.navigate(SpecialCollectionRoute(filter.name))
                            },
                            onOpenLocations = {
                                navController.navigate(LocationsRoute)
                            },
                            onOpenPeople = {
                                val crops = container.smartRecognitionManager.getCachedPersons()
                                    .asSequence()
                                    .filterNot { it.isHidden }
                                    .mapNotNull { it.coverCropPath?.takeIf(String::isNotBlank) }
                                    .take(24)
                                    .toList()
                                prefetchPersonAvatars(appContext, imageLoader, crops, maxAvatars = 24)
                                navController.navigate(PeopleRoute)
                            },
                            onOpenCleanOut = {
                                navController.navigate(CleanOutRoute)
                            },
                            onOpenCompare = { ids ->
                                navController.navigate(CompareRoute(ids.joinToString(",")))
                            },
                            onOpenStoryMediaItem = { mediaItem ->
                                originTracker.recordTappedMediaItem(mediaItem)
                                val targetFolder = if (mediaItem.isLocal) {
                                    LocalMediaRepository.LOCAL_BUCKET_ALL
                                } else {
                                    mediaItem.parentId.orEmpty()
                                }
                                navController.navigate(
                                    ViewerRoute(
                                        folderId = targetFolder,
                                        initialItemId = mediaItem.id
                                    )
                                )
                            },
                            onOpenPhotoEditor = { mediaItem ->
                                navController.navigate(
                                    EditorRoute(
                                        itemId = mediaItem.id,
                                        sourceUri = mediaItem.localContentUri.orEmpty(),
                                        displayName = mediaItem.name,
                                        isLocal = mediaItem.isLocal
                                    )
                                )
                            }
                        )
                    }
                }

                composable<SpecialCollectionRoute> { backStackEntry ->
                    val route = backStackEntry.toRoute<SpecialCollectionRoute>()
                    val filter = runCatching { SpecialGalleryFilter.valueOf(route.filterName) }
                        .getOrDefault(SpecialGalleryFilter.VIDEOS)

                    val lastViewedItemId by backStackEntry.lastViewedItemIdState()
                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        SpecialCollectionScreen(
                            filter = filter,
                            lastViewedItemId = lastViewedItemId,
                            onConsumedLastViewedItemId = { backStackEntry.clearLastViewedItemId() },
                            onNavigateBack = { safePopBackStack() },
                            onOpenViewer = { activeFilter, itemId ->
                                navController.navigate(
                                    ViewerRoute(
                                        folderId = "",
                                        initialItemId = itemId,
                                        specialFilterName = activeFilter.name
                                    )
                                )
                            }
                        )
                    }
                }

                composable<LocationsRoute> { backStackEntry ->
                    val lastViewedItemId by backStackEntry.lastViewedItemIdState()
                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        LocationsScreen(
                            lastViewedItemId = lastViewedItemId,
                            onConsumedLastViewedItemId = { backStackEntry.clearLastViewedItemId() },
                            onNavigateBack = { safePopBackStack() },
                            onOpenPhoto = { item, locKey ->
                                navController.navigate(
                                    ViewerRoute(
                                        folderId = LocalMediaRepository.LOCAL_BUCKET_ALL,
                                        initialItemId = item.id,
                                        locationKey = locKey
                                    )
                                )
                            }
                        )
                    }
                }

                composable<PeopleRoute> { backStackEntry ->
                    val peopleViewModel: PeopleViewModel = viewModel(
                        factory = PeopleViewModel.Factory(container)
                    )
                    val lastViewedPersonId by backStackEntry.lastViewedPersonIdState()
                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        PeopleScreen(
                            viewModel = peopleViewModel,
                            lastViewedPersonId = lastViewedPersonId,
                            onConsumedLastViewedPersonId = { backStackEntry.clearLastViewedPersonId() },
                            onNavigateBack = { safePopBackStack() },
                            onOpenPerson = { personId ->
                                val prefs = container.preferencesManager.latestPreferences
                                val highRes = container.networkMonitor.networkState.value.isUnmeteredWifi || !prefs.wifiOnlyHighRes
                                val blocked = container.galleryRepository.expandBlockedFolderIds(
                                    container.galleryExtrasRepository.latestLockedAlbumIds +
                                        container.galleryExtrasRepository.latestHiddenAlbumIds
                                )
                                val localById = container.localMediaRepository.getCachedMediaById()
                                val driveById = container.galleryRepository.getCachedMediaById()
                                val personItems = container.smartRecognitionManager.getCachedActiveLightFaces()
                                    .asSequence()
                                    .filter { it.personId == personId }
                                    .mapNotNull { localById[it.itemId] ?: driveById[it.itemId] }
                                    .filterNot { it.parentId in blocked }
                                    .distinctBy { it.id }
                                    .sortedByDescending { it.createdTimeEpochMs }
                                    .take(20)
                                    .toList()
                                prefetchAlbumThumbnails(appContext, imageLoader, personItems, highRes, maxItems = 20)
                                navController.navigate(PersonDetailRoute(personId))
                            }
                        )
                    }
                }

                // True Xiaomi HyperOS / Apple Photos Circle-to-FullScreen Morph for Person albums!
                // Expands directly out of the tapped circular portrait avatar & shrinks back into a
                // perfect circle right inside the avatar slot. Falls back to crisp slide when opened
                // from Viewer's EXIF sheet (where no avatar sits on screen).
                composable<PersonDetailRoute>(
                    enterTransition = {
                        val useMorph = initialState.destination.hasRoute<PeopleRoute>() ||
                            initialState.destination.hasRoute<SearchRoute>()
                        originTracker.setMorphEnabled(targetState.id, useMorph)
                        originTracker.setPredictivePopEntry(targetState.id, false)
                        if (useMorph) holdStillEnter() else slideInHorizontally(pageSlideSpec()) { it }
                    },
                    exitTransition = null,
                    popEnterTransition = null,
                    popExitTransition = {
                        val useMorph = targetState.destination.hasRoute<PeopleRoute>() ||
                            targetState.destination.hasRoute<SearchRoute>()
                        originTracker.setMorphEnabled(initialState.id, useMorph)
                        originTracker.setPredictivePopEntry(initialState.id, false)
                        if (useMorph) holdStillExit(OneUiMotion.MORPH_CLOSE_MS) else slideOutHorizontally(pageSlideSpec()) { it }
                    }
                ) { backStackEntry ->
                    val route = backStackEntry.toRoute<PersonDetailRoute>()
                    val parentScopeId = remember(backStackEntry.id) { findParentEntryId(backStackEntry.id) }
                    val detailViewModel: PersonDetailViewModel = viewModel(
                        key = "person_${route.personId}",
                        factory = PersonDetailViewModel.Factory(route.personId, container)
                    )
                    val lastViewedItemId by backStackEntry.lastViewedItemIdState()

                    LaunchedEffect(route.personId, parentScopeId) {
                        writeToParentSavedState(parentScopeId, KEY_LAST_VIEWED_PERSON_ID, route.personId)
                    }

                    HyperOsRectMorphFrame(
                        entryId = backStackEntry.id,
                        targetKey = "person_${route.personId}",
                        parentScopeId = parentScopeId,
                        circularTarget = true,
                        verticalCropBias = 0f,
                        backdropMaxAlpha = 0.34f,
                        fallbackToLastBounds = false,
                        midFlightCornerBump = 0.dp,
                        hideSourceWhileMorphing = true,
                        useAlbumCoverCrossfade = true,
                        previewMinScale = 0.84f,
                        previewCornerRadius = 28.dp
                    ) {
                        PersonDetailScreen(
                            personId = route.personId,
                            lastViewedItemId = lastViewedItemId,
                            onConsumedLastViewedItemId = { backStackEntry.clearLastViewedItemId() },
                            viewModel = detailViewModel,
                            onNavigateBack = { safePopBackStack() },
                            onOpenViewer = { pids, itemId ->
                                navController.navigate(
                                    ViewerRoute(
                                        folderId = "",
                                        initialItemId = itemId,
                                        personId = pids.joinToString(",")
                                    )
                                )
                            },
                            onOpenPerson = { targetPid ->
                                navController.navigate(PersonDetailRoute(targetPid))
                            },
                            onOpenCompare = { ids ->
                                navController.navigate(CompareRoute(ids.joinToString(",")))
                            }
                        )
                    }
                }

                composable<CleanOutRoute> { backStackEntry ->
                    val cleanOutViewModel: CleanOutViewModel = viewModel(
                        factory = CleanOutViewModel.Factory(container)
                    )
                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        CleanOutScreen(
                            viewModel = cleanOutViewModel,
                            onNavigateBack = { safePopBackStack() },
                            onOpenPreview = { item ->
                                navController.navigate(
                                    ViewerRoute(
                                        folderId = LocalMediaRepository.LOCAL_BUCKET_ALL,
                                        initialItemId = item.id
                                    )
                                )
                            },
                            onOpenCompare = { ids ->
                                navController.navigate(CompareRoute(ids.joinToString(",")))
                            }
                        )
                    }
                }

                // True Xiaomi HyperOS Rect-to-Rect Morph for Collections (shrinks right into the exact tapped cover!)
                composable<CollectionRoute>(
                    enterTransition = {
                        originTracker.setMorphEnabled(targetState.id, true)
                        originTracker.setPredictivePopEntry(targetState.id, false)
                        holdStillEnter()
                    },
                    exitTransition = null,
                    popEnterTransition = null,
                    popExitTransition = {
                        originTracker.setMorphEnabled(initialState.id, true)
                        originTracker.setPredictivePopEntry(initialState.id, false)
                        holdStillExit(OneUiMotion.MORPH_CLOSE_MS)
                    }
                ) { backStackEntry ->
                    val route = backStackEntry.toRoute<CollectionRoute>()
                    val parentScopeId = remember(backStackEntry.id) { findParentEntryId(backStackEntry.id) }
                    val collectionViewModel: CollectionViewModel = viewModel(
                        key = "collection_${route.collectionId}",
                        factory = CollectionViewModel.Factory(
                            collectionId = route.collectionId,
                            collectionName = route.collectionName,
                            container = container
                        )
                    )
                    val lastViewedAlbumId by backStackEntry.lastViewedAlbumIdState()
                    HyperOsRectMorphFrame(
                        entryId = backStackEntry.id,
                        targetKey = route.collectionId,
                        parentScopeId = parentScopeId,
                        targetCornerRadius = 18.dp,
                        verticalCropBias = 0f,
                        backdropMaxAlpha = 0.34f,
                        fallbackToLastBounds = false,
                        midFlightCornerBump = 8.dp,
                        hideSourceWhileMorphing = true,
                        useAlbumCoverCrossfade = true,
                        previewMinScale = 0.84f
                    ) {
                        CollectionScreen(
                            viewModel = collectionViewModel,
                            lastViewedAlbumId = lastViewedAlbumId,
                            onConsumedLastViewedAlbumId = { backStackEntry.clearLastViewedAlbumId() },
                            onNavigateBack = { safePopBackStack() },
                            onNavigateHome = {
                                navController.popBackStack(route = HomeRoute, inclusive = false)
                            },
                            onOpenAlbum = { folderId, folderName ->
                                prewarmFolderAndNavigate(folderId, folderName)
                            },
                            onOpenSubCollection = { subId, subName ->
                                navController.navigate(CollectionRoute(subId, subName))
                            },
                            onOpenBreadcrumbCollection = { ancestorId, ancestorName ->
                                val popped = navController.popBackStack(
                                    route = CollectionRoute(ancestorId, ancestorName),
                                    inclusive = false
                                )
                                if (!popped) {
                                    navController.navigate(CollectionRoute(ancestorId, ancestorName))
                                }
                            }
                        )
                    }
                }

                // True Xiaomi HyperOS Rect-to-Rect Morph for Albums (expands out of & shrinks directly into the exact tapped album card!)
                composable<FolderRoute>(
                    enterTransition = {
                        originTracker.setMorphEnabled(targetState.id, true)
                        originTracker.setPredictivePopEntry(targetState.id, false)
                        holdStillEnter()
                    },
                    exitTransition = null,
                    popEnterTransition = null,
                    popExitTransition = {
                        originTracker.setMorphEnabled(initialState.id, true)
                        originTracker.setPredictivePopEntry(initialState.id, false)
                        holdStillExit(OneUiMotion.MORPH_CLOSE_MS)
                    }
                ) { backStackEntry ->
                    val route = backStackEntry.toRoute<FolderRoute>()
                    val parentScopeId = remember(backStackEntry.id) { findParentEntryId(backStackEntry.id) }
                    val folderViewModel: FolderViewModel = viewModel(
                        key = "folder_${route.folderId}",
                        factory = FolderViewModel.Factory(
                            folderId = route.folderId,
                            folderName = route.folderName,
                            container = container
                        )
                    )

                    val activeFolderState by folderViewModel.uiState
                        .collectAsStateWithLifecycle()
                    val resolvedFolderId = activeFolderState.folderId.ifBlank { route.folderId }

                    LaunchedEffect(resolvedFolderId, parentScopeId) {
                        writeToParentSavedState(parentScopeId, KEY_LAST_VIEWED_ALBUM_ID, resolvedFolderId)
                    }

                    val lastViewedItemId by backStackEntry.lastViewedItemIdState()

                    HyperOsRectMorphFrame(
                        entryId = backStackEntry.id,
                        targetKey = resolvedFolderId,
                        parentScopeId = parentScopeId,
                        targetCornerRadius = 18.dp,
                        verticalCropBias = 0f,
                        backdropMaxAlpha = 0.34f,
                        fallbackToLastBounds = false,
                        midFlightCornerBump = 8.dp,
                        hideSourceWhileMorphing = true,
                        useAlbumCoverCrossfade = true,
                        previewMinScale = 0.84f
                    ) {
                        FolderScreen(
                            viewModel = folderViewModel,
                            lastViewedItemId = lastViewedItemId,
                            onConsumedLastViewedItemId = { backStackEntry.clearLastViewedItemId() },
                            onNavigateBack = { safePopBackStack() },
                            onNavigateHome = {
                                navController.popBackStack(route = HomeRoute, inclusive = false)
                            },
                            onOpenSubfolder = { subId, subName ->
                                prewarmFolderAndNavigate(subId, subName)
                            },
                            onOpenBreadcrumb = { ancestorId, ancestorName ->
                                val openAncestor = {
                                    val popped = navController.popBackStack(
                                        route = FolderRoute(ancestorId, ancestorName),
                                        inclusive = false
                                    )
                                    if (!popped) {
                                        navController.navigate(FolderRoute(ancestorId, ancestorName))
                                    }
                                }
                                if (isAlbumLocked(ancestorId)) {
                                    BiometricLockHelper.authenticate(
                                        context = activityContext,
                                        title = "Unlock \"$ancestorName\"",
                                        subtitle = "Verify your identity to open locked album",
                                        onSuccess = openAncestor,
                                        onFailure = { msg ->
                                            Toast.makeText(activityContext, msg, Toast.LENGTH_SHORT).show()
                                        }
                                    )
                                } else {
                                    openAncestor()
                                }
                            },
                            onOpenViewer = { folderId, itemId, isFlattened, filter, sort ->
                                navController.navigate(
                                    ViewerRoute(
                                        folderId = folderId,
                                        initialItemId = itemId,
                                        isFlattened = isFlattened,
                                        albumFilterName = filter.name,
                                        albumSortName = sort.name
                                    )
                                )
                            },
                            onOpenSearch = {
                                navController.navigate(SearchRoute())
                            },
                            onOpenCompare = { ids ->
                                navController.navigate(CompareRoute(ids.joinToString(",")))
                            }
                        )
                    }
                }

                composable<SearchRoute> { backStackEntry ->
                    val route = backStackEntry.toRoute<SearchRoute>()
                    val searchViewModel: SearchViewModel = viewModel(
                        key = "search_${route.initialQuery}_${route.similarToItemId.orEmpty()}",
                        factory = SearchViewModel.Factory(
                            container = container,
                            initialQuery = route.initialQuery,
                            initialSimilarToItemId = route.similarToItemId
                        )
                    )
                    val lastViewedItemId by backStackEntry.lastViewedItemIdState()
                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        SearchScreen(
                            viewModel = searchViewModel,
                            lastViewedItemId = lastViewedItemId,
                            onConsumedLastViewedItemId = { backStackEntry.clearLastViewedItemId() },
                            onNavigateBack = { safePopBackStack() },
                            onOpenPeople = {
                                navController.navigate(PeopleRoute)
                            },
                            onOpenPersonDetail = { personId ->
                                navController.navigate(PersonDetailRoute(personId))
                            },
                            onOpenViewer = { itemId, query, mediaType, fromMs, toMs, onlyWithText, personIdsCsv ->
                                navController.navigate(
                                    ViewerRoute(
                                        folderId = "",
                                        initialItemId = itemId,
                                        isSearchMode = true,
                                        searchQuery = query,
                                        mediaTypeName = mediaType?.name,
                                        fromEpochMs = fromMs,
                                        toEpochMs = toMs,
                                        onlyWithText = onlyWithText,
                                        personId = personIdsCsv
                                    )
                                )
                            },
                            onOpenCompare = { ids ->
                                navController.navigate(CompareRoute(ids.joinToString(",")))
                            }
                        )
                    }
                }

                // True Xiaomi HyperOS / Apple Photos Rect-to-Rect Morph for full-screen Viewer
                // (expands directly out of the tapped thumbnail & shrinks straight back into the active photo's tile!)
                composable<ViewerRoute>(
                    enterTransition = {
                        originTracker.setMorphEnabled(targetState.id, true)
                        originTracker.setPredictivePopEntry(targetState.id, false)
                        holdStillEnter()
                    },
                    exitTransition = {
                        // Viewer -> Editor / PersonDetail / Search: regular HyperOS page push
                        originTracker.setMorphEnabled(initialState.id, false)
                        originTracker.setPredictivePopEntry(initialState.id, false)
                        originTracker.notePush(dimBackground = true)
                        slideOutHorizontally(pageSlideSpec()) { -it / 4 }
                    },
                    popEnterTransition = {
                        originTracker.setMorphEnabled(targetState.id, false)
                        originTracker.setPredictivePopEntry(targetState.id, false)
                        originTracker.notePop(dimBackground = true, mode = PopTransitionMode.SLIDE_BUTTON)
                        slideInHorizontally(pageSlideSpec()) { -it / 4 }
                    },
                    popExitTransition = {
                        originTracker.setMorphEnabled(initialState.id, true)
                        originTracker.setPredictivePopEntry(initialState.id, false)
                        holdStillExit(OneUiMotion.MORPH_CLOSE_MS)
                    }
                ) { backStackEntry ->
                    val route = backStackEntry.toRoute<ViewerRoute>()
                    val parentScopeId = remember(backStackEntry.id) { findParentEntryId(backStackEntry.id) }
                    val mediaType = route.mediaTypeName?.let {
                        runCatching { MediaType.valueOf(it) }.getOrNull()
                    }
                    val specialFilter = route.specialFilterName?.let {
                        runCatching { SpecialGalleryFilter.valueOf(it) }.getOrNull()
                    }
                    val albumFilter = route.albumFilterName?.let {
                        runCatching { AlbumMediaFilter.valueOf(it) }.getOrNull()
                    } ?: AlbumMediaFilter.ALL
                    val albumSort = route.albumSortName?.let {
                        runCatching { AlbumMediaSort.valueOf(it) }.getOrNull()
                    } ?: AlbumMediaSort.DATE_DESC
                    val initialTappedItem = remember(route.initialItemId) {
                        originTracker.lastTappedMediaItem?.takeIf { it.id == route.initialItemId }
                    }
                    val parsedPersonIds = remember(route.personId) {
                        route.personId.orEmpty().split(",").map { it.trim() }.filter { it.isNotEmpty() }
                    }
                    val viewerViewModel: ViewerViewModel = viewModel(
                        key = "viewer_${route.folderId}_${route.initialItemId}_${route.isFlattened}_${route.isSearchMode}_${route.onlyWithText}_${route.specialFilterName}_${route.albumFilterName}_${route.albumSortName}_${route.locationKey}_${route.personId}",
                        factory = ViewerViewModel.Factory(
                            launchContext = ViewerLaunchContext(
                                folderId = route.folderId,
                                initialItemId = route.initialItemId,
                                isFlattened = route.isFlattened,
                                isSearchMode = route.isSearchMode,
                                searchQuery = route.searchQuery,
                                mediaTypeFilter = mediaType,
                                fromEpochMs = route.fromEpochMs,
                                toEpochMs = route.toEpochMs,
                                onlyWithText = route.onlyWithText,
                                specialFilter = specialFilter,
                                albumFilter = albumFilter,
                                albumSort = albumSort,
                                locationKey = route.locationKey,
                                personIds = parsedPersonIds
                            ),
                            container = container,
                            initialTappedItem = initialTappedItem
                        )
                    )
                    // Per-entry active item ID (persists across Viewer -> Editor -> Viewer and never
                    // collides across nested Viewer instances in the back stack!)
                    val entryActiveItemId by backStackEntry.savedStateHandle
                        .getStateFlow(KEY_LAST_VIEWED_ITEM_ID, route.initialItemId)
                        .collectAsStateWithLifecycle()
                    val targetPhotoKey = "media_${entryActiveItemId.ifBlank { route.initialItemId }}"

                    HyperOsRectMorphFrame(
                        entryId = backStackEntry.id,
                        targetKey = targetPhotoKey,
                        parentScopeId = parentScopeId,
                        targetCornerRadius = 0.dp,
                        verticalCropBias = 0.5f,
                        backdropMaxAlpha = 1f,
                        fallbackToLastBounds = false,
                        maxShadowElevation = 0.dp,
                        midFlightCornerBump = 8.dp,
                        hideSourceWhileMorphing = true,
                        useAlbumCoverCrossfade = false,
                        previewMinScale = 0.78f,
                        previewCornerRadius = 18.dp,
                        previewBackdropDrop = 0.85f,
                        previewFollowFinger = 0.55f,
                        sourceRectProvider = { originTracker.viewerContentRectProvider?.invoke() },
                        sourceCornerPxProvider = { originTracker.viewerCornerRadiusPxProvider?.invoke() ?: 0f },
                        backdropAlphaProvider = { originTracker.viewerBackdropAlphaProvider?.invoke() ?: 1f }
                    ) { isRectMorphing ->
                        ViewerScreen(
                            viewModel = viewerViewModel,
                            animatedVisibilityScope = this@composable,
                            initialItemId = route.initialItemId,
                            isRectMorphing = isRectMorphing,
                            onActiveItemChanged = { activeId ->
                                backStackEntry.savedStateHandle[KEY_LAST_VIEWED_ITEM_ID] = activeId
                                writeToParentSavedState(parentScopeId, KEY_LAST_VIEWED_ITEM_ID, activeId)
                            },
                            onOpenEditor = { itemId, sourceUri, displayName, isLocal ->
                                navController.navigate(
                                    EditorRoute(
                                        itemId = itemId,
                                        sourceUri = sourceUri,
                                        displayName = displayName,
                                        isLocal = isLocal,
                                        isLocked = isAlbumLocked(route.folderId) || sourceUri.startsWith("file://")
                                    )
                                )
                            },
                            onOpenPerson = { pid ->
                                navController.navigate(PersonDetailRoute(pid))
                            },
                            onSearchTag = { tag ->
                                navController.navigate(SearchRoute(initialQuery = tag))
                            },
                            onFindSimilar = { itemId ->
                                navController.navigate(SearchRoute(similarToItemId = itemId))
                            },
                            onDismiss = { safePopBackStack() }
                        )
                    }
                }

                composable<EditorRoute> { backStackEntry ->
                    val route = backStackEntry.toRoute<EditorRoute>()
                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        PhotoEditorScreen(
                            itemId = route.itemId,
                            sourceUri = route.sourceUri,
                            displayName = route.displayName,
                            isLocal = route.isLocal,
                            onSavedAndClose = { msg ->
                                Toast.makeText(activityContext, msg, Toast.LENGTH_SHORT).show()
                                safePopBackStack()
                            },
                            onDismiss = { safePopBackStack() },
                            isLocked = route.isLocked
                        )
                    }
                }

                composable<CompareRoute> { backStackEntry ->
                    val route = backStackEntry.toRoute<CompareRoute>()
                    val ids = remember(route.itemIdsCsv) {
                        route.itemIdsCsv.split(",").filter { it.isNotBlank() }
                    }
                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        CompareScreen(
                            itemIds = ids,
                            onNavigateBack = { safePopBackStack() }
                        )
                    }
                }

                composable<SettingsRoute> { backStackEntry ->
                    val settingsViewModel: SettingsViewModel = viewModel(
                        factory = SettingsViewModel.Factory(
                            appContext = appContext,
                            container = container
                        )
                    )
                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        SettingsScreen(
                            viewModel = settingsViewModel,
                            onNavigateBack = { safePopBackStack() }
                        )
                    }
                }
            }

            // Predictive back gestures go straight to the NavHost so every page (including the photo /
            // album morph routes) tracks the thumb live. Only while a transition is already running do
            // we intercept back presses and queue them, so back-to-back closes (photo -> album) play
            // both animations cleanly one after the other instead of cutting the first one short.
            // Never intercept while a gesture is being held (the NavHost owns it) or when the
            // transition is stuck (the press must go through so back can never "break").
            BackHandler(
                enabled = transitionInFlight && !navTransitionStuck && !originTracker.backGestureActive
            ) {
                safePopBackStack()
            }

            if (!externalViewUri.isNullOrBlank()) {
                ExternalMediaViewerOverlay(
                    uriString = externalViewUri,
                    mimeType = externalViewMime ?: "image/*",
                    onOpenEditor = { uri, name ->
                        onConsumedExternalView()
                        navController.navigate(
                            EditorRoute(
                                itemId = "ext_${uri.hashCode()}",
                                sourceUri = uri,
                                displayName = name,
                                isLocal = true
                            )
                        )
                    },
                    onDismiss = onConsumedExternalView
                )
            }
        }
    }
}
