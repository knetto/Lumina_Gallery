package com.luminagallery.drive.ui.navigation

import android.os.SystemClock
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.slideOutVertically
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
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.TransformOrigin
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
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.LocalGalleryImageLoader
import com.luminagallery.drive.data.repository.VideoFormatSupport
import com.luminagallery.drive.data.local.LocalMediaRepository
import com.luminagallery.drive.domain.model.AlbumMediaFilter
import com.luminagallery.drive.domain.model.AlbumMediaSort
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.domain.model.SpecialGalleryFilter
import com.luminagallery.drive.ui.components.AlbumTransitionOriginTracker
import com.luminagallery.drive.ui.components.BackNavigationGuard
import com.luminagallery.drive.ui.components.BiometricLockHelper
import com.luminagallery.drive.ui.components.HyperOsRectMorphFrame
import com.luminagallery.drive.ui.components.HyperOsTransitionFrame
import com.luminagallery.drive.ui.components.LocalAlbumTransitionOrigin
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.PopTransitionMode
import com.luminagallery.drive.ui.components.findActivity
import com.luminagallery.drive.ui.components.prefetchAlbumThumbnails
import com.luminagallery.drive.ui.components.prefetchCollectionChildCovers
import com.luminagallery.drive.ui.components.prefetchDriveAlbumCovers
import com.luminagallery.drive.ui.components.prefetchPersonAvatars
import com.luminagallery.drive.ui.screens.cleanout.CleanOutScreen
import com.luminagallery.drive.ui.screens.cleanout.CleanOutViewModel
import com.luminagallery.drive.ui.screens.collection.CollectionScreen
import com.luminagallery.drive.ui.screens.collection.CollectionViewModel
import com.luminagallery.drive.ui.screens.compare.CompareScreen
import com.luminagallery.drive.ui.screens.editor.PhotoEditorScreen
import com.luminagallery.drive.ui.screens.editor.VideoEditorScreen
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
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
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
    val isLocked: Boolean = false,
    val isVideo: Boolean = false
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
 * If the NavHost still reports more than one visible entry this long after the last change,
 * the transition is considered settled/stuck so back navigation can never be stalled.
 */
private const val NAV_TRANSITION_STUCK_TIMEOUT_MS = 450L

private fun NavDestination.isMorphRoute(parentDestination: NavDestination? = null): Boolean =
    hasRoute<ViewerRoute>() ||
        hasRoute<FolderRoute>() ||
        hasRoute<CollectionRoute>() ||
        (hasRoute<PersonDetailRoute>() && (
            parentDestination == null ||
                parentDestination.hasRoute<PeopleRoute>() ||
                parentDestination.hasRoute<SearchRoute>()
            ))

/** Routes that bloom cleanly in place over their parent instead of pushing sideways. */
private fun NavDestination.isInPlaceBloomRoute(): Boolean =
    hasRoute<EditorRoute>() || hasRoute<CompareRoute>() || hasRoute<SearchRoute>()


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

internal fun isNavigationSourceRouteActive(
    currentBackStackEntryId: String?,
    sourceEntryId: String
): Boolean = currentBackStackEntryId == sourceEntryId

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
    val navScope = rememberCoroutineScope()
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

    // Instant, queue-free back navigation guard:
    // Every deliberate back swipe or back button tap pops immediately (0 ms wait, zero hidden
    // pending-pop queue that could fire multiple delayed pops in a burst!), while blocking
    // accidental duplicate taps on a screen that is already mid-exit.
    val visibleEntries by navController.visibleEntries.collectAsStateWithLifecycle()
    val currentBackStack by navController.currentBackStack.collectAsStateWithLifecycle()
    val backNavGuard = remember { BackNavigationGuard() }
    var backDebounceActive by remember { mutableStateOf(false) }

    // Watchdog so a stalled NavHost transition can never keep any back debounce active.
    val transitionInFlight = visibleEntries.size > 1
    var navTransitionStuck by remember { mutableStateOf(false) }
    LaunchedEffect(transitionInFlight, visibleEntries.lastOrNull()?.id) {
        navTransitionStuck = false
        if (transitionInFlight) {
            delay(NAV_TRANSITION_STUCK_TIMEOUT_MS)
            navTransitionStuck = true
        }
    }

    // Track real stack pops (including system edge-back gestures handled directly by NavHost)
    // and enforce only a brief 140 ms accidental-bounce guard so normal back presses are instant.
    var lastStackSize by remember { mutableIntStateOf(currentBackStack.size) }
    var lastTopEntryId by remember { mutableStateOf(currentBackStack.lastOrNull()?.id) }
    LaunchedEffect(currentBackStack.size, currentBackStack.lastOrNull()?.id) {
        val newSize = currentBackStack.size
        val newTop = currentBackStack.lastOrNull()?.id
        val popped = newSize < lastStackSize
        val poppedId = lastTopEntryId
        lastStackSize = newSize
        lastTopEntryId = newTop
        if (popped) {
            backNavGuard.recordExternalPop(poppedId, SystemClock.uptimeMillis())
            backDebounceActive = true
            delay(140L)
            backDebounceActive = false
        }
    }

    fun safePopBackStack(expectedEntryId: String? = null) {
        val currentId = navController.currentBackStackEntry?.id
        val hasPrevious = navController.previousBackStackEntry != null
        val now = SystemClock.uptimeMillis()
        if (!backNavGuard.tryPop(currentId, hasPrevious, now, expectedEntryId)) return
        originTracker.onBackGesture(active = false, swipeEdge = 0)
        navController.popBackStack()
    }

    fun runIfRouteActive(entryId: String, action: () -> Unit) {
        if (isNavigationSourceRouteActive(navController.currentBackStackEntry?.id, entryId)) {
            action()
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
                    backDebounceActive = false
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
        backDebounceActive = false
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
        backDebounceActive = false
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
            backDebounceActive = false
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

    fun prewarmCollectionAndNavigate(collectionId: String, collectionName: String) {
        backDebounceActive = false
        val prefs = container.preferencesManager.latestPreferences
        val highRes = container.networkMonitor.networkState.value.isUnmeteredWifi || !prefs.wifiOnlyHighRes
        val cachedChildren = container.albumOrganizationRepository.getCachedGridItems(collectionId)
        if (cachedChildren.isNotEmpty()) {
            prefetchCollectionChildCovers(
                context = appContext,
                imageLoader = imageLoader,
                items = cachedChildren,
                isUnmeteredWifi = highRes,
                maxCovers = 16
            )
        }
        navController.navigate(CollectionRoute(collectionId, collectionName))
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
                    val toInPlaceBloom = targetState.destination.isInPlaceBloomRoute()
                    originTracker.notePush(dimBackground = !toMorphRoute && !toInPlaceBloom)
                    when {
                        toMorphRoute -> {
                            // Grid / album / people list stays perfectly still while the tapped card blooms open
                            // (exact HyperOS behaviour, keeps the recorded tile rects valid for the return trip).
                            holdStillExit(OneUiMotion.MORPH_OPEN_HOLD_MS)
                        }
                        toInPlaceBloom -> {
                            holdStillExit(250)
                        }
                        else -> {
                            // Underlying page recedes smoothly in 3D depth with a soft scrim & parallax drift
                            slideOutHorizontally(pageSlideSpec()) { -it / 4 }
                        }
                    }
                },
                popEnterTransition = {
                    // Never run card-morph on a screen returning from background as a child route pops above it
                    originTracker.setMorphEnabled(targetState.id, false)
                    originTracker.setPredictivePopEntry(targetState.id, false)
                    val fromMorphRoute = initialState.destination.isMorphRoute(parentDestination = targetState.destination)
                    val fromInPlaceBloom = initialState.destination.isInPlaceBloomRoute()
                    originTracker.notePop(
                        dimBackground = !fromMorphRoute && !fromInPlaceBloom,
                        mode = if (fromMorphRoute) PopTransitionMode.MORPH else PopTransitionMode.SLIDE_BUTTON
                    )
                    if (fromMorphRoute || fromInPlaceBloom) {
                        // Parent stays rock-solid while morphing tile or in-place modal returns cleanly
                        EnterTransition.None
                    } else {
                        slideInHorizontally(pageSlideSpec()) { -it / 4 }
                    }
                },
                popExitTransition = {
                    originTracker.setPredictivePopEntry(initialState.id, false)
                    slideOutHorizontally(pageSlideSpec()) { it }
                },
                predictivePopEnterTransition = {
                    // Keep the page completely steady while the Android side `<` back arrow is pulled
                    // (never inject DefaultNavTransitions.fadeIn() or shift the page under the arrow).
                    originTracker.setMorphEnabled(targetState.id, false)
                    originTracker.setPredictivePopEntry(targetState.id, false)
                    val fromMorphRoute = initialState.destination.isMorphRoute(parentDestination = targetState.destination)
                    originTracker.notePop(
                        dimBackground = !fromMorphRoute,
                        mode = if (fromMorphRoute) PopTransitionMode.MORPH else PopTransitionMode.SLIDE_BUTTON
                    )
                    EnterTransition.None
                },
                predictivePopExitTransition = {
                    // Keep the current page rock-solid still while pulling the Android `<` back arrow
                    // (never inject DefaultNavTransitions.scaleOut(0.7f) or drag/shrink the page).
                    val isMorphExit = initialState.destination.isMorphRoute(parentDestination = targetState.destination)
                    originTracker.setMorphEnabled(initialState.id, isMorphExit)
                    originTracker.setPredictivePopEntry(initialState.id, false)
                    originTracker.notePop(
                        dimBackground = !isMorphExit,
                        mode = if (isMorphExit) PopTransitionMode.MORPH else PopTransitionMode.SLIDE_BUTTON
                    )
                    holdStillExit(if (isMorphExit) OneUiMotion.MORPH_CLOSE_HOLD_MS else OneUiMotion.PAGE_SLIDE_MS)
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
                                runIfRouteActive(backStackEntry.id) {
                                    prewarmFolderAndNavigate(folderId, folderName)
                                }
                            },
                            onOpenCollection = { collectionId, collectionName ->
                                runIfRouteActive(backStackEntry.id) {
                                    prewarmCollectionAndNavigate(collectionId, collectionName)
                                }
                            },
                            onOpenPictureViewer = { itemId ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(
                                        ViewerRoute(
                                            folderId = LocalMediaRepository.LOCAL_BUCKET_ALL,
                                            initialItemId = itemId
                                        )
                                    )
                                }
                            },
                            onOpenSearch = {
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(SearchRoute())
                                }
                            },
                            onOpenSettings = {
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(SettingsRoute)
                                }
                            },
                            onOpenSpecialFilter = { filter ->
                                runIfRouteActive(backStackEntry.id) {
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
                                }
                            },
                            onOpenLocations = {
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(LocationsRoute)
                                }
                            },
                            onOpenPeople = {
                                runIfRouteActive(backStackEntry.id) {
                                    val crops = container.smartRecognitionManager.getCachedPersons()
                                        .asSequence()
                                        .filterNot { it.isHidden }
                                        .mapNotNull { it.coverCropPath?.takeIf(String::isNotBlank) }
                                        .take(24)
                                        .toList()
                                    prefetchPersonAvatars(appContext, imageLoader, crops, maxAvatars = 24)
                                    navController.navigate(PeopleRoute)
                                }
                            },
                            onOpenCleanOut = {
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(CleanOutRoute)
                                }
                            },
                            onOpenCompare = { ids ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(CompareRoute(ids.joinToString(",")))
                                }
                            },
                            onOpenStoryMediaItem = { mediaItem ->
                                runIfRouteActive(backStackEntry.id) {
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
                                }
                            },
                            onOpenPhotoEditor = { mediaItem ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(
                                        EditorRoute(
                                            itemId = mediaItem.id,
                                            sourceUri = mediaItem.localContentUri.orEmpty(),
                                            displayName = mediaItem.name,
                                            isLocal = mediaItem.isLocal
                                        )
                                    )
                                }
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
                            onNavigateBack = { safePopBackStack(backStackEntry.id) },
                            onOpenViewer = { activeFilter, itemId ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(
                                        ViewerRoute(
                                            folderId = "",
                                            initialItemId = itemId,
                                            specialFilterName = activeFilter.name
                                        )
                                    )
                                }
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
                            onNavigateBack = { safePopBackStack(backStackEntry.id) },
                            onOpenPhoto = { item, locKey ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(
                                        ViewerRoute(
                                            folderId = LocalMediaRepository.LOCAL_BUCKET_ALL,
                                            initialItemId = item.id,
                                            locationKey = locKey
                                        )
                                    )
                                }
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
                            onNavigateBack = { safePopBackStack(backStackEntry.id) },
                            onOpenPerson = { personId ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(PersonDetailRoute(personId))
                                    navScope.launch(Dispatchers.Default) {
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
                                    }
                                }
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
                        if (useMorph) holdStillExit(OneUiMotion.MORPH_CLOSE_HOLD_MS) else slideOutHorizontally(pageSlideSpec()) { it }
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
                        backdropMaxAlpha = 0.78f,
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
                            onNavigateBack = { safePopBackStack(backStackEntry.id) },
                            onOpenViewer = { pids, itemId ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(
                                        ViewerRoute(
                                            folderId = "",
                                            initialItemId = itemId,
                                            personId = pids.joinToString(",")
                                        )
                                    )
                                }
                            },
                            onOpenPerson = { targetPid ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(PersonDetailRoute(targetPid))
                                }
                            },
                            onOpenCompare = { ids ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(CompareRoute(ids.joinToString(",")))
                                }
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
                            onNavigateBack = { safePopBackStack(backStackEntry.id) },
                            onOpenPreview = { item ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(
                                        ViewerRoute(
                                            folderId = LocalMediaRepository.LOCAL_BUCKET_ALL,
                                            initialItemId = item.id
                                        )
                                    )
                                }
                            },
                            onOpenCompare = { ids ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(CompareRoute(ids.joinToString(",")))
                                }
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
                        holdStillExit(OneUiMotion.MORPH_CLOSE_HOLD_MS)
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
                        backdropMaxAlpha = 0.36f,
                        fallbackToLastBounds = false,
                        midFlightCornerBump = 0.dp,
                        hideSourceWhileMorphing = true,
                        useAlbumCoverCrossfade = true,
                        previewMinScale = 0.84f
                    ) {
                        CollectionScreen(
                            viewModel = collectionViewModel,
                            lastViewedAlbumId = lastViewedAlbumId,
                            onConsumedLastViewedAlbumId = { backStackEntry.clearLastViewedAlbumId() },
                            onNavigateBack = { safePopBackStack(backStackEntry.id) },
                            onNavigateHome = {
                                runIfRouteActive(backStackEntry.id) {
                                    navController.popBackStack(route = HomeRoute, inclusive = false)
                                }
                            },
                            onOpenAlbum = { folderId, folderName ->
                                runIfRouteActive(backStackEntry.id) {
                                    prewarmFolderAndNavigate(folderId, folderName)
                                }
                            },
                            onOpenSubCollection = { subId, subName ->
                                runIfRouteActive(backStackEntry.id) {
                                    prewarmCollectionAndNavigate(subId, subName)
                                }
                            },
                            onOpenBreadcrumbCollection = { ancestorId, ancestorName ->
                                runIfRouteActive(backStackEntry.id) {
                                    val popped = navController.popBackStack(
                                        route = CollectionRoute(ancestorId, ancestorName),
                                        inclusive = false
                                    )
                                    if (!popped) {
                                        navController.navigate(CollectionRoute(ancestorId, ancestorName))
                                    }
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
                        holdStillExit(OneUiMotion.MORPH_CLOSE_HOLD_MS)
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
                        backdropMaxAlpha = 0.36f,
                        fallbackToLastBounds = false,
                        midFlightCornerBump = 0.dp,
                        hideSourceWhileMorphing = true,
                        useAlbumCoverCrossfade = true,
                        previewMinScale = 0.84f
                    ) {
                        FolderScreen(
                            viewModel = folderViewModel,
                            lastViewedItemId = lastViewedItemId,
                            onConsumedLastViewedItemId = { backStackEntry.clearLastViewedItemId() },
                            onNavigateBack = { safePopBackStack(backStackEntry.id) },
                            onNavigateHome = {
                                runIfRouteActive(backStackEntry.id) {
                                    navController.popBackStack(route = HomeRoute, inclusive = false)
                                }
                            },
                            onOpenSubfolder = { subId, subName ->
                                runIfRouteActive(backStackEntry.id) {
                                    prewarmFolderAndNavigate(subId, subName)
                                }
                            },
                            onOpenBreadcrumb = { ancestorId, ancestorName ->
                                runIfRouteActive(backStackEntry.id) {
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
                                }
                            },
                            onOpenViewer = { folderId, itemId, isFlattened, filter, sort ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(
                                        ViewerRoute(
                                            folderId = folderId,
                                            initialItemId = itemId,
                                            isFlattened = isFlattened,
                                            albumFilterName = filter.name,
                                            albumSortName = sort.name
                                        )
                                    )
                                }
                            },
                            onOpenSearch = {
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(SearchRoute())
                                }
                            },
                            onOpenCompare = { ids ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(CompareRoute(ids.joinToString(",")))
                                }
                            }
                        )
                    }
                }

                // Top-anchored Apple / HyperOS fluid bloom for Search (anchored to the top search bar)
                composable<SearchRoute>(
                    enterTransition = {
                        originTracker.setMorphEnabled(targetState.id, false)
                        originTracker.setPredictivePopEntry(targetState.id, false)
                        scaleIn(
                            animationSpec = tween(240, easing = OneUiMotion.FluidEasing),
                            initialScale = 0.965f,
                            transformOrigin = TransformOrigin(0.5f, 0.08f)
                        ) + slideInVertically(
                            animationSpec = tween(240, easing = OneUiMotion.FluidEasing)
                        ) { -it / 24 } + fadeIn(tween(180, easing = OneUiMotion.FluidEasing))
                    },
                    exitTransition = null,
                    popEnterTransition = null,
                    popExitTransition = {
                        originTracker.setPredictivePopEntry(initialState.id, false)
                        scaleOut(
                            animationSpec = tween(190, easing = OneUiMotion.FluidEasing),
                            targetScale = 0.965f,
                            transformOrigin = TransformOrigin(0.5f, 0.08f)
                        ) + slideOutVertically(
                            animationSpec = tween(190, easing = OneUiMotion.FluidEasing)
                        ) { -it / 28 } + fadeOut(tween(150))
                    }
                ) { backStackEntry ->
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
                            onNavigateBack = { safePopBackStack(backStackEntry.id) },
                            onOpenPeople = {
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(PeopleRoute)
                                }
                            },
                            onOpenPersonDetail = { personId ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(PersonDetailRoute(personId))
                                }
                            },
                            onOpenViewer = { itemId, query, mediaType, fromMs, toMs, onlyWithText, personIdsCsv ->
                                runIfRouteActive(backStackEntry.id) {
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
                                }
                            },
                            onOpenCompare = { ids ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(CompareRoute(ids.joinToString(",")))
                                }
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
                        // Viewer -> Editor / Search: stay rock-solid in place; PersonDetail: depth push
                        originTracker.setMorphEnabled(initialState.id, false)
                        originTracker.setPredictivePopEntry(initialState.id, false)
                        val toInPlaceBloom = targetState.destination.isInPlaceBloomRoute()
                        originTracker.notePush(dimBackground = !toInPlaceBloom)
                        if (toInPlaceBloom) {
                            holdStillExit(250)
                        } else {
                            slideOutHorizontally(pageSlideSpec()) { -it / 4 }
                        }
                    },
                    popEnterTransition = {
                        originTracker.setMorphEnabled(targetState.id, false)
                        originTracker.setPredictivePopEntry(targetState.id, false)
                        val fromInPlaceBloom = initialState.destination.isInPlaceBloomRoute()
                        originTracker.notePop(
                            dimBackground = !fromInPlaceBloom,
                            mode = PopTransitionMode.SLIDE_BUTTON
                        )
                        if (fromInPlaceBloom) {
                            EnterTransition.None
                        } else {
                            slideInHorizontally(pageSlideSpec()) { -it / 4 }
                        }
                    },
                    popExitTransition = {
                        originTracker.setMorphEnabled(initialState.id, true)
                        originTracker.setPredictivePopEntry(initialState.id, false)
                        holdStillExit(OneUiMotion.MORPH_CLOSE_HOLD_MS)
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
                            onOpenEditor = { itemId, sourceUri, displayName, isLocal, isVideo ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(
                                        EditorRoute(
                                            itemId = itemId,
                                            sourceUri = sourceUri,
                                            displayName = displayName,
                                            isLocal = isLocal,
                                            isLocked = isAlbumLocked(route.folderId) || sourceUri.startsWith("file://"),
                                            isVideo = isVideo
                                        )
                                    )
                                }
                            },
                            onOpenPerson = { pid ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(PersonDetailRoute(pid))
                                }
                            },
                            onSearchTag = { tag ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(SearchRoute(initialQuery = tag))
                                }
                            },
                            onFindSimilar = { itemId ->
                                runIfRouteActive(backStackEntry.id) {
                                    navController.navigate(SearchRoute(similarToItemId = itemId))
                                }
                            },
                            onDismiss = { safePopBackStack(backStackEntry.id) }
                        )
                    }
                }

                // Apple Photos / HyperOS in-place darkroom bloom for Photo Editor
                composable<EditorRoute>(
                    enterTransition = {
                        originTracker.setMorphEnabled(targetState.id, false)
                        originTracker.setPredictivePopEntry(targetState.id, false)
                        scaleIn(
                            animationSpec = tween(250, easing = OneUiMotion.FluidEasing),
                            initialScale = 0.948f
                        ) + fadeIn(tween(200, easing = OneUiMotion.FluidEasing))
                    },
                    popExitTransition = {
                        originTracker.setPredictivePopEntry(initialState.id, false)
                        scaleOut(
                            animationSpec = tween(210, easing = OneUiMotion.FluidEasing),
                            targetScale = 0.948f
                        ) + fadeOut(tween(170))
                    }
                ) { backStackEntry ->
                    val route = backStackEntry.toRoute<EditorRoute>()
                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        val saved: (String) -> Unit = { msg ->
                            Toast.makeText(activityContext, msg, Toast.LENGTH_SHORT).show()
                            safePopBackStack(backStackEntry.id)
                        }
                        val leave = { safePopBackStack(backStackEntry.id); Unit }
                        if (route.isVideo) {
                            VideoEditorScreen(
                                route.itemId, route.sourceUri, route.displayName, route.isLocal, saved, leave, route.isLocked
                            )
                        } else {
                            PhotoEditorScreen(
                                route.itemId, route.sourceUri, route.displayName, route.isLocal, saved, leave, route.isLocked
                            )
                        }
                    }
                }

                // Crisp darkroom zoom-bloom for Side-by-Side Photo Compare
                composable<CompareRoute>(
                    enterTransition = {
                        originTracker.setMorphEnabled(targetState.id, false)
                        originTracker.setPredictivePopEntry(targetState.id, false)
                        scaleIn(
                            animationSpec = tween(250, easing = OneUiMotion.FluidEasing),
                            initialScale = 0.935f
                        ) + fadeIn(tween(190, easing = OneUiMotion.FluidEasing))
                    },
                    popExitTransition = {
                        originTracker.setPredictivePopEntry(initialState.id, false)
                        scaleOut(
                            animationSpec = tween(200, easing = OneUiMotion.FluidEasing),
                            targetScale = 0.935f
                        ) + fadeOut(tween(160))
                    }
                ) { backStackEntry ->
                    val route = backStackEntry.toRoute<CompareRoute>()
                    val ids = remember(route.itemIdsCsv) {
                        route.itemIdsCsv.split(",").filter { it.isNotBlank() }
                    }
                    HyperOsTransitionFrame(entryId = backStackEntry.id) {
                        CompareScreen(
                            itemIds = ids,
                            onNavigateBack = { safePopBackStack(backStackEntry.id) }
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
                            onNavigateBack = { safePopBackStack(backStackEntry.id) }
                        )
                    }
                }
            }

            // Only absorb accidental sub-140 ms duplicate bounces immediately after a route pops.
            // Normal back gestures go straight to NavHost with 0 ms delay and zero queued pops,
            // and any stalled transition automatically bypasses this guard via !navTransitionStuck.
            BackHandler(
                enabled = backDebounceActive && transitionInFlight && !navTransitionStuck && !originTracker.backGestureActive
            ) {
                // Intentionally ignore accidental sub-140 ms double-bounce without queueing extra pops.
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
                                isLocal = true,
                                isVideo = VideoFormatSupport.isVideoFile(name, externalViewMime) || VideoFormatSupport.isVideoFile(uri, externalViewMime)
                            )
                        )
                    },
                    onDismiss = onConsumedExternalView
                )
            }
        }
    }
}
