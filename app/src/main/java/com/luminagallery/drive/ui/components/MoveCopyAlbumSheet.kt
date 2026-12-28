package com.luminagallery.drive.ui.components

import android.app.Activity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.CreateNewFolder
import androidx.compose.material.icons.rounded.Folder
import androidx.compose.material.icons.rounded.FolderCopy
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.data.local.entity.AlbumCollectionEntity
import com.luminagallery.drive.domain.model.AlbumGridItem
import com.luminagallery.drive.domain.model.BreadcrumbItem
import com.luminagallery.drive.domain.model.DriveFolder
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.SidebarAlbumNode
import kotlinx.coroutines.launch

internal sealed interface VisualPickerTile {
    val key: String

    data class CollectionTile(
        val entry: AlbumGridItem.CollectionEntry,
        val reachableAlbumCount: Int,
        val pathHint: String? = null
    ) : VisualPickerTile {
        override val key: String get() = "col_${entry.id}"
    }

    data class LocalAlbumTile(
        val folder: DriveFolder,
        val isCurrentSource: Boolean,
        val pathHint: String? = null
    ) : VisualPickerTile {
        override val key: String get() = "alb_${folder.id}"
    }
}

internal data class LocalMediaPickerLevel(
    val currentCollectionId: String?,
    val breadcrumbs: List<BreadcrumbItem>,
    val tiles: List<VisualPickerTile>,
    val isSearchActive: Boolean
)

internal data class CollectionTargetOption(
    val entry: AlbumGridItem.CollectionEntry,
    val isBlocked: Boolean,
    val hasOpenableChildren: Boolean,
    val pathHint: String? = null
)

internal data class CollectionMovePickerLevel(
    val currentCollectionId: String?,
    val currentFolderName: String,
    val breadcrumbs: List<BreadcrumbItem>,
    val collections: List<CollectionTargetOption>,
    val contextAlbums: List<AlbumGridItem.AlbumEntry>,
    val canConfirmCurrentFolder: Boolean,
    val isSearchActive: Boolean
)

/**
 * Pure-Kotlin tree navigation, filtering, cycle-guard, and search logic powering both the
 * Samsung Gallery–style visual media Move/Copy picker and visual folder Move-to-collection picker.
 */
internal object VisualAlbumPickerMath {

    fun computeBlockedCollectionIds(
        allCollections: List<AlbumCollectionEntity>,
        movingItemIds: Set<String>
    ): Set<String> {
        if (movingItemIds.isEmpty()) return emptySet()
        val childrenByParent = allCollections.groupBy { it.parentCollectionId }
        val blocked = LinkedHashSet<String>(movingItemIds)
        val queue = ArrayDeque(movingItemIds)
        while (queue.isNotEmpty()) {
            val current = queue.removeFirst()
            for (child in childrenByParent[current].orEmpty()) {
                if (blocked.add(child.id)) {
                    queue.addLast(child.id)
                }
            }
        }
        return blocked
    }

    fun resolveNodePath(
        tree: List<SidebarAlbumNode>,
        targetCollectionId: String?
    ): Pair<List<BreadcrumbItem>, List<SidebarAlbumNode>> {
        if (targetCollectionId == null) return emptyList<BreadcrumbItem>() to tree
        val visited = HashSet<String>()
        fun dfs(
            nodes: List<SidebarAlbumNode>,
            trail: List<BreadcrumbItem>
        ): Pair<List<BreadcrumbItem>, List<SidebarAlbumNode>>? {
            for (node in nodes) {
                val col = node.gridItem as? AlbumGridItem.CollectionEntry ?: continue
                if (!visited.add(col.id)) continue
                val nextTrail = trail + BreadcrumbItem(col.id, col.name)
                if (col.id == targetCollectionId) {
                    return nextTrail to node.children
                }
                val found = dfs(node.children, nextTrail)
                if (found != null) return found
            }
            return null
        }
        return dfs(tree, emptyList()) ?: (emptyList<BreadcrumbItem>() to tree)
    }

    fun findParentCollectionId(
        tree: List<SidebarAlbumNode>,
        itemId: String
    ): String? {
        val visited = HashSet<String>()
        fun dfs(nodes: List<SidebarAlbumNode>, parentId: String?): Pair<Boolean, String?>? {
            for (node in nodes) {
                if (node.gridItem.itemId == itemId) {
                    return true to parentId
                }
                val col = node.gridItem as? AlbumGridItem.CollectionEntry ?: continue
                if (!visited.add(col.id)) continue
                val found = dfs(node.children, col.id)
                visited.remove(col.id)
                if (found != null) return found
            }
            return null
        }
        return dfs(tree, null)?.second
    }

    fun findCollectionEntry(
        tree: List<SidebarAlbumNode>,
        collectionId: String?
    ): AlbumGridItem.CollectionEntry? {
        if (collectionId == null) return null
        val visited = HashSet<String>()
        fun dfs(nodes: List<SidebarAlbumNode>): AlbumGridItem.CollectionEntry? {
            for (node in nodes) {
                val col = node.gridItem as? AlbumGridItem.CollectionEntry ?: continue
                if (!visited.add(col.id)) continue
                if (col.id == collectionId) return col
                dfs(node.children)?.let { return it }
            }
            return null
        }
        return dfs(tree)
    }

    private fun countSelectableLocalAlbums(
        node: SidebarAlbumNode,
        excludeAlbumIds: Set<String>,
        visited: MutableSet<String>
    ): Int = when (val item = node.gridItem) {
        is AlbumGridItem.AlbumEntry -> {
            if (item.folder.isLocal && !item.folder.isLocked && item.folder.id !in excludeAlbumIds) 1 else 0
        }

        is AlbumGridItem.CollectionEntry -> {
            if (!visited.add(item.id)) {
                0
            } else {
                val total = node.children.sumOf { countSelectableLocalAlbums(it, excludeAlbumIds, visited) }
                visited.remove(item.id)
                total
            }
        }
    }

    fun buildLocalMediaPickerLevel(
        sidebarTree: List<SidebarAlbumNode>,
        fallbackLocalAlbums: List<DriveFolder>,
        currentCollectionId: String?,
        excludeAlbumIds: Set<String>,
        searchQuery: String
    ): LocalMediaPickerLevel {
        val effectiveTree = if (sidebarTree.isNotEmpty()) {
            sidebarTree
        } else {
            fallbackLocalAlbums.mapIndexed { idx, folder ->
                SidebarAlbumNode(
                    gridItem = AlbumGridItem.AlbumEntry(folder, idx),
                    children = emptyList()
                )
            }
        }

        val cleanQuery = searchQuery.trim()
        if (cleanQuery.isNotEmpty()) {
            val matches = ArrayList<VisualPickerTile.LocalAlbumTile>()
            val seenIds = HashSet<String>()
            val visitedCols = HashSet<String>()
            fun collect(nodes: List<SidebarAlbumNode>, parentTrail: List<String>) {
                for (node in nodes) {
                    when (val item = node.gridItem) {
                        is AlbumGridItem.AlbumEntry -> {
                            val folder = item.folder
                            if (folder.isLocal && !folder.isLocked && folder.id !in excludeAlbumIds && seenIds.add(folder.id)) {
                                val pathLabel = parentTrail.joinToString(" › ").takeIf { it.isNotBlank() }
                                if (folder.name.contains(cleanQuery, ignoreCase = true) ||
                                    (pathLabel != null && pathLabel.contains(cleanQuery, ignoreCase = true))
                                ) {
                                    matches.add(
                                        VisualPickerTile.LocalAlbumTile(
                                            folder = folder,
                                            isCurrentSource = false,
                                            pathHint = pathLabel
                                        )
                                    )
                                }
                            }
                        }

                        is AlbumGridItem.CollectionEntry -> {
                            if (visitedCols.add(item.id)) {
                                collect(node.children, parentTrail + item.name)
                                visitedCols.remove(item.id)
                            }
                        }
                    }
                }
            }
            collect(effectiveTree, emptyList())
            return LocalMediaPickerLevel(
                currentCollectionId = null,
                breadcrumbs = emptyList(),
                tiles = matches,
                isSearchActive = true
            )
        }

        val (breadcrumbs, childrenAtLevel) = resolveNodePath(effectiveTree, currentCollectionId)
        val resolvedCollectionId = if (breadcrumbs.isNotEmpty()) currentCollectionId else null
        val tiles = ArrayList<VisualPickerTile>(childrenAtLevel.size)
        for (node in childrenAtLevel) {
            when (val item = node.gridItem) {
                is AlbumGridItem.CollectionEntry -> {
                    val reachable = countSelectableLocalAlbums(node, excludeAlbumIds, HashSet())
                    if (reachable > 0) {
                        tiles.add(
                            VisualPickerTile.CollectionTile(
                                entry = item,
                                reachableAlbumCount = reachable
                            )
                        )
                    }
                }

                is AlbumGridItem.AlbumEntry -> {
                    val folder = item.folder
                    if (folder.isLocal && !folder.isLocked) {
                        tiles.add(
                            VisualPickerTile.LocalAlbumTile(
                                folder = folder,
                                isCurrentSource = folder.id in excludeAlbumIds
                            )
                        )
                    }
                }
            }
        }
        return LocalMediaPickerLevel(
            currentCollectionId = resolvedCollectionId,
            breadcrumbs = breadcrumbs,
            tiles = tiles,
            isSearchActive = false
        )
    }

    fun buildCollectionMovePickerLevel(
        sidebarTree: List<SidebarAlbumNode>,
        currentCollectionId: String?,
        currentParentCollectionId: String?,
        blockedCollectionIds: Set<String>,
        allowMoveToRoot: Boolean,
        searchQuery: String
    ): CollectionMovePickerLevel {
        val cleanQuery = searchQuery.trim()
        if (cleanQuery.isNotEmpty()) {
            val matches = ArrayList<CollectionTargetOption>()
            val visited = HashSet<String>()
            fun collect(nodes: List<SidebarAlbumNode>, parentTrail: List<String>) {
                for (node in nodes) {
                    val col = node.gridItem as? AlbumGridItem.CollectionEntry ?: continue
                    if (!visited.add(col.id)) continue
                    val blocked = col.id in blockedCollectionIds
                    val pathLabel = parentTrail.joinToString(" › ").takeIf { it.isNotBlank() }
                    if (!blocked && (
                            col.name.contains(cleanQuery, ignoreCase = true) ||
                                (pathLabel != null && pathLabel.contains(cleanQuery, ignoreCase = true))
                            )
                    ) {
                        matches.add(
                            CollectionTargetOption(
                                entry = col,
                                isBlocked = false,
                                hasOpenableChildren = node.children.isNotEmpty(),
                                pathHint = pathLabel
                            )
                        )
                    }
                    if (!blocked) {
                        collect(node.children, parentTrail + col.name)
                    }
                    visited.remove(col.id)
                }
            }
            collect(sidebarTree, emptyList())
            return CollectionMovePickerLevel(
                currentCollectionId = null,
                currentFolderName = "Albums",
                breadcrumbs = emptyList(),
                collections = matches,
                contextAlbums = emptyList(),
                canConfirmCurrentFolder = false,
                isSearchActive = true
            )
        }

        val (breadcrumbs, childrenAtLevel) = resolveNodePath(sidebarTree, currentCollectionId)
        val resolvedId = if (breadcrumbs.isNotEmpty()) currentCollectionId else null
        val collections = ArrayList<CollectionTargetOption>()
        val contextAlbums = ArrayList<AlbumGridItem.AlbumEntry>()

        for (node in childrenAtLevel) {
            when (val item = node.gridItem) {
                is AlbumGridItem.CollectionEntry -> {
                    val isBlocked = item.id in blockedCollectionIds
                    collections.add(
                        CollectionTargetOption(
                            entry = item,
                            isBlocked = isBlocked,
                            hasOpenableChildren = !isBlocked && node.children.isNotEmpty()
                        )
                    )
                }

                is AlbumGridItem.AlbumEntry -> {
                    contextAlbums.add(item)
                }
            }
        }

        val canConfirmHere = if (resolvedId == null) {
            allowMoveToRoot && currentParentCollectionId != null
        } else {
            resolvedId !in blockedCollectionIds && resolvedId != currentParentCollectionId
        }

        return CollectionMovePickerLevel(
            currentCollectionId = resolvedId,
            currentFolderName = breadcrumbs.lastOrNull()?.name ?: "Albums",
            breadcrumbs = breadcrumbs,
            collections = collections,
            contextAlbums = contextAlbums,
            canConfirmCurrentFolder = canConfirmHere,
            isSearchActive = false
        )
    }
}

/**
 * Samsung One UI Gallery–style visual picker for Moving or Copying on-device photos & videos
 * into any existing local album (browsing real cover thumbnails & nested 2×2 folders visually,
 * selecting a destination, and confirming) or creating a brand-new local album folder.
 * Handles Android 11+ `MediaStore.createWriteRequest` transparently for Move operations.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MoveCopyToAlbumSheet(
    items: List<MediaItem>,
    initialMoveMode: Boolean = false,
    excludeAlbumIds: Set<String> = emptySet(),
    headerTitle: String? = null,
    onDismiss: () -> Unit,
    onCompleted: (String) -> Unit
) {
    val container = LocalAppContainer.current
    val scope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    val localAlbums by container.localMediaRepository.observeLocalAlbums()
        .collectAsStateWithLifecycle(initialValue = emptyList())
    val sidebarTree by container.albumOrganizationRepository.observeSidebarTree()
        .collectAsStateWithLifecycle()
    val networkState by container.networkMonitor.networkState.collectAsStateWithLifecycle()
    val isUnmeteredWifi = networkState.isUnmeteredWifi
    val showCloudBadges = container.preferencesManager.latestPreferences.showCloudBadges

    val localItems = remember(items) { items.filter { it.isLocal } }
    var isMoveMode by remember { mutableStateOf(initialMoveMode) }
    var currentCollectionId by remember { mutableStateOf<String?>(null) }
    var navDirection by remember { mutableIntStateOf(1) }
    var selectedAlbum by remember { mutableStateOf<DriveFolder?>(null) }
    var isSearchOpen by remember { mutableStateOf(false) }
    var searchQuery by remember { mutableStateOf("") }
    var showCreateAlbumDialog by remember { mutableStateOf(false) }
    var isBusy by remember { mutableStateOf(false) }
    var pendingMoveTarget by remember { mutableStateOf<Triple<String, Boolean, String?>?>(null) }

    val level = remember(sidebarTree, localAlbums, currentCollectionId, excludeAlbumIds, searchQuery, isSearchOpen) {
        VisualAlbumPickerMath.buildLocalMediaPickerLevel(
            sidebarTree = sidebarTree,
            fallbackLocalAlbums = localAlbums,
            currentCollectionId = currentCollectionId,
            excludeAlbumIds = excludeAlbumIds,
            searchQuery = if (isSearchOpen) searchQuery else ""
        )
    }

    fun navigateToFolder(targetId: String?, forward: Boolean) {
        navDirection = if (forward) 1 else -1
        currentCollectionId = targetId
        selectedAlbum = null
    }

    fun stepUpOneLevel() {
        val parentId = level.breadcrumbs.dropLast(1).lastOrNull()?.id
        navigateToFolder(parentId, forward = false)
    }

    fun executeMoveNow(targetFolderName: String, inDcim: Boolean, targetRelPath: String?) {
        isBusy = true
        scope.launch {
            container.localFileOperationsManager.moveLocalItemsToAlbum(
                items = localItems,
                albumFolderName = targetFolderName,
                useDcimParent = inDcim,
                targetRelativePath = targetRelPath
            )
                .onSuccess { count ->
                    container.localMediaRepository.notifyPermissionChanged()
                    isBusy = false
                    onCompleted("Moved $count item(s) to $targetFolderName")
                }
                .onFailure { err ->
                    isBusy = false
                    onCompleted(err.localizedMessage ?: "Failed to move item(s)")
                }
        }
    }

    val writePermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartIntentSenderForResult()
    ) { result ->
        val target = pendingMoveTarget
        pendingMoveTarget = null
        if (result.resultCode == Activity.RESULT_OK && target != null && target.first.isNotBlank()) {
            executeMoveNow(target.first, target.second, target.third)
        } else {
            onCompleted("Move cancelled")
        }
    }

    fun commitToAlbum(
        targetFolderName: String,
        inDcim: Boolean,
        targetRelPath: String? = null
    ) {
        if (isBusy || localItems.isEmpty()) return
        val cleanName = targetFolderName.trim()
        if (cleanName.isEmpty()) return

        if (isMoveMode) {
            val sender = container.localFileOperationsManager.buildWritePermissionSender(localItems)
            if (sender != null) {
                pendingMoveTarget = Triple(cleanName, inDcim, targetRelPath)
                writePermissionLauncher.launch(IntentSenderRequest.Builder(sender).build())
            } else {
                executeMoveNow(cleanName, inDcim, targetRelPath)
            }
        } else {
            isBusy = true
            scope.launch {
                container.localFileOperationsManager.copyLocalItemsToAlbum(
                    items = localItems,
                    albumFolderName = cleanName,
                    useDcimParent = inDcim,
                    targetRelativePath = targetRelPath
                )
                    .onSuccess { count ->
                        container.localMediaRepository.notifyPermissionChanged()
                        isBusy = false
                        onCompleted("Copied $count item(s) to $cleanName")
                    }
                    .onFailure { err ->
                        isBusy = false
                        onCompleted(err.localizedMessage ?: "Failed to copy item(s)")
                    }
            }
        }
    }

    ModalBottomSheet(
        onDismissRequest = { if (!isBusy) onDismiss() },
        sheetState = sheetState,
        containerColor = MaterialTheme.colorScheme.surfaceContainer,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)
    ) {
        BackHandler(enabled = !isBusy && (isSearchOpen || level.currentCollectionId != null)) {
            if (isSearchOpen) {
                isSearchOpen = false
                searchQuery = ""
            } else if (level.currentCollectionId != null) {
                stepUpOneLevel()
            }
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .fillMaxHeight(0.86f)
                .navigationBarsPadding()
        ) {
            // Top header bar
            val resolvedTitle = if (headerTitle != null) {
                "${if (isMoveMode) "Move" else "Copy"} $headerTitle (${localItems.size})"
            } else {
                val noun = if (localItems.size == 1) "item" else "items"
                if (isMoveMode) "Move ${localItems.size} $noun" else "Copy ${localItems.size} $noun"
            }
            VisualPickerHeaderBar(
                title = resolvedTitle,
                subtitle = if (level.isSearchActive) {
                    "Showing matching albums across all folders"
                } else {
                    "Tap a folder to open · Tap an album to select"
                },
                showBackArrow = !level.isSearchActive && level.currentCollectionId != null,
                isSearchOpen = isSearchOpen,
                newButtonLabel = "New",
                isBusy = isBusy,
                onBackClick = ::stepUpOneLevel,
                onToggleSearch = {
                    isSearchOpen = !isSearchOpen
                    if (!isSearchOpen) searchQuery = ""
                },
                onNewClick = { showCreateAlbumDialog = true }
            )

            // Copy / Move pill toggle
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp, vertical = 6.dp)
                    .clip(RoundedCornerShape(50))
                    .background(MaterialTheme.colorScheme.surfaceContainerHigh)
                    .padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                listOf(false to "Copy to album", true to "Move to album").forEach { (move, label) ->
                    val selected = isMoveMode == move
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = if (selected) {
                            MaterialTheme.colorScheme.primary
                        } else {
                            MaterialTheme.colorScheme.surfaceContainerHigh
                        },
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(50))
                            .clickable(enabled = !isBusy) { isMoveMode = move }
                    ) {
                        Box(
                            modifier = Modifier.padding(vertical = 8.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = label,
                                fontSize = 13.sp,
                                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                                color = if (selected) {
                                    MaterialTheme.colorScheme.onPrimary
                                } else {
                                    MaterialTheme.colorScheme.onSurfaceVariant
                                }
                            )
                        }
                    }
                }
            }

            // Expandable Search bar
            AnimatedVisibility(
                visible = isSearchOpen,
                enter = expandVertically(tween(180)) + fadeIn(tween(150)),
                exit = shrinkVertically(tween(160)) + fadeOut(tween(120))
            ) {
                OutlinedTextField(
                    value = searchQuery,
                    onValueChange = { searchQuery = it },
                    placeholder = { Text("Search albums…") },
                    leadingIcon = { Icon(Icons.Rounded.Search, contentDescription = null) },
                    trailingIcon = if (searchQuery.isNotEmpty()) {
                        {
                            IconButton(onClick = { searchQuery = "" }) {
                                Icon(Icons.Rounded.Close, contentDescription = "Clear search")
                            }
                        }
                    } else null,
                    singleLine = true,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 20.dp, vertical = 6.dp)
                )
            }

            // Breadcrumbs when inside a nested folder
            if (!level.isSearchActive && level.breadcrumbs.isNotEmpty()) {
                VisualPickerBreadcrumbBar(
                    breadcrumbs = level.breadcrumbs,
                    onRootClick = { navigateToFolder(null, forward = false) },
                    onCrumbClick = { crumbId -> navigateToFolder(crumbId, forward = false) }
                )
            }

            // Visual 3-column Samsung Gallery Grid
            val transitionKey = if (level.isSearchActive) {
                "search"
            } else {
                "folder_${level.currentCollectionId ?: "root"}"
            }
            AnimatedContent(
                targetState = transitionKey,
                transitionSpec = {
                    val dir = navDirection
                    (slideInHorizontally(tween(220)) { width -> (width * 0.16f * dir).toInt() } + fadeIn(tween(180)))
                        .togetherWith(
                            slideOutHorizontally(tween(180)) { width -> (-width * 0.12f * dir).toInt() } + fadeOut(tween(140))
                        )
                },
                label = "moveCopyAlbumGridNav",
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
            ) { _ ->
                if (level.tiles.isEmpty()) {
                    VisualPickerEmptyState(
                        title = if (level.isSearchActive) "No matching albums" else "No destination albums here",
                        subtitle = if (level.isSearchActive) {
                            "Try a different search or create a new album above."
                        } else {
                            "Tap + New above to create a fresh album folder."
                        },
                        actionLabel = "Create new album",
                        onAction = { showCreateAlbumDialog = true }
                    )
                } else {
                    LazyVerticalGrid(
                        columns = GridCells.Fixed(3),
                        contentPadding = PaddingValues(horizontal = 20.dp, vertical = 12.dp),
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                        verticalArrangement = Arrangement.spacedBy(16.dp),
                        modifier = Modifier.fillMaxSize()
                    ) {
                        items(
                            items = level.tiles,
                            key = { it.key }
                        ) { tile ->
                            when (tile) {
                                is VisualPickerTile.CollectionTile -> {
                                    PickerCollectionGridCard(
                                        collection = tile.entry,
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        showCloudBadges = showCloudBadges,
                                        isSelected = false,
                                        isBlocked = false,
                                        badgeText = "${tile.reachableAlbumCount}",
                                        subtitleOverride = "${tile.reachableAlbumCount} ${if (tile.reachableAlbumCount == 1) "album" else "albums"}",
                                        showOpenPill = true,
                                        onCardClick = {
                                            if (!isBusy) {
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                navigateToFolder(tile.entry.id, forward = true)
                                            }
                                        },
                                        onOpenClick = {
                                            if (!isBusy) {
                                                navigateToFolder(tile.entry.id, forward = true)
                                            }
                                        }
                                    )
                                }

                                is VisualPickerTile.LocalAlbumTile -> {
                                    val isSelected = selectedAlbum?.id == tile.folder.id
                                    PickerAlbumGridCard(
                                        folder = tile.folder,
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        isSelected = isSelected,
                                        isDisabled = tile.isCurrentSource,
                                        disabledBadgeText = if (tile.isCurrentSource) "Current" else null,
                                        subtitleOverride = if (tile.pathHint != null) {
                                            "${tile.folder.mediaCount} · ${tile.pathHint}"
                                        } else {
                                            tile.folder.mediaCount.toString()
                                        },
                                        onClick = {
                                            if (!isBusy && !tile.isCurrentSource) {
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                selectedAlbum = if (isSelected) null else tile.folder
                                            }
                                        }
                                    )
                                }
                            }
                        }
                    }
                }
            }

            // Sticky Samsung One UI confirmation dock
            val chosen = selectedAlbum
            VisualPickerConfirmBar(
                previewContent = {
                    if (chosen != null) {
                        Box(
                            modifier = Modifier
                                .size(42.dp)
                                .clip(RoundedCornerShape(11.dp))
                        ) {
                            FolderCoverArtwork(
                                folder = chosen,
                                isUnmeteredWifi = isUnmeteredWifi,
                                showDriveBadge = false,
                                modifier = Modifier.size(42.dp)
                            )
                        }
                    } else {
                        Box(
                            modifier = Modifier
                                .size(42.dp)
                                .clip(RoundedCornerShape(11.dp))
                                .background(MaterialTheme.colorScheme.surfaceContainerHigh),
                            contentAlignment = Alignment.Center
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.FolderOpen,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(20.dp)
                            )
                        }
                    }
                },
                primaryLabel = chosen?.name ?: "Select an album",
                secondaryLabel = if (chosen != null) {
                    val path = chosen.relativePath?.takeIf { it.isNotBlank() } ?: "On device"
                    "${if (isMoveMode) "Move" else "Copy"} ${localItems.size} here · $path"
                } else {
                    "Browse folders or tap an album above"
                },
                confirmButtonLabel = if (isMoveMode) "Move" else "Copy",
                confirmEnabled = chosen != null && !isBusy && localItems.isNotEmpty(),
                isBusy = isBusy,
                onConfirm = {
                    val target = selectedAlbum ?: return@VisualPickerConfirmBar
                    val albumInDcim = target.relativePath?.startsWith("DCIM", ignoreCase = true) == true
                    val exactPath = target.relativePath?.takeIf { it.contains('/') }
                    commitToAlbum(
                        targetFolderName = target.name,
                        inDcim = albumInDcim,
                        targetRelPath = exactPath
                    )
                }
            )
        }
    }

    if (showCreateAlbumDialog) {
        CreateLocalAlbumPickerDialog(
            isMoveMode = isMoveMode,
            onDismiss = { showCreateAlbumDialog = false },
            onCreateAndRun = { folderName, useDcim ->
                showCreateAlbumDialog = false
                commitToAlbum(
                    targetFolderName = folderName,
                    inDcim = useDcim,
                    targetRelPath = null
                )
            }
        )
    }
}

/**
 * Samsung One UI Gallery–style visual folder navigator for moving Albums or Collections into
 * any destination Collection (including nested collections, root `Albums`, or creating a new
 * folder on the spot) while seeing real gallery cover artwork at every level.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VisualMoveToCollectionSheet(
    title: String,
    movingItemIds: Set<String>,
    currentParentCollectionId: String? = null,
    initialCollectionId: String? = null,
    allowMoveToRoot: Boolean = currentParentCollectionId != null,
    isUnmeteredWifi: Boolean = true,
    showCloudBadges: Boolean = true,
    onDismiss: () -> Unit,
    onConfirmMove: (targetCollectionId: String?, targetLabel: String) -> Unit
) {
    val container = LocalAppContainer.current
    val scope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    val sidebarTree by container.albumOrganizationRepository.observeSidebarTree()
        .collectAsStateWithLifecycle()
    val allCollections by container.albumOrganizationRepository.observeAllCollections()
        .collectAsStateWithLifecycle(initialValue = emptyList())

    val blockedCollectionIds = remember(allCollections, movingItemIds) {
        VisualAlbumPickerMath.computeBlockedCollectionIds(allCollections, movingItemIds)
    }

    var currentCollectionId by remember(initialCollectionId) { mutableStateOf(initialCollectionId) }
    var navDirection by remember { mutableIntStateOf(1) }
    var selectedCollection by remember { mutableStateOf<AlbumGridItem.CollectionEntry?>(null) }
    var isSearchOpen by remember { mutableStateOf(false) }
    var searchQuery by remember { mutableStateOf("") }
    var showCreateFolderDialog by remember { mutableStateOf(false) }
    var isCreatingFolder by remember { mutableStateOf(false) }

    val level = remember(
        sidebarTree,
        currentCollectionId,
        currentParentCollectionId,
        blockedCollectionIds,
        allowMoveToRoot,
        searchQuery,
        isSearchOpen
    ) {
        VisualAlbumPickerMath.buildCollectionMovePickerLevel(
            sidebarTree = sidebarTree,
            currentCollectionId = currentCollectionId,
            currentParentCollectionId = currentParentCollectionId,
            blockedCollectionIds = blockedCollectionIds,
            allowMoveToRoot = allowMoveToRoot,
            searchQuery = if (isSearchOpen) searchQuery else ""
        )
    }

    val currentOpenedCollection = remember(sidebarTree, level.currentCollectionId) {
        VisualAlbumPickerMath.findCollectionEntry(sidebarTree, level.currentCollectionId)
    }

    fun navigateToFolder(targetId: String?, forward: Boolean) {
        navDirection = if (forward) 1 else -1
        currentCollectionId = targetId
        selectedCollection = null
    }

    fun stepUpOneLevel() {
        val parentId = level.breadcrumbs.dropLast(1).lastOrNull()?.id
        navigateToFolder(parentId, forward = false)
    }

    ModalBottomSheet(
        onDismissRequest = { if (!isCreatingFolder) onDismiss() },
        sheetState = sheetState,
        containerColor = MaterialTheme.colorScheme.surfaceContainer,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)
    ) {
        BackHandler(enabled = !isCreatingFolder && (isSearchOpen || level.currentCollectionId != null)) {
            if (isSearchOpen) {
                isSearchOpen = false
                searchQuery = ""
            } else if (level.currentCollectionId != null) {
                stepUpOneLevel()
            }
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .fillMaxHeight(0.84f)
                .navigationBarsPadding()
        ) {
            VisualPickerHeaderBar(
                title = title,
                subtitle = if (level.isSearchActive) {
                    "Showing matching folders"
                } else {
                    "Tap a folder to select · Tap › to open inside"
                },
                showBackArrow = !level.isSearchActive && level.currentCollectionId != null,
                isSearchOpen = isSearchOpen,
                newButtonLabel = "New folder",
                isBusy = isCreatingFolder,
                onBackClick = ::stepUpOneLevel,
                onToggleSearch = {
                    isSearchOpen = !isSearchOpen
                    if (!isSearchOpen) searchQuery = ""
                },
                onNewClick = { showCreateFolderDialog = true }
            )

            AnimatedVisibility(
                visible = isSearchOpen,
                enter = expandVertically(tween(180)) + fadeIn(tween(150)),
                exit = shrinkVertically(tween(160)) + fadeOut(tween(120))
            ) {
                OutlinedTextField(
                    value = searchQuery,
                    onValueChange = { searchQuery = it },
                    placeholder = { Text("Search folders…") },
                    leadingIcon = { Icon(Icons.Rounded.Search, contentDescription = null) },
                    trailingIcon = if (searchQuery.isNotEmpty()) {
                        {
                            IconButton(onClick = { searchQuery = "" }) {
                                Icon(Icons.Rounded.Close, contentDescription = "Clear search")
                            }
                        }
                    } else null,
                    singleLine = true,
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 20.dp, vertical = 6.dp)
                )
            }

            if (!level.isSearchActive && (level.breadcrumbs.isNotEmpty() || allowMoveToRoot)) {
                VisualPickerBreadcrumbBar(
                    breadcrumbs = level.breadcrumbs,
                    onRootClick = { navigateToFolder(null, forward = false) },
                    onCrumbClick = { crumbId -> navigateToFolder(crumbId, forward = false) }
                )
            }

            val transitionKey = if (level.isSearchActive) {
                "search"
            } else {
                "col_${level.currentCollectionId ?: "root"}"
            }
            AnimatedContent(
                targetState = transitionKey,
                transitionSpec = {
                    val dir = navDirection
                    (slideInHorizontally(tween(220)) { width -> (width * 0.16f * dir).toInt() } + fadeIn(tween(180)))
                        .togetherWith(
                            slideOutHorizontally(tween(180)) { width -> (-width * 0.12f * dir).toInt() } + fadeOut(tween(140))
                        )
                },
                label = "moveToCollectionGridNav",
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
            ) { _ ->
                if (level.collections.isEmpty() && level.contextAlbums.isEmpty()) {
                    VisualPickerEmptyState(
                        title = if (level.isSearchActive) "No matching folders" else "This folder is empty",
                        subtitle = if (level.canConfirmCurrentFolder) {
                            "Tap \"Move here\" below to place it in ${level.currentFolderName}, or create a nested folder."
                        } else {
                            "Create a new folder to organize your albums visually."
                        },
                        actionLabel = "Create new folder",
                        onAction = { showCreateFolderDialog = true }
                    )
                } else {
                    LazyVerticalGrid(
                        columns = GridCells.Fixed(3),
                        contentPadding = PaddingValues(horizontal = 20.dp, vertical = 12.dp),
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                        verticalArrangement = Arrangement.spacedBy(16.dp),
                        modifier = Modifier.fillMaxSize()
                    ) {
                        if (level.collections.isNotEmpty()) {
                            items(
                                items = level.collections,
                                key = { "dest_col_${it.entry.id}" }
                            ) { option ->
                                val isSelected = selectedCollection?.id == option.entry.id
                                PickerCollectionGridCard(
                                    collection = option.entry,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    showCloudBadges = showCloudBadges,
                                    isSelected = isSelected,
                                    isBlocked = option.isBlocked,
                                    badgeText = if (option.isBlocked) "Moving" else null,
                                    subtitleOverride = option.pathHint ?: "${option.entry.childCount} ${if (option.entry.childCount == 1) "album" else "albums"}",
                                    showOpenPill = !option.isBlocked,
                                    onCardClick = {
                                        if (!option.isBlocked && !isCreatingFolder) {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            selectedCollection = if (isSelected) null else option.entry
                                        }
                                    },
                                    onOpenClick = {
                                        if (!option.isBlocked && !isCreatingFolder) {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            if (isSearchOpen) {
                                                isSearchOpen = false
                                                searchQuery = ""
                                            }
                                            navigateToFolder(option.entry.id, forward = true)
                                        }
                                    }
                                )
                            }
                        }

                        if (level.contextAlbums.isNotEmpty()) {
                            item(
                                key = "context_albums_header",
                                span = { GridItemSpan(maxLineSpan) }
                            ) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(top = if (level.collections.isNotEmpty()) 6.dp else 0.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    Text(
                                        text = "Albums in ${level.currentFolderName}",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                    HorizontalDivider(
                                        modifier = Modifier.weight(1f),
                                        color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f)
                                    )
                                }
                            }
                            items(
                                items = level.contextAlbums,
                                key = { "ctx_alb_${it.itemId}" }
                            ) { albumEntry ->
                                PickerAlbumGridCard(
                                    folder = albumEntry.folder,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    isSelected = false,
                                    isDisabled = true,
                                    disabledBadgeText = if (albumEntry.itemId in movingItemIds) "Moving" else null,
                                    subtitleOverride = albumEntry.folder.mediaCount.toString(),
                                    onClick = {}
                                )
                            }
                        }
                    }
                }
            }

            // Sticky confirmation dock: confirm selected child OR current opened folder ("Move here")
            val chosenChild = selectedCollection
            val canConfirm = chosenChild != null || level.canConfirmCurrentFolder
            val destLabel = chosenChild?.name ?: level.currentFolderName
            val confirmBtnText = when {
                chosenChild != null -> "Move"
                level.canConfirmCurrentFolder -> "Move here"
                else -> "Move"
            }
            val secondaryHint = when {
                chosenChild != null -> "Move into \"${chosenChild.name}\" or tap Open to browse"
                level.canConfirmCurrentFolder -> {
                    if (level.currentCollectionId == null) "Move back to top-level Albums"
                    else "Move directly into \"${level.currentFolderName}\""
                }
                else -> "Select a folder or open one to choose a destination"
            }

            VisualPickerConfirmBar(
                previewContent = {
                    when {
                        chosenChild != null -> {
                            CollectionCoverArtwork(
                                previewCovers = chosenChild.previewCovers,
                                hasDriveChild = showCloudBadges && chosenChild.hasDriveChild,
                                isUnmeteredWifi = isUnmeteredWifi,
                                cornerRadius = 11.dp,
                                modifier = Modifier.size(42.dp)
                            )
                        }
                        currentOpenedCollection != null -> {
                            CollectionCoverArtwork(
                                previewCovers = currentOpenedCollection.previewCovers,
                                hasDriveChild = showCloudBadges && currentOpenedCollection.hasDriveChild,
                                isUnmeteredWifi = isUnmeteredWifi,
                                cornerRadius = 11.dp,
                                modifier = Modifier.size(42.dp)
                            )
                        }
                        else -> {
                            Box(
                                modifier = Modifier
                                    .size(42.dp)
                                    .clip(RoundedCornerShape(11.dp))
                                    .background(MaterialTheme.colorScheme.surfaceContainerHigh),
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.FolderCopy,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(20.dp)
                                )
                            }
                        }
                    }
                },
                primaryLabel = if (canConfirm) destLabel else "Select a folder",
                secondaryLabel = secondaryHint,
                confirmButtonLabel = confirmBtnText,
                confirmEnabled = canConfirm && !isCreatingFolder,
                isBusy = isCreatingFolder,
                secondaryActionLabel = if (chosenChild != null) "Open" else null,
                onSecondaryAction = if (chosenChild != null) {
                    {
                        if (isSearchOpen) {
                            isSearchOpen = false
                            searchQuery = ""
                        }
                        navigateToFolder(chosenChild.id, forward = true)
                    }
                } else null,
                onConfirm = {
                    val targetId = chosenChild?.id ?: level.currentCollectionId
                    val targetName = chosenChild?.name ?: level.currentFolderName
                    if (chosenChild != null || level.canConfirmCurrentFolder) {
                        onConfirmMove(targetId, targetName)
                    }
                }
            )
        }
    }

    if (showCreateFolderDialog) {
        CreateCollectionPickerDialog(
            parentFolderName = level.currentFolderName,
            onDismiss = { showCreateFolderDialog = false },
            onCreate = { folderName ->
                showCreateFolderDialog = false
                isCreatingFolder = true
                scope.launch {
                    val createdId = container.albumOrganizationRepository.createEmptyCollection(
                        parentCollectionId = level.currentCollectionId,
                        name = folderName
                    )
                    isCreatingFolder = false
                    selectedCollection = AlbumGridItem.CollectionEntry(
                        id = createdId,
                        name = folderName.trim().ifBlank { "New Collection" },
                        parentCollectionId = level.currentCollectionId,
                        childCount = 0,
                        totalMediaCount = 0,
                        previewCovers = emptyList(),
                        hasDriveChild = false,
                        sortOrder = Int.MAX_VALUE
                    )
                }
            }
        )
    }
}

@Composable
private fun VisualPickerHeaderBar(
    title: String,
    subtitle: String,
    showBackArrow: Boolean,
    isSearchOpen: Boolean,
    newButtonLabel: String,
    isBusy: Boolean,
    onBackClick: () -> Unit,
    onToggleSearch: () -> Unit,
    onNewClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = if (showBackArrow) 8.dp else 20.dp, end = 12.dp, bottom = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        if (showBackArrow) {
            IconButton(enabled = !isBusy, onClick = onBackClick) {
                Icon(
                    imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                    contentDescription = "Parent folder"
                )
            }
        }
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = subtitle,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
        IconButton(enabled = !isBusy, onClick = onToggleSearch) {
            Icon(
                imageVector = if (isSearchOpen) Icons.Rounded.Close else Icons.Rounded.Search,
                contentDescription = if (isSearchOpen) "Close search" else "Search"
            )
        }
        Surface(
            shape = RoundedCornerShape(50),
            color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.72f),
            modifier = Modifier
                .clip(RoundedCornerShape(50))
                .clickable(enabled = !isBusy, onClick = onNewClick)
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.CreateNewFolder,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onPrimaryContainer,
                    modifier = Modifier.size(16.dp)
                )
                Text(
                    text = newButtonLabel,
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onPrimaryContainer
                )
            }
        }
    }
}

@Composable
private fun VisualPickerBreadcrumbBar(
    breadcrumbs: List<BreadcrumbItem>,
    onRootClick: () -> Unit,
    onCrumbClick: (String) -> Unit
) {
    val listState = rememberLazyListState()
    LaunchedEffect(breadcrumbs.size) {
        if (breadcrumbs.isNotEmpty()) {
            listState.animateScrollToItem(breadcrumbs.size)
        }
    }
    LazyRow(
        state = listState,
        contentPadding = PaddingValues(horizontal = 20.dp, vertical = 4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier.fillMaxWidth()
    ) {
        item(key = "crumb_root") {
            val isAtRoot = breadcrumbs.isEmpty()
            Surface(
                shape = RoundedCornerShape(8.dp),
                color = if (isAtRoot) {
                    MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)
                } else {
                    MaterialTheme.colorScheme.surfaceContainerHigh
                },
                modifier = Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .clickable(enabled = !isAtRoot, onClick = onRootClick)
            ) {
                Text(
                    text = "Albums",
                    style = MaterialTheme.typography.labelMedium.copy(
                        fontWeight = if (isAtRoot) FontWeight.SemiBold else FontWeight.Medium
                    ),
                    color = if (isAtRoot) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(horizontal = 9.dp, vertical = 5.dp)
                )
            }
        }

        itemsIndexed(breadcrumbs, key = { _, crumb -> crumb.id }) { idx, crumb ->
            val isLast = idx == breadcrumbs.lastIndex
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    imageVector = Icons.Rounded.ChevronRight,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.55f),
                    modifier = Modifier.size(16.dp)
                )
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = if (isLast) {
                        MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)
                    } else {
                        MaterialTheme.colorScheme.surfaceContainerHigh
                    },
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(enabled = !isLast) { onCrumbClick(crumb.id) }
                ) {
                    Text(
                        text = crumb.name,
                        style = MaterialTheme.typography.labelMedium.copy(
                            fontWeight = if (isLast) FontWeight.SemiBold else FontWeight.Medium
                        ),
                        color = if (isLast) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 5.dp)
                    )
                }
            }
        }
    }
}

@Composable
private fun PickerCollectionGridCard(
    collection: AlbumGridItem.CollectionEntry,
    isUnmeteredWifi: Boolean,
    showCloudBadges: Boolean,
    isSelected: Boolean,
    isBlocked: Boolean,
    badgeText: String?,
    subtitleOverride: String?,
    showOpenPill: Boolean,
    onCardClick: () -> Unit,
    onOpenClick: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .alpha(if (isBlocked) 0.38f else 1f)
            .oneUiClickable(enabled = !isBlocked, pressedScale = 0.95f, onClick = onCardClick)
    ) {
        Box(modifier = Modifier.fillMaxWidth()) {
            CollectionCoverArtwork(
                previewCovers = collection.previewCovers,
                hasDriveChild = showCloudBadges && collection.hasDriveChild,
                isUnmeteredWifi = isUnmeteredWifi,
                isSelectionMode = isSelected,
                isSelected = isSelected,
                cornerRadius = 18.dp
            )
            if (isSelected) {
                Box(
                    modifier = Modifier
                        .matchParentSize()
                        .clip(RoundedCornerShape(18.dp))
                        .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f))
                )
            }
            if (showOpenPill && !isBlocked) {
                Row(
                    modifier = Modifier
                        .align(Alignment.BottomEnd)
                        .padding(6.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(Color.Black.copy(alpha = 0.62f))
                        .clickable(onClick = onOpenClick)
                        .padding(horizontal = 6.dp, vertical = 3.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(2.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Folder,
                        contentDescription = "Open folder",
                        tint = Color.White.copy(alpha = 0.94f),
                        modifier = Modifier.size(11.dp)
                    )
                    if (!badgeText.isNullOrBlank()) {
                        Text(
                            text = badgeText,
                            style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                            color = Color.White
                        )
                    }
                    Icon(
                        imageVector = Icons.Rounded.ChevronRight,
                        contentDescription = null,
                        tint = Color.White,
                        modifier = Modifier.size(13.dp)
                    )
                }
            } else if (!badgeText.isNullOrBlank()) {
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = Color.Black.copy(alpha = 0.65f),
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(6.dp)
                ) {
                    Text(
                        text = badgeText,
                        style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                        color = Color.White,
                        modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                    )
                }
            }
        }
        Spacer(Modifier.height(6.dp))
        Text(
            text = collection.name,
            style = MaterialTheme.typography.labelLarge.copy(
                fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Medium
            ),
            color = if (isSelected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 2.dp)
        )
        if (!subtitleOverride.isNullOrBlank()) {
            Text(
                text = subtitleOverride,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.padding(horizontal = 2.dp, vertical = 1.dp)
            )
        }
    }
}

@Composable
private fun PickerAlbumGridCard(
    folder: DriveFolder,
    isUnmeteredWifi: Boolean,
    isSelected: Boolean,
    isDisabled: Boolean,
    disabledBadgeText: String?,
    subtitleOverride: String?,
    onClick: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .alpha(if (isDisabled) 0.44f else 1f)
            .oneUiClickable(enabled = !isDisabled, pressedScale = 0.95f, onClick = onClick)
    ) {
        Box(modifier = Modifier.fillMaxWidth()) {
            FolderCoverArtwork(
                folder = folder,
                isUnmeteredWifi = isUnmeteredWifi,
                showDriveBadge = !folder.isLocal,
                isSelectionMode = isSelected,
                isSelected = isSelected
            )
            if (isSelected) {
                Box(
                    modifier = Modifier
                        .matchParentSize()
                        .clip(RoundedCornerShape(18.dp))
                        .border(2.5.dp, MaterialTheme.colorScheme.primary, RoundedCornerShape(18.dp))
                        .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.14f))
                )
            }
            if (!disabledBadgeText.isNullOrBlank()) {
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = Color.Black.copy(alpha = 0.65f),
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(6.dp)
                ) {
                    Text(
                        text = disabledBadgeText,
                        style = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp),
                        color = Color.White,
                        modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp)
                    )
                }
            }
        }
        Spacer(Modifier.height(6.dp))
        Text(
            text = folder.name,
            style = MaterialTheme.typography.labelLarge.copy(
                fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Medium
            ),
            color = if (isSelected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 2.dp)
        )
        if (!subtitleOverride.isNullOrBlank()) {
            Text(
                text = subtitleOverride,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.padding(horizontal = 2.dp, vertical = 1.dp)
            )
        }
    }
}

@Composable
private fun VisualPickerConfirmBar(
    previewContent: @Composable () -> Unit,
    primaryLabel: String,
    secondaryLabel: String,
    confirmButtonLabel: String,
    confirmEnabled: Boolean,
    isBusy: Boolean,
    secondaryActionLabel: String? = null,
    onSecondaryAction: (() -> Unit)? = null,
    onConfirm: () -> Unit
) {
    Surface(
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        tonalElevation = 2.dp,
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f))
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                previewContent()
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = primaryLabel,
                        style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = secondaryLabel,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                if (secondaryActionLabel != null && onSecondaryAction != null) {
                    FilledTonalButton(
                        enabled = !isBusy,
                        onClick = onSecondaryAction,
                        shape = RoundedCornerShape(50),
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 10.dp)
                    ) {
                        Text(secondaryActionLabel, maxLines = 1)
                    }
                }
                Button(
                    enabled = confirmEnabled,
                    onClick = onConfirm,
                    shape = RoundedCornerShape(50),
                    contentPadding = PaddingValues(horizontal = 18.dp, vertical = 10.dp)
                ) {
                    if (isBusy) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(16.dp),
                            strokeWidth = 2.dp,
                            color = MaterialTheme.colorScheme.onPrimary
                        )
                    } else {
                        Text(confirmButtonLabel, fontWeight = FontWeight.SemiBold, maxLines = 1)
                    }
                }
            }
        }
    }
}

@Composable
private fun VisualPickerEmptyState(
    title: String,
    subtitle: String,
    actionLabel: String,
    onAction: () -> Unit
) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .padding(28.dp),
        contentAlignment = Alignment.Center
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(56.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.surfaceContainerHigh),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Rounded.FolderOpen,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(26.dp)
                )
            }
            Text(
                text = title,
                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                textAlign = TextAlign.Center
            )
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                textAlign = TextAlign.Center
            )
            FilledTonalButton(
                onClick = onAction,
                shape = RoundedCornerShape(50)
            ) {
                Icon(
                    imageVector = Icons.Rounded.CreateNewFolder,
                    contentDescription = null,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(Modifier.width(6.dp))
                Text(actionLabel)
            }
        }
    }
}

@Composable
private fun CreateLocalAlbumPickerDialog(
    isMoveMode: Boolean,
    onDismiss: () -> Unit,
    onCreateAndRun: (folderName: String, useDcim: Boolean) -> Unit
) {
    var name by remember { mutableStateOf("") }
    var useDcim by remember { mutableStateOf(true) }
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
        shape = RoundedCornerShape(26.dp),
        title = { Text("Create new album") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("Album name") },
                    placeholder = { Text("e.g. Summer Trip") },
                    singleLine = true,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                )
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = "Location:",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    listOf(true to "DCIM/", false to "Pictures/").forEach { (dcim, label) ->
                        val chosen = useDcim == dcim
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = if (chosen) {
                                MaterialTheme.colorScheme.primaryContainer
                            } else {
                                MaterialTheme.colorScheme.surfaceContainer
                            },
                            modifier = Modifier
                                .clip(RoundedCornerShape(50))
                                .clickable { useDcim = dcim }
                        ) {
                            Text(
                                text = label,
                                fontSize = 12.sp,
                                fontWeight = if (chosen) FontWeight.SemiBold else FontWeight.Normal,
                                color = if (chosen) {
                                    MaterialTheme.colorScheme.onPrimaryContainer
                                } else {
                                    MaterialTheme.colorScheme.onSurfaceVariant
                                },
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                            )
                        }
                    }
                }
            }
        },
        confirmButton = {
            TextButton(
                enabled = name.isNotBlank(),
                onClick = { onCreateAndRun(name.trim(), useDcim) }
            ) {
                Text(if (isMoveMode) "Create & Move" else "Create & Copy", fontWeight = FontWeight.SemiBold)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Cancel") }
        }
    )
}

@Composable
private fun CreateCollectionPickerDialog(
    parentFolderName: String,
    onDismiss: () -> Unit,
    onCreate: (folderName: String) -> Unit
) {
    var name by remember { mutableStateOf("") }
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
        shape = RoundedCornerShape(26.dp),
        title = { Text("Create new folder") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = "Inside $parentFolderName",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("Folder name") },
                    placeholder = { Text("e.g. Vacations") },
                    singleLine = true,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                )
            }
        },
        confirmButton = {
            TextButton(
                enabled = name.isNotBlank(),
                onClick = { onCreate(name.trim()) }
            ) {
                Text("Create", fontWeight = FontWeight.SemiBold)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Cancel") }
        }
    )
}
