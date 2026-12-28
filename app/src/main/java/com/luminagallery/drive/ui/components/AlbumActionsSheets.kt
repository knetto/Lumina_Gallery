package com.luminagallery.drive.ui.components

import android.app.Activity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.DriveFileMove
import androidx.compose.material.icons.rounded.CloudDone
import androidx.compose.material.icons.rounded.CloudDownload
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.DriveFileMove
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.LockOpen
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Unarchive
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.ListItem
import androidx.compose.material3.ListItemDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.data.local.HiddenLockedFolderManager
import com.luminagallery.drive.data.local.LocalMediaRepository
import com.luminagallery.drive.data.local.entity.AlbumCollectionEntity
import com.luminagallery.drive.domain.model.AlbumGridItem
import com.luminagallery.drive.domain.model.DriveFolder
import com.luminagallery.drive.domain.model.MediaItem
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull

private val DestructiveCoralRed = Color(0xFFFF453A)

internal fun isVirtualLocalBucketId(folderId: String): Boolean =
    folderId == LocalMediaRepository.LOCAL_BUCKET_ALL ||
        folderId == LocalMediaRepository.LOCAL_BUCKET_VIDEOS

sealed interface AlbumOperationRequest {
    data class MoveOrCopy(val albums: List<DriveFolder>, val initialMoveMode: Boolean) : AlbumOperationRequest
    data class DeleteLocal(val albums: List<DriveFolder>) : AlbumOperationRequest
    data class RenameLocal(val album: DriveFolder) : AlbumOperationRequest
    data class ShareLocal(val albums: List<DriveFolder>) : AlbumOperationRequest
    data class LockOrUnlock(val album: DriveFolder, val currentlyLocked: Boolean) : AlbumOperationRequest
}

/**
 * Reusable host that executes Move, Copy, Delete (Trash), Rename, Share, and Lock/Unlock
 * operations for one or more albums, handling Android Scoped Storage write/trash IntentSenders
 * and All-Files-Access dialogs cleanly across HomeScreen, CollectionScreen, and FolderScreen.
 */
@Composable
fun AlbumOperationsHost(
    request: AlbumOperationRequest?,
    onDismissRequest: () -> Unit,
    onOperationCompleted: (message: String, completed: AlbumOperationRequest, renamedTo: String?) -> Unit,
    onMessage: (String) -> Unit
) {
    val appContainer = LocalAppContainer.current
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var activeMoveCopy by remember { mutableStateOf<Pair<AlbumOperationRequest.MoveOrCopy, List<MediaItem>>?>(null) }
    var activeDeleteConfirm by remember { mutableStateOf<Pair<AlbumOperationRequest.DeleteLocal, List<MediaItem>>?>(null) }
    var pendingTrashRequest by remember { mutableStateOf<AlbumOperationRequest.DeleteLocal?>(null) }
    var activeRenameDialog by remember { mutableStateOf<Pair<AlbumOperationRequest.RenameLocal, List<MediaItem>>?>(null) }
    var pendingRenameExec by remember { mutableStateOf<Triple<AlbumOperationRequest.RenameLocal, List<MediaItem>, String>?>(null) }
    var pendingAllFilesLock by remember { mutableStateOf<Triple<AlbumOperationRequest.LockOrUnlock, DriveFolder, List<MediaItem>>?>(null) }
    var pendingAllFilesUnlock by remember { mutableStateOf<Pair<AlbumOperationRequest.LockOrUnlock, DriveFolder>?>(null) }
    var showAllFilesLockDialog by remember { mutableStateOf<Triple<AlbumOperationRequest.LockOrUnlock, DriveFolder, List<MediaItem>>?>(null) }

    suspend fun resolveLocalItemsForAlbums(albums: List<DriveFolder>): List<MediaItem> {
        val seenIds = HashSet<String>()
        val result = ArrayList<MediaItem>()
        for (album in albums) {
            if (!album.isLocal || isVirtualLocalBucketId(album.id)) continue
            var items = appContainer.localMediaRepository.getCachedAlbumMedia(album.id)
            if (items.isEmpty() && album.mediaCount > 0) {
                items = withTimeoutOrNull(1_500L) {
                    appContainer.localMediaRepository.observeLocalAlbumMedia(album.id).first { it.isNotEmpty() }
                }.orEmpty()
            }
            for (item in items) {
                if (item.isLocal && seenIds.add(item.id)) {
                    result.add(item)
                }
            }
        }
        return result
    }

    fun executeRenameNow(req: AlbumOperationRequest.RenameLocal, items: List<MediaItem>, targetName: String) {
        scope.launch {
            appContainer.localFileOperationsManager.renameLocalAlbum(items, targetName)
                .onSuccess { cleanName ->
                    appContainer.localMediaRepository.notifyPermissionChanged()
                    val newFolder = withTimeoutOrNull(3_000L) {
                        appContainer.localMediaRepository.observeLocalAlbums().first { albums ->
                            albums.any { it.name.equals(cleanName, ignoreCase = true) && it.id != req.album.id }
                        }.firstOrNull { it.name.equals(cleanName, ignoreCase = true) && it.id != req.album.id }
                    }
                    if (newFolder != null) {
                        appContainer.galleryExtrasRepository.migrateLocalAlbumMetadata(req.album.id, newFolder.id)
                    }
                    onOperationCompleted("Renamed album to \"$cleanName\"", req, cleanName)
                }
                .onFailure { err ->
                    onMessage(err.localizedMessage ?: "Unable to rename album")
                    onDismissRequest()
                }
        }
    }

    fun finishLockAlbum(
        req: AlbumOperationRequest.LockOrUnlock,
        album: DriveFolder,
        items: List<MediaItem>,
        hideOnDisk: Boolean
    ) {
        scope.launch {
            appContainer.galleryExtrasRepository.lockAlbum(
                albumId = album.id,
                albumName = album.name,
                isLocal = album.isLocal,
                items = items,
                hideOnDisk = hideOnDisk
            ).onSuccess { hiddenOnDisk ->
                val msg = if (hiddenOnDisk) {
                    "Locked \"${album.name}\" & hidden from File Explorer"
                } else {
                    "Locked \"${album.name}\""
                }
                onOperationCompleted(msg, req, null)
            }.onFailure { err ->
                onMessage(err.localizedMessage ?: "Unable to lock album")
                onDismissRequest()
            }
        }
    }

    fun finishUnlockAlbum(req: AlbumOperationRequest.LockOrUnlock, album: DriveFolder) {
        scope.launch {
            appContainer.galleryExtrasRepository.unlockAlbum(album.id)
                .onSuccess { restoredFromDisk ->
                    val msg = if (restoredFromDisk) {
                        "Unlocked \"${album.name}\" & restored to File Explorer"
                    } else {
                        "Unlocked \"${album.name}\""
                    }
                    onOperationCompleted(msg, req, null)
                }
                .onFailure { err ->
                    onMessage(err.localizedMessage ?: "Unable to unlock album")
                    onDismissRequest()
                }
        }
    }

    val trashLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartIntentSenderForResult()
    ) { result ->
        val req = pendingTrashRequest
        pendingTrashRequest = null
        val approved = result.resultCode == Activity.RESULT_OK && req != null
        appContainer.localMediaRepository.notifySystemRemovalCompleted(approved)
        if (approved && req != null) {
            appContainer.localMediaRepository.notifyPermissionChanged()
            val msg = if (req.albums.size == 1) {
                "Moved \"${req.albums.first().name}\" to trash"
            } else {
                "Moved ${req.albums.size} albums to trash"
            }
            onOperationCompleted(msg, req, null)
        } else {
            onMessage("Delete cancelled")
            onDismissRequest()
        }
    }

    val renameWritePermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartIntentSenderForResult()
    ) { result ->
        val pending = pendingRenameExec
        pendingRenameExec = null
        if (result.resultCode == Activity.RESULT_OK && pending != null) {
            executeRenameNow(pending.first, pending.second, pending.third)
        } else {
            onMessage("Rename cancelled")
            onDismissRequest()
        }
    }

    val allFilesAccessLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartActivityForResult()
    ) {
        val lockPending = pendingAllFilesLock
        val unlockPending = pendingAllFilesUnlock
        pendingAllFilesLock = null
        pendingAllFilesUnlock = null
        val granted = appContainer.hiddenLockedFolderManager.hasAllFilesAccess()
        when {
            lockPending != null -> {
                if (granted) {
                    finishLockAlbum(lockPending.first, lockPending.second, lockPending.third, hideOnDisk = true)
                } else {
                    onMessage("All files access not granted — album was not hidden")
                    onDismissRequest()
                }
            }
            unlockPending != null -> {
                if (granted) {
                    finishUnlockAlbum(unlockPending.first, unlockPending.second)
                } else {
                    onMessage("Grant All files access to restore this hidden folder")
                    onDismissRequest()
                }
            }
        }
    }

    LaunchedEffect(request) {
        activeMoveCopy = null
        activeDeleteConfirm = null
        activeRenameDialog = null
        showAllFilesLockDialog = null

        val req = request ?: return@LaunchedEffect
        when (req) {
            is AlbumOperationRequest.MoveOrCopy -> {
                val items = resolveLocalItemsForAlbums(req.albums)
                if (items.isEmpty()) {
                    onMessage("No local items to ${if (req.initialMoveMode) "move" else "copy"}")
                    onDismissRequest()
                } else {
                    activeMoveCopy = req to items
                }
            }

            is AlbumOperationRequest.DeleteLocal -> {
                val items = resolveLocalItemsForAlbums(req.albums)
                if (items.isEmpty()) {
                    onMessage("Album has no local items to delete")
                    onDismissRequest()
                } else {
                    activeDeleteConfirm = req to items
                }
            }

            is AlbumOperationRequest.RenameLocal -> {
                val items = resolveLocalItemsForAlbums(listOf(req.album))
                if (items.isEmpty()) {
                    onMessage("Album has no local files to rename")
                    onDismissRequest()
                } else {
                    activeRenameDialog = req to items
                }
            }

            is AlbumOperationRequest.ShareLocal -> {
                val items = resolveLocalItemsForAlbums(req.albums)
                if (items.isEmpty()) {
                    onMessage("No local items to share")
                    onDismissRequest()
                } else {
                    appContainer.exportMediaUseCase.prepareShareUris(items)
                        .onSuccess { uris ->
                            FormatUtils.launchShareSheet(context, uris)
                            onOperationCompleted("Sharing ${items.size} item(s)", req, null)
                        }
                        .onFailure { err ->
                            onMessage(err.localizedMessage ?: "Unable to share album")
                            onDismissRequest()
                        }
                }
            }

            is AlbumOperationRequest.LockOrUnlock -> {
                val album = req.album
                val wantLock = !req.currentlyLocked
                BiometricLockHelper.authenticate(
                    context = context,
                    title = if (wantLock) "Lock album" else "Unlock album",
                    subtitle = if (wantLock) {
                        "Verify your identity to lock \"${album.name}\""
                    } else {
                        "Verify your identity to unlock \"${album.name}\""
                    },
                    onSuccess = {
                        if (wantLock) {
                            scope.launch {
                                val items = if (album.isLocal) resolveLocalItemsForAlbums(listOf(album)) else emptyList()
                                if (!album.isLocal || appContainer.hiddenLockedFolderManager.hasAllFilesAccess()) {
                                    finishLockAlbum(req, album, items, hideOnDisk = album.isLocal)
                                } else {
                                    showAllFilesLockDialog = Triple(req, album, items)
                                }
                            }
                        } else {
                            scope.launch {
                                val entity = appContainer.galleryExtrasRepository.getLockedAlbum(album.id)
                                if (entity?.isHiddenOnDisk == true &&
                                    !appContainer.hiddenLockedFolderManager.hasAllFilesAccess()
                                ) {
                                    pendingAllFilesUnlock = req to album
                                    allFilesAccessLauncher.launch(
                                        appContainer.hiddenLockedFolderManager.buildAllFilesAccessIntent()
                                    )
                                } else {
                                    finishUnlockAlbum(req, album)
                                }
                            }
                        }
                    },
                    onFailure = { err ->
                        onMessage(err)
                        onDismissRequest()
                    },
                    onCancel = {
                        onDismissRequest()
                    }
                )
            }
        }
    }

    activeMoveCopy?.let { (req, items) ->
        val excluded = remember(req.albums) { req.albums.mapTo(HashSet()) { it.id } }
        val title = remember(req.albums) {
            if (req.albums.size == 1) "\"${req.albums.first().name}\"" else "${req.albums.size} albums"
        }
        MoveCopyToAlbumSheet(
            items = items,
            initialMoveMode = req.initialMoveMode,
            excludeAlbumIds = excluded,
            headerTitle = title,
            onDismiss = {
                activeMoveCopy = null
                onDismissRequest()
            },
            onCompleted = { msg ->
                activeMoveCopy = null
                onOperationCompleted(msg, req, null)
            }
        )
    }

    activeDeleteConfirm?.let { (req, items) ->
        val hasHiddenLockedFiles = remember(items) {
            items.any { HiddenLockedFolderManager.isHiddenFileUri(it.localContentUri) }
        }
        val titleText = remember(req.albums) {
            if (req.albums.size == 1) {
                "Delete \"${req.albums.first().name}\"?"
            } else {
                "Delete ${req.albums.size} albums?"
            }
        }
        HyperOsTrashConfirmSheet(
            items = items,
            mode = if (hasHiddenLockedFiles) TrashConfirmMode.DELETE_PERMANENTLY else TrashConfirmMode.MOVE_TO_TRASH,
            canSkipSystemPrompt = hasHiddenLockedFiles || appContainer.localMediaRepository.canManageMediaDirectly(),
            supportsSkipPromptSetting = !hasHiddenLockedFiles && appContainer.localMediaRepository.supportsManageMediaPermission(),
            customTitle = titleText,
            onOpenManageMediaSettings = {
                appContainer.localMediaRepository.buildManageMediaSettingsIntent()?.let { intent ->
                    runCatching { context.startActivity(intent) }
                }
            },
            onConfirm = {
                activeDeleteConfirm = null
                val supportsTrash = appContainer.localMediaRepository.supportsMediaStoreTrash()
                if (hasHiddenLockedFiles || appContainer.localMediaRepository.canDeleteDirectlyWithoutDialog()) {
                    scope.launch {
                        appContainer.localMediaRepository.trashLocalItemsDirectly(items, toTrash = true)
                            .onSuccess { count ->
                                appContainer.localMediaRepository.notifyPermissionChanged()
                                val msg = if (!supportsTrash || hasHiddenLockedFiles) {
                                    "Deleted $count item(s) permanently"
                                } else if (req.albums.size == 1) {
                                    "Moved \"${req.albums.first().name}\" to trash"
                                } else {
                                    "Moved $count item(s) to trash"
                                }
                                onOperationCompleted(msg, req, null)
                            }
                            .onFailure { err ->
                                val sender = appContainer.localMediaRepository.buildTrashIntentSender(items, toTrash = true)
                                if (sender != null) {
                                    pendingTrashRequest = req
                                    trashLauncher.launch(IntentSenderRequest.Builder(sender).build())
                                } else {
                                    onMessage(err.localizedMessage ?: "Unable to delete album")
                                    onDismissRequest()
                                }
                            }
                    }
                } else {
                    val sender = appContainer.localMediaRepository.buildTrashIntentSender(items, toTrash = true)
                    if (sender != null) {
                        pendingTrashRequest = req
                        trashLauncher.launch(IntentSenderRequest.Builder(sender).build())
                    } else {
                        onMessage("Unable to move items to trash")
                        onDismissRequest()
                    }
                }
            },
            onDismiss = {
                activeDeleteConfirm = null
                onDismissRequest()
            }
        )
    }

    activeRenameDialog?.let { (req, items) ->
        var newName by remember(req.album.id) { mutableStateOf(req.album.name) }
        AlertDialog(
            onDismissRequest = {
                activeRenameDialog = null
                onDismissRequest()
            },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(26.dp),
            title = { Text("Rename local album") },
            text = {
                OutlinedTextField(
                    value = newName,
                    onValueChange = { newName = it },
                    label = { Text("Folder name") },
                    singleLine = true,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                TextButton(
                    enabled = newName.isNotBlank() && newName.trim() != req.album.name,
                    onClick = {
                        val trimmed = newName.trim()
                        activeRenameDialog = null
                        val sender = appContainer.localFileOperationsManager.buildWritePermissionSender(items)
                        if (sender != null) {
                            pendingRenameExec = Triple(req, items, trimmed)
                            renameWritePermissionLauncher.launch(IntentSenderRequest.Builder(sender).build())
                        } else {
                            executeRenameNow(req, items, trimmed)
                        }
                    }
                ) { Text("Rename", fontWeight = FontWeight.SemiBold) }
            },
            dismissButton = {
                TextButton(
                    onClick = {
                        activeRenameDialog = null
                        onDismissRequest()
                    }
                ) { Text("Cancel") }
            }
        )
    }

    showAllFilesLockDialog?.let { (req, album, items) ->
        AlertDialog(
            onDismissRequest = {
                showAllFilesLockDialog = null
                onDismissRequest()
            },
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(26.dp),
            title = { Text("Hide folder from File Explorer?") },
            text = {
                Text(
                    text = "Grant All files access once so Lumina can hide \"${album.name}\" as a hidden .folder with .nomedia — making it invisible in File Explorer, other gallery apps, and photo pickers while keeping your files safe across reinstalls.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        showAllFilesLockDialog = null
                        pendingAllFilesLock = Triple(req, album, items)
                        allFilesAccessLauncher.launch(
                            appContainer.hiddenLockedFolderManager.buildAllFilesAccessIntent()
                        )
                    }
                ) { Text("Grant access") }
            },
            dismissButton = {
                TextButton(
                    onClick = {
                        showAllFilesLockDialog = null
                        finishLockAlbum(req, album, items, hideOnDisk = false)
                    }
                ) { Text("In-app lock only") }
            }
        )
    }
}

/**
 * Samsung One UI / HyperOS quick-action bottom sheet opened when holding an album or group
 * inside the FolderScreen sidebar rail or subfolder cards.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AlbumQuickActionsSheet(
    target: AlbumGridItem,
    isUnmeteredWifi: Boolean,
    isHidden: Boolean,
    isLocked: Boolean,
    allCollections: List<AlbumCollectionEntity>,
    isDriveOfflinePinned: Boolean = false,
    canToggleOffline: Boolean = false,
    onDismiss: () -> Unit,
    onMoveMedia: (DriveFolder) -> Unit,
    onCopyMedia: (DriveFolder) -> Unit,
    onRename: (AlbumGridItem) -> Unit,
    onDeleteLocal: (DriveFolder) -> Unit,
    onShareLocal: (DriveFolder) -> Unit,
    onToggleHide: (DriveFolder) -> Unit,
    onToggleLock: (DriveFolder) -> Unit,
    onMoveToCollection: (AlbumGridItem) -> Unit,
    onUngroupCollection: (AlbumGridItem.CollectionEntry) -> Unit,
    onToggleOfflineDrive: (DriveFolder) -> Unit,
    onUnpinDrive: (DriveFolder) -> Unit
) {
    val availableCollections = remember(allCollections, target) {
        when (target) {
            is AlbumGridItem.AlbumEntry -> allCollections
            is AlbumGridItem.CollectionEntry -> {
                val blocked = buildSet {
                    add(target.id)
                    val childrenByParent = allCollections.groupBy { it.parentCollectionId }
                    val queue = ArrayDeque(listOf(target.id))
                    while (queue.isNotEmpty()) {
                        val curr = queue.removeFirst()
                        for (child in childrenByParent[curr].orEmpty()) {
                            if (add(child.id)) queue.addLast(child.id)
                        }
                    }
                }
                allCollections.filter { it.id !in blocked }
            }
        }
    }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        containerColor = MaterialTheme.colorScheme.surfaceContainer,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(bottom = 18.dp)
        ) {
            // Header: rounded cover + title + subtitle
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(48.dp)
                        .clip(RoundedCornerShape(12.dp))
                ) {
                    when (target) {
                        is AlbumGridItem.AlbumEntry -> {
                            FolderCoverArtwork(
                                folder = target.folder.copy(isLocked = isLocked),
                                isUnmeteredWifi = isUnmeteredWifi,
                                showDriveBadge = !target.folder.isLocal,
                                modifier = Modifier.size(48.dp)
                            )
                        }
                        is AlbumGridItem.CollectionEntry -> {
                            CollectionCoverArtwork(
                                previewCovers = target.previewCovers,
                                hasDriveChild = target.hasDriveChild,
                                isUnmeteredWifi = isUnmeteredWifi,
                                cornerRadius = 12.dp,
                                modifier = Modifier.size(48.dp)
                            )
                        }
                    }
                }

                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = target.displayName,
                        style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    val subtitle = when (target) {
                        is AlbumGridItem.AlbumEntry -> {
                            val countText = "${target.folder.mediaCount} ${if (target.folder.mediaCount == 1) "item" else "items"}"
                            val loc = if (target.folder.isLocal) {
                                target.folder.relativePath?.takeIf { it.isNotBlank() } ?: "On device"
                            } else {
                                "Google Drive"
                            }
                            "$countText · $loc"
                        }
                        is AlbumGridItem.CollectionEntry -> {
                            "${target.childCount} ${if (target.childCount == 1) "album" else "albums"} · ${target.totalMediaCount} items"
                        }
                    }
                    Text(
                        text = subtitle,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }

            Spacer(Modifier.height(10.dp))

            when (target) {
                is AlbumGridItem.AlbumEntry -> {
                    val folder = target.folder
                    val isVirtual = isVirtualLocalBucketId(folder.id)

                    if (folder.isLocal && !isLocked && !isVirtual) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 16.dp, vertical = 4.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            QuickActionPill(
                                icon = Icons.AutoMirrored.Rounded.DriveFileMove,
                                label = "Move",
                                onClick = {
                                    onDismiss()
                                    onMoveMedia(folder)
                                },
                                modifier = Modifier.weight(1f)
                            )
                            QuickActionPill(
                                icon = Icons.Rounded.ContentCopy,
                                label = "Copy",
                                onClick = {
                                    onDismiss()
                                    onCopyMedia(folder)
                                },
                                modifier = Modifier.weight(1f)
                            )
                            QuickActionPill(
                                icon = Icons.Rounded.Edit,
                                label = "Rename",
                                onClick = {
                                    onDismiss()
                                    onRename(target)
                                },
                                modifier = Modifier.weight(1f)
                            )
                            QuickActionPill(
                                icon = Icons.Rounded.DeleteOutline,
                                label = "Delete",
                                tint = DestructiveCoralRed,
                                onClick = {
                                    onDismiss()
                                    onDeleteLocal(folder)
                                },
                                modifier = Modifier.weight(1f)
                            )
                        }
                        Spacer(Modifier.height(8.dp))
                    }

                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f))

                    if (folder.isLocal && !isLocked && !isVirtual) {
                        QuickSheetListItem(
                            icon = Icons.Rounded.Share,
                            label = "Share album",
                            onClick = {
                                onDismiss()
                                onShareLocal(folder)
                            }
                        )
                    }

                    if (!folder.isLocal && canToggleOffline) {
                        QuickSheetListItem(
                            icon = if (isDriveOfflinePinned) Icons.Rounded.CloudDone else Icons.Rounded.CloudDownload,
                            label = if (isDriveOfflinePinned) "Remove offline copies" else "Keep album offline",
                            onClick = {
                                onDismiss()
                                onToggleOfflineDrive(folder)
                            }
                        )
                    }

                    if (!isVirtual && availableCollections.isNotEmpty()) {
                        QuickSheetListItem(
                            icon = Icons.Rounded.DriveFileMove,
                            label = "Move to collection",
                            onClick = {
                                onDismiss()
                                onMoveToCollection(target)
                            }
                        )
                    }

                    QuickSheetListItem(
                        icon = if (isHidden) Icons.Rounded.Visibility else Icons.Rounded.VisibilityOff,
                        label = if (isHidden) "Unhide album" else "Hide album",
                        onClick = {
                            onDismiss()
                            onToggleHide(folder)
                        }
                    )

                    if (!isVirtual) {
                        QuickSheetListItem(
                            icon = if (isLocked) Icons.Rounded.LockOpen else Icons.Rounded.Lock,
                            label = if (isLocked) "Unlock album" else "Lock album",
                            onClick = {
                                onDismiss()
                                onToggleLock(folder)
                            }
                        )
                    }

                    if (!folder.isLocal && folder.isPinned) {
                        QuickSheetListItem(
                            icon = Icons.Rounded.DeleteOutline,
                            label = "Remove from gallery",
                            tint = DestructiveCoralRed,
                            onClick = {
                                onDismiss()
                                onUnpinDrive(folder)
                            }
                        )
                    }
                }

                is AlbumGridItem.CollectionEntry -> {
                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f))
                    QuickSheetListItem(
                        icon = Icons.Rounded.Edit,
                        label = "Rename collection",
                        onClick = {
                            onDismiss()
                            onRename(target)
                        }
                    )
                    if (availableCollections.isNotEmpty()) {
                        QuickSheetListItem(
                            icon = Icons.AutoMirrored.Rounded.DriveFileMove,
                            label = "Move to collection",
                            onClick = {
                                onDismiss()
                                onMoveToCollection(target)
                            }
                        )
                    }
                    QuickSheetListItem(
                        icon = Icons.Rounded.Unarchive,
                        label = "Ungroup collection",
                        onClick = {
                            onDismiss()
                            onUngroupCollection(target)
                        }
                    )
                }
            }
        }
    }
}

@Composable
private fun QuickActionPill(
    icon: ImageVector,
    label: String,
    tint: Color = MaterialTheme.colorScheme.onSurface,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        modifier = modifier
            .clip(RoundedCornerShape(18.dp))
            .oneUiClickable(pressedScale = 0.92f, onClick = onClick)
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(5.dp),
            modifier = Modifier.padding(vertical = 12.dp, horizontal = 4.dp)
        ) {
            Icon(
                imageVector = icon,
                contentDescription = label,
                tint = tint,
                modifier = Modifier.size(21.dp)
            )
            Text(
                text = label,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                color = tint,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun QuickSheetListItem(
    icon: ImageVector,
    label: String,
    tint: Color = MaterialTheme.colorScheme.onSurface,
    onClick: () -> Unit
) {
    ListItem(
        headlineContent = {
            Text(
                text = label,
                color = tint,
                style = MaterialTheme.typography.bodyLarge
            )
        },
        leadingContent = {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = if (tint == DestructiveCoralRed) DestructiveCoralRed else MaterialTheme.colorScheme.onSurfaceVariant
            )
        },
        colors = ListItemDefaults.colors(containerColor = Color.Transparent),
        modifier = Modifier.clickable(onClick = onClick)
    )
}
