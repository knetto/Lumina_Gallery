package com.luminagallery.drive.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.DriveFileMove
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.CreateNewFolder
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.DriveFileMove
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.LockOpen
import androidx.compose.material.icons.rounded.MoreVert
import androidx.compose.material.icons.rounded.MoveUp
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Unarchive
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.luminagallery.drive.domain.model.AlbumGridItem
import com.luminagallery.drive.domain.model.DriveFolder

internal data class AlbumSelectionCapabilities(
    val unlockedLocalAlbums: List<DriveFolder>,
    val selectedAlbums: List<DriveFolder>,
    val singleAlbum: DriveFolder?,
    val singleCollection: AlbumGridItem.CollectionEntry?,
    val canMoveMedia: Boolean,
    val canCopyMedia: Boolean,
    val canDeleteLocal: Boolean,
    val canShareLocal: Boolean,
    val canRenameLocal: Boolean,
    val canRenameCollection: Boolean,
    val canGroup: Boolean,
    val canMoveOut: Boolean,
    val canMoveToCollection: Boolean,
    val canUngroup: Boolean,
    val canHide: Boolean,
    val allSelectedHidden: Boolean,
    val canLockOrUnlock: Boolean,
    val singleAlbumIsLocked: Boolean,
    val canRemoveDrive: Boolean
) {
    val canRename: Boolean get() = canRenameLocal || canRenameCollection

    companion object {
        fun from(
            selectedItems: List<AlbumGridItem>,
            inCollection: Boolean,
            hasMoveToCollectionTargets: Boolean,
            hiddenAlbumIds: Set<String> = emptySet(),
            lockedAlbumIds: Set<String> = emptySet()
        ): AlbumSelectionCapabilities {
            val albumEntries = selectedItems.filterIsInstance<AlbumGridItem.AlbumEntry>()
            val selectedAlbums = albumEntries.map { it.folder }
            val isAlbumLocked: (DriveFolder) -> Boolean = { folder ->
                folder.isLocked || folder.id in lockedAlbumIds
            }
            val unlockedLocalAlbums = selectedAlbums.filter { folder ->
                folder.isLocal && !isAlbumLocked(folder) && !isVirtualLocalBucketId(folder.id)
            }
            val singleAlbum = if (selectedItems.size == 1) selectedAlbums.singleOrNull() else null
            val singleCollection = selectedItems.singleOrNull() as? AlbumGridItem.CollectionEntry
            val singleAlbumLocked = singleAlbum != null && isAlbumLocked(singleAlbum)
            val singleIsVirtual = singleAlbum != null && isVirtualLocalBucketId(singleAlbum.id)

            return AlbumSelectionCapabilities(
                unlockedLocalAlbums = unlockedLocalAlbums,
                selectedAlbums = selectedAlbums,
                singleAlbum = singleAlbum,
                singleCollection = singleCollection,
                canMoveMedia = unlockedLocalAlbums.isNotEmpty(),
                canCopyMedia = unlockedLocalAlbums.isNotEmpty(),
                canDeleteLocal = unlockedLocalAlbums.isNotEmpty(),
                canShareLocal = unlockedLocalAlbums.isNotEmpty(),
                canRenameLocal = singleAlbum != null && singleAlbum.isLocal && !singleAlbumLocked && !singleIsVirtual,
                canRenameCollection = singleCollection != null,
                canGroup = selectedItems.size >= 2,
                canMoveOut = inCollection && selectedItems.isNotEmpty(),
                canMoveToCollection = selectedItems.isNotEmpty() && hasMoveToCollectionTargets,
                canUngroup = singleCollection != null,
                canHide = selectedAlbums.isNotEmpty(),
                allSelectedHidden = selectedAlbums.isNotEmpty() && selectedAlbums.all { it.id in hiddenAlbumIds },
                canLockOrUnlock = singleAlbum != null && !singleIsVirtual,
                singleAlbumIsLocked = singleAlbumLocked,
                canRemoveDrive = selectedAlbums.any { !it.isLocal }
            )
        }
    }
}

private data class AlbumBarAction(
    val icon: ImageVector,
    val label: String,
    val overflowLabel: String = label,
    val tint: Color? = null,
    val isPrimary: Boolean = false,
    val onClick: () -> Unit
)

/**
 * Samsung One UI floating bottom action bar shown when one or more Albums / Collections
 * are selected by long-pressing.
 */
@Composable
fun AlbumSelectionActionBar(
    visible: Boolean,
    selectedCount: Int,
    canGroup: Boolean,
    canMoveOut: Boolean,
    canMoveIntoExisting: Boolean,
    canRename: Boolean,
    canUngroup: Boolean,
    canRemoveDrive: Boolean,
    onGroup: () -> Unit,
    onMoveOut: () -> Unit,
    onMoveIntoExisting: () -> Unit,
    onRename: () -> Unit,
    onUngroup: () -> Unit,
    onRemoveDrive: () -> Unit,
    onClear: () -> Unit,
    modifier: Modifier = Modifier,
    canMoveMedia: Boolean = false,
    canCopyMedia: Boolean = false,
    canDeleteLocal: Boolean = false,
    canShareLocal: Boolean = false,
    canHide: Boolean = false,
    isHiddenSelection: Boolean = false,
    canLockOrUnlock: Boolean = false,
    isLockedSelection: Boolean = false,
    onMoveMedia: () -> Unit = {},
    onCopyMedia: () -> Unit = {},
    onDeleteLocal: () -> Unit = {},
    onShareLocal: () -> Unit = {},
    onToggleHide: () -> Unit = {},
    onToggleLock: () -> Unit = {}
) {
    var overflowExpanded by remember { mutableStateOf(false) }

    AnimatedVisibility(
        visible = visible,
        enter = slideInVertically(
            animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
            initialOffsetY = { it }
        ) + fadeIn(),
        exit = slideOutVertically(targetOffsetY = { it }) + fadeOut(),
        modifier = modifier
    ) {
        val errorColor = MaterialTheme.colorScheme.error
        val primaryColor = MaterialTheme.colorScheme.primary
        val actions = buildList {
            if (canMoveMedia || canCopyMedia || canDeleteLocal) {
                if (canMoveMedia) {
                    add(
                        AlbumBarAction(
                            icon = Icons.AutoMirrored.Rounded.DriveFileMove,
                            label = "Move",
                            overflowLabel = "Move items to album",
                            onClick = onMoveMedia
                        )
                    )
                }
                if (canCopyMedia) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.ContentCopy,
                            label = "Copy",
                            overflowLabel = "Copy items to album",
                            onClick = onCopyMedia
                        )
                    )
                }
                if (canDeleteLocal) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.DeleteOutline,
                            label = "Delete",
                            overflowLabel = "Delete album",
                            tint = errorColor,
                            onClick = onDeleteLocal
                        )
                    )
                }
                if (canGroup) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.CreateNewFolder,
                            label = "Group",
                            overflowLabel = "Group into collection",
                            isPrimary = true,
                            onClick = onGroup
                        )
                    )
                }
                if (canRename) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.Edit,
                            label = "Rename",
                            overflowLabel = "Rename album",
                            onClick = onRename
                        )
                    )
                }
                if (canShareLocal) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.Share,
                            label = "Share",
                            overflowLabel = "Share album",
                            onClick = onShareLocal
                        )
                    )
                }
                if (canMoveOut) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.MoveUp,
                            label = "Move out",
                            overflowLabel = "Move out of collection",
                            onClick = onMoveOut
                        )
                    )
                }
                if (canMoveIntoExisting) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.DriveFileMove,
                            label = "Collect",
                            overflowLabel = "Move to collection",
                            onClick = onMoveIntoExisting
                        )
                    )
                }
                if (canHide) {
                    add(
                        AlbumBarAction(
                            icon = if (isHiddenSelection) Icons.Rounded.Visibility else Icons.Rounded.VisibilityOff,
                            label = if (isHiddenSelection) "Unhide" else "Hide",
                            overflowLabel = if (isHiddenSelection) "Unhide album" else "Hide album",
                            onClick = onToggleHide
                        )
                    )
                }
                if (canLockOrUnlock) {
                    add(
                        AlbumBarAction(
                            icon = if (isLockedSelection) Icons.Rounded.LockOpen else Icons.Rounded.Lock,
                            label = if (isLockedSelection) "Unlock" else "Lock",
                            overflowLabel = if (isLockedSelection) "Unlock album" else "Lock album",
                            onClick = onToggleLock
                        )
                    )
                }
                if (canUngroup) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.Unarchive,
                            label = "Ungroup",
                            overflowLabel = "Ungroup collection",
                            onClick = onUngroup
                        )
                    )
                }
                if (canRemoveDrive) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.DeleteOutline,
                            label = "Remove",
                            overflowLabel = "Remove Drive album",
                            tint = errorColor,
                            onClick = onRemoveDrive
                        )
                    )
                }
            } else {
                if (canLockOrUnlock && isLockedSelection) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.LockOpen,
                            label = "Unlock",
                            overflowLabel = "Unlock album",
                            isPrimary = true,
                            onClick = onToggleLock
                        )
                    )
                }
                if (canGroup) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.CreateNewFolder,
                            label = "Group",
                            overflowLabel = "Group into collection",
                            isPrimary = true,
                            onClick = onGroup
                        )
                    )
                }
                if (canMoveOut) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.MoveUp,
                            label = "Move out",
                            overflowLabel = "Move out of collection",
                            onClick = onMoveOut
                        )
                    )
                }
                if (canMoveIntoExisting) {
                    add(
                        AlbumBarAction(
                            icon = Icons.AutoMirrored.Rounded.DriveFileMove,
                            label = "Move",
                            overflowLabel = "Move to collection",
                            onClick = onMoveIntoExisting
                        )
                    )
                }
                if (canRename) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.Edit,
                            label = "Rename",
                            overflowLabel = "Rename",
                            onClick = onRename
                        )
                    )
                }
                if (canUngroup) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.Unarchive,
                            label = "Ungroup",
                            overflowLabel = "Ungroup collection",
                            onClick = onUngroup
                        )
                    )
                }
                if (canRemoveDrive) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.DeleteOutline,
                            label = "Remove",
                            overflowLabel = "Remove Drive album",
                            tint = errorColor,
                            onClick = onRemoveDrive
                        )
                    )
                }
                if (canHide) {
                    add(
                        AlbumBarAction(
                            icon = if (isHiddenSelection) Icons.Rounded.Visibility else Icons.Rounded.VisibilityOff,
                            label = if (isHiddenSelection) "Unhide" else "Hide",
                            overflowLabel = if (isHiddenSelection) "Unhide album" else "Hide album",
                            onClick = onToggleHide
                        )
                    )
                }
                if (canLockOrUnlock && !isLockedSelection) {
                    add(
                        AlbumBarAction(
                            icon = Icons.Rounded.Lock,
                            label = "Lock",
                            overflowLabel = "Lock album",
                            onClick = onToggleLock
                        )
                    )
                }
            }
        }

        val maxInline = if (actions.size <= 4) 4 else 3
        val inlineActions = actions.take(maxInline)
        val overflowActions = actions.drop(maxInline)

        GlassSurface(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 14.dp, vertical = 12.dp),
            shape = RoundedCornerShape(28.dp),
            containerColor = MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.96f)
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 8.dp, vertical = 10.dp),
                horizontalArrangement = Arrangement.SpaceEvenly,
                verticalAlignment = Alignment.CenterVertically
            ) {
                AlbumActionButton(
                    icon = Icons.Rounded.Close,
                    label = "$selectedCount",
                    onClick = onClear
                )
                inlineActions.forEach { action ->
                    val tint = action.tint ?: if (action.isPrimary) primaryColor else MaterialTheme.colorScheme.onSurface
                    AlbumActionButton(
                        icon = action.icon,
                        label = action.label,
                        tint = tint,
                        onClick = action.onClick
                    )
                }
                if (overflowActions.isNotEmpty()) {
                    Box {
                        AlbumActionButton(
                            icon = Icons.Rounded.MoreVert,
                            label = "More",
                            onClick = { overflowExpanded = true }
                        )
                        DropdownMenu(
                            expanded = overflowExpanded,
                            onDismissRequest = { overflowExpanded = false },
                            shape = RoundedCornerShape(22.dp),
                            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh
                        ) {
                            overflowActions.forEach { action ->
                                val itemTint = action.tint ?: MaterialTheme.colorScheme.onSurface
                                DropdownMenuItem(
                                    text = {
                                        Text(
                                            text = action.overflowLabel,
                                            color = itemTint
                                        )
                                    },
                                    leadingIcon = {
                                        Icon(
                                            imageVector = action.icon,
                                            contentDescription = null,
                                            tint = action.tint ?: MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                    },
                                    onClick = {
                                        overflowExpanded = false
                                        action.onClick()
                                    }
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun AlbumActionButton(
    icon: ImageVector,
    label: String,
    tint: Color = MaterialTheme.colorScheme.onSurface,
    onClick: () -> Unit
) {
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(3.dp),
        modifier = Modifier
            .clip(RoundedCornerShape(14.dp))
            .oneUiClickable(pressedScale = 0.88f, hoveredScale = 1.04f, onClick = onClick)
            .padding(horizontal = 8.dp, vertical = 4.dp)
    ) {
        Icon(
            imageVector = icon,
            contentDescription = label,
            tint = tint,
            modifier = Modifier.size(21.dp)
        )
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = tint,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}
