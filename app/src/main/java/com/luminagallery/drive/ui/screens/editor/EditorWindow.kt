package com.luminagallery.drive.ui.screens.editor

import androidx.compose.runtime.*
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.core.view.WindowCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.ui.components.SecureWindowEffect
import com.luminagallery.drive.ui.components.findActivity
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Light status bar icons on the dark editor, and no screenshots for locked media.
 * Returns whether the item is private.
 */
@Composable
internal fun editorWindow(itemId: String, sourceUri: String, isLocal: Boolean, isLocked: Boolean): Boolean {
    val container = LocalAppContainer.current
    val context = LocalContext.current
    val view = LocalView.current
    val lockedAlbumIds by container.galleryExtrasRepository.lockedAlbumIdsFlow
        .collectAsStateWithLifecycle(initialValue = container.galleryExtrasRepository.latestLockedAlbumIds)
    var inLockedAlbum by remember(itemId) { mutableStateOf(false) }
    LaunchedEffect(itemId, lockedAlbumIds, isLocal) {
        inLockedAlbum = lockedAlbumIds.isNotEmpty() && withContext(Dispatchers.IO) {
            val locked = container.galleryRepository.expandBlockedFolderIds(lockedAlbumIds)
            val item = if (isLocal) container.localMediaRepository.getCachedAllMedia().firstOrNull { it.id == itemId }
            else container.galleryRepository.getItemById(itemId)
            item?.parentId != null && item.parentId in locked
        }
    }
    val private = isLocked || inLockedAlbum || sourceUri.startsWith("file://")
    SecureWindowEffect(enabled = private)

    DisposableEffect(view) {
        val controller = context.findActivity()?.window?.let { WindowCompat.getInsetsController(it, view) }
        val lightStatus = controller?.isAppearanceLightStatusBars
        val lightNav = controller?.isAppearanceLightNavigationBars
        controller?.isAppearanceLightStatusBars = false
        controller?.isAppearanceLightNavigationBars = false
        onDispose {
            if (lightStatus != null) controller.isAppearanceLightStatusBars = lightStatus
            if (lightNav != null) controller.isAppearanceLightNavigationBars = lightNav
        }
    }
    return private
}
