package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.AlbumCollectionEntity
import com.luminagallery.drive.domain.model.AlbumGridItem
import com.luminagallery.drive.domain.model.DriveFolder
import com.luminagallery.drive.domain.model.SidebarAlbumNode
import com.luminagallery.drive.ui.components.VisualAlbumPickerMath
import com.luminagallery.drive.ui.components.VisualPickerTile
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VisualAlbumPickerTest {

    private fun localFolder(
        id: String,
        name: String,
        isLocked: Boolean = false,
        mediaCount: Int = 12
    ): DriveFolder = DriveFolder(
        id = id,
        name = name,
        parentId = null,
        mediaCount = mediaCount,
        subfolderCount = 0,
        coverThumbnailLink = null,
        coverItemId = null,
        modifiedTimeEpochMs = 0L,
        isLocal = true,
        isLocked = isLocked,
        relativePath = "DCIM/$name/"
    )

    private fun driveFolder(id: String, name: String): DriveFolder = DriveFolder(
        id = id,
        name = name,
        parentId = null,
        mediaCount = 30,
        subfolderCount = 0,
        coverThumbnailLink = null,
        coverItemId = null,
        modifiedTimeEpochMs = 0L,
        isLocal = false
    )

    private fun colNode(
        id: String,
        name: String,
        parentId: String? = null,
        children: List<SidebarAlbumNode> = emptyList()
    ): SidebarAlbumNode = SidebarAlbumNode(
        gridItem = AlbumGridItem.CollectionEntry(
            id = id,
            name = name,
            parentCollectionId = parentId,
            childCount = children.size,
            totalMediaCount = 100,
            previewCovers = emptyList(),
            hasDriveChild = false,
            sortOrder = 0
        ),
        children = children
    )

    private fun albNode(folder: DriveFolder): SidebarAlbumNode = SidebarAlbumNode(
        gridItem = AlbumGridItem.AlbumEntry(folder, sortOrder = 0),
        children = emptyList()
    )

    @Test
    fun localMediaPicker_filtersDriveAndLockedAndKeepsReachableCollections() {
        val camera = localFolder("local_cam", "Camera")
        val locked = localFolder("local_secret", "Secret", isLocked = true)
        val italy = localFolder("local_italy", "Italy")
        val spain = localFolder("local_spain", "Spain")
        val driveOnly = driveFolder("drv_1", "Cloud Backup")

        val tree = listOf(
            albNode(camera),
            albNode(locked),
            albNode(driveOnly),
            colNode(
                id = "col_trips",
                name = "Trips",
                children = listOf(
                    colNode(
                        id = "col_2025",
                        name = "2025",
                        parentId = "col_trips",
                        children = listOf(albNode(italy), albNode(spain))
                    )
                )
            ),
            colNode(
                id = "col_cloud",
                name = "Drive Only Group",
                children = listOf(albNode(driveOnly))
            )
        )

        // Root level: keeps Camera (marked current source) + Trips (2 reachable local albums),
        // skips Locked, Drive album, and Drive-only collection!
        val root = VisualAlbumPickerMath.buildLocalMediaPickerLevel(
            sidebarTree = tree,
            fallbackLocalAlbums = emptyList(),
            currentCollectionId = null,
            excludeAlbumIds = setOf("local_cam"),
            searchQuery = ""
        )
        assertNull(root.currentCollectionId)
        assertEquals(2, root.tiles.size)
        val camTile = root.tiles[0] as VisualPickerTile.LocalAlbumTile
        assertEquals("local_cam", camTile.folder.id)
        assertTrue(camTile.isCurrentSource)
        val tripsTile = root.tiles[1] as VisualPickerTile.CollectionTile
        assertEquals("col_trips", tripsTile.entry.id)
        assertEquals(2, tripsTile.reachableAlbumCount)

        // Drill into nested Trips -> 2025: verifies breadcrumbs and visible albums
        val nested = VisualAlbumPickerMath.buildLocalMediaPickerLevel(
            sidebarTree = tree,
            fallbackLocalAlbums = emptyList(),
            currentCollectionId = "col_2025",
            excludeAlbumIds = setOf("local_cam"),
            searchQuery = ""
        )
        assertEquals("col_2025", nested.currentCollectionId)
        assertEquals(listOf("Trips", "2025"), nested.breadcrumbs.map { it.name })
        assertEquals(listOf("Italy", "Spain"), nested.tiles.map { (it as VisualPickerTile.LocalAlbumTile).folder.name })

        // Cross-hierarchy search finds nested Italy with breadcrumb path hint and skips excluded Camera
        val search = VisualAlbumPickerMath.buildLocalMediaPickerLevel(
            sidebarTree = tree,
            fallbackLocalAlbums = emptyList(),
            currentCollectionId = null,
            excludeAlbumIds = setOf("local_cam"),
            searchQuery = "ital"
        )
        assertTrue(search.isSearchActive)
        assertEquals(1, search.tiles.size)
        val found = search.tiles.single() as VisualPickerTile.LocalAlbumTile
        assertEquals("Italy", found.folder.name)
        assertEquals("Trips › 2025", found.pathHint)
    }

    @Test
    fun localMediaPicker_usesFallbackLocalAlbumsWhenSidebarTreeNotYetEmitted() {
        val cam = localFolder("local_cam", "Camera")
        val dl = localFolder("local_dl", "Downloads")
        val root = VisualAlbumPickerMath.buildLocalMediaPickerLevel(
            sidebarTree = emptyList(),
            fallbackLocalAlbums = listOf(cam, dl),
            currentCollectionId = null,
            excludeAlbumIds = emptySet(),
            searchQuery = ""
        )
        assertEquals(2, root.tiles.size)
        assertEquals(listOf("Camera", "Downloads"), root.tiles.map { (it as VisualPickerTile.LocalAlbumTile).folder.name })
    }

    @Test
    fun collectionMovePicker_blocksSelfAndDescendantsAndSupportsMoveHereAndRoot() {
        val allEntities = listOf(
            AlbumCollectionEntity("c_trips", "Trips", parentCollectionId = null, createdAtEpochMs = 1L),
            AlbumCollectionEntity("c_2025", "2025", parentCollectionId = "c_trips", createdAtEpochMs = 2L),
            AlbumCollectionEntity("c_summer", "Summer", parentCollectionId = "c_2025", createdAtEpochMs = 3L),
            AlbumCollectionEntity("c_work", "Work", parentCollectionId = null, createdAtEpochMs = 4L)
        )
        val blocked = VisualAlbumPickerMath.computeBlockedCollectionIds(allEntities, setOf("c_trips"))
        assertEquals(setOf("c_trips", "c_2025", "c_summer"), blocked)
        assertFalse("c_work" in blocked)

        val workAlbum = localFolder("local_docs", "Docs")
        val tree = listOf(
            colNode(
                id = "c_trips",
                name = "Trips",
                children = listOf(
                    colNode(
                        id = "c_2025",
                        name = "2025",
                        parentId = "c_trips",
                        children = listOf(
                            colNode(id = "c_summer", name = "Summer", parentId = "c_2025")
                        )
                    )
                )
            ),
            colNode(
                id = "c_work",
                name = "Work",
                children = listOf(albNode(workAlbum))
            )
        )

        // Parent lookup finds nested album parent cleanly
        assertEquals("c_work", VisualAlbumPickerMath.findParentCollectionId(tree, "local_docs"))
        assertEquals("c_2025", VisualAlbumPickerMath.findParentCollectionId(tree, "c_summer"))
        assertNull(VisualAlbumPickerMath.findParentCollectionId(tree, "c_work"))

        // Opening Work while moving an item from c_trips: can confirm "Move here" into Work,
        // and sees Docs as visual context album!
        val insideWork = VisualAlbumPickerMath.buildCollectionMovePickerLevel(
            sidebarTree = tree,
            currentCollectionId = "c_work",
            currentParentCollectionId = "c_trips",
            blockedCollectionIds = blocked,
            allowMoveToRoot = true,
            searchQuery = ""
        )
        assertTrue(insideWork.canConfirmCurrentFolder)
        assertEquals("Work", insideWork.currentFolderName)
        assertEquals(listOf("Docs"), insideWork.contextAlbums.map { it.displayName })

        // At Root while moving from c_trips with allowMoveToRoot = true: can confirm moving to Albums!
        val atRootFromSub = VisualAlbumPickerMath.buildCollectionMovePickerLevel(
            sidebarTree = tree,
            currentCollectionId = null,
            currentParentCollectionId = "c_trips",
            blockedCollectionIds = blocked,
            allowMoveToRoot = true,
            searchQuery = ""
        )
        assertTrue(atRootFromSub.canConfirmCurrentFolder)
        assertEquals("Albums", atRootFromSub.currentFolderName)
        assertTrue(atRootFromSub.collections.first { it.entry.id == "c_trips" }.isBlocked)
        assertFalse(atRootFromSub.collections.first { it.entry.id == "c_work" }.isBlocked)

        // At Root while moving a top-level album (already at root): cannot confirm root ("no-op")
        val atRootAlready = VisualAlbumPickerMath.buildCollectionMovePickerLevel(
            sidebarTree = tree,
            currentCollectionId = null,
            currentParentCollectionId = null,
            blockedCollectionIds = emptySet(),
            allowMoveToRoot = false,
            searchQuery = ""
        )
        assertFalse(atRootAlready.canConfirmCurrentFolder)
    }
}
