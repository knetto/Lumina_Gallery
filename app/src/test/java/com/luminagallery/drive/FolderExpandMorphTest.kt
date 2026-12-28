package com.luminagallery.drive

import androidx.compose.ui.geometry.Rect
import com.luminagallery.drive.data.local.dao.LightFolderRow
import com.luminagallery.drive.data.local.dao.ParentCoverSummaryRow
import com.luminagallery.drive.data.local.entity.AlbumCollectionEntity
import com.luminagallery.drive.data.local.entity.AlbumLayoutEntity
import com.luminagallery.drive.data.repository.AlbumOrganizationRepository
import com.luminagallery.drive.data.repository.GalleryRepository
import com.luminagallery.drive.domain.model.AlbumCoverGridMath
import com.luminagallery.drive.domain.model.AlbumCoverPreview
import com.luminagallery.drive.domain.model.AlbumGridItem
import com.luminagallery.drive.domain.model.AlbumSortMode
import com.luminagallery.drive.domain.model.DriveFolder
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.ui.components.AlbumTransitionOriginTracker
import com.luminagallery.drive.ui.components.CollageMorphMath
import com.luminagallery.drive.ui.components.HyperOsAlbumMorphMath
import com.luminagallery.drive.ui.components.LuminaStaggerMath
import com.luminagallery.drive.ui.components.shouldBlockInvisibleOpenMorphClicks
import com.luminagallery.drive.ui.components.shouldBypassMorphContentHitTest
import com.luminagallery.drive.ui.navigation.isNavigationSourceRouteActive
import com.luminagallery.drive.ui.screens.folder.SidebarNavigationMath
import com.luminagallery.drive.ui.screens.folder.SidebarStaggerMath
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FolderExpandMorphTest {

    // --- 1. CollageMorphMath geometry ---

    @Test
    fun collageMorphMath_tileSourceRect_matchesSplitLayoutsWithGap() {
        val box = Rect(100f, 200f, 304f, 404f) // 204x204 square
        val gap = 4f

        // 1-tile fills the entire cover
        assertEquals(box, CollageMorphMath.tileSourceRect(box, index = 0, count = 1, gapPx = gap))

        // 2-tile: 50/50 vertical split with 4px gap
        val t2a = CollageMorphMath.tileSourceRect(box, index = 0, count = 2, gapPx = gap)
        val t2b = CollageMorphMath.tileSourceRect(box, index = 1, count = 2, gapPx = gap)
        assertEquals(100f, t2a.left, 0.01f)
        assertEquals(200f, t2a.right, 0.01f)
        assertEquals(204f, t2b.left, 0.01f)
        assertEquals(304f, t2b.right, 0.01f)
        assertEquals(box.top, t2a.top, 0.01f)
        assertEquals(box.bottom, t2a.bottom, 0.01f)
        assertEquals(gap, t2b.left - t2a.right, 0.01f)

        // 3-tile: left full-height + right top/bottom stack
        val t3a = CollageMorphMath.tileSourceRect(box, index = 0, count = 3, gapPx = gap)
        val t3b = CollageMorphMath.tileSourceRect(box, index = 1, count = 3, gapPx = gap)
        val t3c = CollageMorphMath.tileSourceRect(box, index = 2, count = 3, gapPx = gap)
        assertEquals(box.height, t3a.height, 0.01f)
        assertEquals(100f, t3b.height, 0.01f)
        assertEquals(100f, t3c.height, 0.01f)
        assertEquals(gap, t3b.left - t3a.right, 0.01f)
        assertEquals(gap, t3c.top - t3b.bottom, 0.01f)

        // 4-tile: exact 2x2 grid
        val q0 = CollageMorphMath.tileSourceRect(box, index = 0, count = 4, gapPx = gap)
        val q1 = CollageMorphMath.tileSourceRect(box, index = 1, count = 4, gapPx = gap)
        val q2 = CollageMorphMath.tileSourceRect(box, index = 2, count = 4, gapPx = gap)
        val q3 = CollageMorphMath.tileSourceRect(box, index = 3, count = 4, gapPx = gap)
        assertEquals(100f, q0.width, 0.01f)
        assertEquals(100f, q0.height, 0.01f)
        assertEquals(gap, q1.left - q0.right, 0.01f)
        assertEquals(gap, q2.top - q0.bottom, 0.01f)
        assertEquals(q1.left, q3.left, 0.01f)
        assertEquals(q2.top, q3.top, 0.01f)
    }

    @Test
    fun collageMorphMath_tileCornersPx_interpolatesOuterAndInnerSeams() {
        // 4-tile collapsed (openProgress = 0): only outer corners rounded
        val tl0 = CollageMorphMath.tileCornersPx(0, 4, outerRadiusPx = 54f, openProgress = 0f, openRadiusPx = 54f)
        assertEquals(54f, tl0.topStart, 0.01f)
        assertEquals(0f, tl0.topEnd, 0.01f)
        assertEquals(0f, tl0.bottomEnd, 0.01f)
        assertEquals(0f, tl0.bottomStart, 0.01f)

        val br0 = CollageMorphMath.tileCornersPx(3, 4, outerRadiusPx = 54f, openProgress = 0f, openRadiusPx = 54f)
        assertEquals(0f, br0.topStart, 0.01f)
        assertEquals(54f, br0.bottomEnd, 0.01f)

        // 4-tile open (openProgress = 1): all 4 corners smoothly rounded to openRadiusPx
        val tl1 = CollageMorphMath.tileCornersPx(0, 4, outerRadiusPx = 54f, openProgress = 1f, openRadiusPx = 48f)
        assertEquals(48f, tl1.topStart, 0.01f)
        assertEquals(48f, tl1.topEnd, 0.01f)
        assertEquals(48f, tl1.bottomEnd, 0.01f)
        assertEquals(48f, tl1.bottomStart, 0.01f)

        // 2-tile left collapsed: left corners rounded, right seam flat
        val l2 = CollageMorphMath.tileCornersPx(0, 2, outerRadiusPx = 40f, openProgress = 0f, openRadiusPx = 40f)
        assertEquals(40f, l2.topStart, 0.01f)
        assertEquals(0f, l2.topEnd, 0.01f)
        assertEquals(0f, l2.bottomEnd, 0.01f)
        assertEquals(40f, l2.bottomStart, 0.01f)

        // 3-tile top-right collapsed: only top-right outer corner rounded
        val r3 = CollageMorphMath.tileCornersPx(1, 3, outerRadiusPx = 40f, openProgress = 0f, openRadiusPx = 40f)
        assertEquals(0f, r3.topStart, 0.01f)
        assertEquals(40f, r3.topEnd, 0.01f)
        assertEquals(0f, r3.bottomEnd, 0.01f)
        assertEquals(0f, r3.bottomStart, 0.01f)
    }

    @Test
    fun collageMorphMath_projectLocalRectThroughMorph_identityAndScaledPreview() {
        val full = Rect(0f, 0f, 1080f, 2400f)
        val child = Rect(48f, 320f, 360f, 632f)

        // Normal open/button-back: startFrame == contentFrame -> exact identity
        val id = CollageMorphMath.projectLocalRectThroughMorph(child, full, full, cropBias = 0f)
        assertEquals(child.left, id.left, 0.01f)
        assertEquals(child.top, id.top, 0.01f)
        assertEquals(child.right, id.right, 0.01f)
        assertEquals(child.bottom, id.bottom, 0.01f)

        // Shrunk predictive-back card preview (0.84x centered)
        val shrunk = Rect(86.4f, 192f, 993.6f, 2208f)
        val proj = CollageMorphMath.projectLocalRectThroughMorph(child, full, shrunk, cropBias = 0f)
        assertEquals(child.width * 0.84f, proj.width, 0.5f)
        assertEquals(child.height * 0.84f, proj.height, 0.5f)
        assertEquals(shrunk.left + child.left * 0.84f, proj.left, 0.5f)
        assertEquals(shrunk.top + child.top * 0.84f, proj.top, 0.5f)
    }

    // --- 2. AlbumTransitionOriginTracker strict bounds & child hiding ---

    @Test
    fun originTracker_strictScopedBoundsAndCollageChildHiding_areStrictlyScoped() {
        val tracker = AlbumTransitionOriginTracker()
        val childRect = Rect(40f, 250f, 340f, 550f)
        val otherRect = Rect(500f, 250f, 800f, 550f)

        // Record child inside screen A only
        val tokA = tracker.allocateBoundsToken()
        tracker.recordBounds("sub_1", childRect, 1080f, 2400f, scopeId = "screen_a", token = tokA)
        // Strict lookup on screen B returns null (never leaks screen A!)
        assertNull(tracker.strictScopedBoundsFor("screen_b", "sub_1"))
        assertEquals(childRect, tracker.strictScopedBoundsFor("screen_a", "sub_1"))

        // Watching child keys bumps boundsRevision only for matching (scope, key)
        val rev0 = tracker.boundsRevision
        tracker.watchChildKeys("col_entry", "screen_b", setOf("sub_1", "sub_2"))
        tracker.recordBounds("sub_1", otherRect, 1080f, 2400f, scopeId = "screen_a", token = tokA + 1)
        assertEquals(rev0, tracker.boundsRevision)
        tracker.recordBounds("sub_1", otherRect, 1080f, 2400f, scopeId = "screen_b", token = tokA + 2)
        assertEquals(rev0 + 1, tracker.boundsRevision)

        // Active collage child hiding is strictly scoped to the child screen
        tracker.setActiveCollageChildren("col_entry", "screen_b", setOf("sub_1", "sub_2"))
        assertTrue(tracker.isSourceHidden("screen_b", "sub_1"))
        assertFalse(tracker.isSourceHidden("screen_a", "sub_1"))
        assertFalse(tracker.isSourceHidden("screen_b", "sub_3"))

        tracker.clearActiveCollageChildren("col_entry")
        assertFalse(tracker.isSourceHidden("screen_b", "sub_1"))
    }

    // --- 3. LuminaStaggerMath initialDelayMs ---

    @Test
    fun staggerMath_appliesInitialDelayAndStepDelay() {
        assertEquals(105L, LuminaStaggerMath.computeDelayMs(index = 0, stepMs = 34L, maxSteps = 9, initialDelayMs = 105L))
        assertEquals(139L, LuminaStaggerMath.computeDelayMs(index = 1, stepMs = 34L, maxSteps = 9, initialDelayMs = 105L))
        assertEquals(411L, LuminaStaggerMath.computeDelayMs(index = 15, stepMs = 34L, maxSteps = 9, initialDelayMs = 105L))
        assertEquals(0L, LuminaStaggerMath.computeDelayMs(index = 0, stepMs = 22L, maxSteps = 7))
    }

    // --- 4. 2D spatial grid selection & radial wave ---

    @Test
    fun albumCoverGridMath_selectsVisualTopLeft2x2BlockWithoutXCrossing() {
        assertEquals(emptyList<Int>(), AlbumCoverGridMath.selectSpatialCoverIndices(0, 3))
        assertEquals(listOf(0), AlbumCoverGridMath.selectSpatialCoverIndices(1, 3))
        assertEquals(listOf(0, 1), AlbumCoverGridMath.selectSpatialCoverIndices(2, 3))
        assertEquals(listOf(0, 1, 2), AlbumCoverGridMath.selectSpatialCoverIndices(3, 3))
        // Zomervakanties screenshot: 9 items in 3 columns -> [0, 1, 3, 4] (top-left 2x2!)
        assertEquals(listOf(0, 1, 3, 4), AlbumCoverGridMath.selectSpatialCoverIndices(9, 3))
        assertEquals(listOf(0, 1, 3, 4), AlbumCoverGridMath.selectSpatialCoverIndices(5, 3))
        // 4 items in 3 columns: Row 0 Col 0/1 + Row 1 Col 0 straight, Col 2 fills BR
        assertEquals(listOf(0, 1, 3, 2), AlbumCoverGridMath.selectSpatialCoverIndices(4, 3))
        // 2-column grid -> [0, 1, 2, 3]
        assertEquals(listOf(0, 1, 2, 3), AlbumCoverGridMath.selectSpatialCoverIndices(6, 2))
        // 4-column grid -> [0, 1, 4, 5]
        assertEquals(listOf(0, 1, 4, 5), AlbumCoverGridMath.selectSpatialCoverIndices(8, 4))

        // Radial wave around the 2x2 hero block on a 3-column grid
        assertEquals(0, AlbumCoverGridMath.computeLeftoverWaveIndex(gridIndex = 2, columns = 3)) // (0,2)
        assertEquals(0, AlbumCoverGridMath.computeLeftoverWaveIndex(gridIndex = 6, columns = 3)) // (2,0)
        assertEquals(1, AlbumCoverGridMath.computeLeftoverWaveIndex(gridIndex = 5, columns = 3)) // (1,2)
        assertEquals(1, AlbumCoverGridMath.computeLeftoverWaveIndex(gridIndex = 7, columns = 3)) // (2,1)
        assertEquals(2, AlbumCoverGridMath.computeLeftoverWaveIndex(gridIndex = 8, columns = 3)) // (2,2)
    }

    @Test
    fun originTracker_drawPhaseHidePredicate_worksWithoutPerFrameStateMutation() {
        val tracker = AlbumTransitionOriginTracker()
        var hideNow = false
        tracker.setActiveCollageChildren(
            entryId = "col_entry",
            scopeId = "col_screen",
            keys = setOf("a", "b"),
            drawPhaseHidePredicate = { key -> hideNow && key == "a" }
        )
        assertFalse(tracker.isSourceHidden("col_screen", "a"))
        hideNow = true
        assertTrue(tracker.isSourceHidden("col_screen", "a"))
        assertFalse(tracker.isSourceHidden("col_screen", "b"))
        assertFalse(tracker.isSourceHidden("other_screen", "a"))
        tracker.clearActiveCollageChildren("col_entry")
        assertFalse(tracker.isSourceHidden("col_screen", "a"))
    }

    // --- 5. Collection cover order matches visual 2x2 block across sort modes & column counts ---

    @Test
    fun collectionCoverOrder_matchesVisual2x2BlockAcrossAllSortModesAndColumnCounts() {
        val localAlbums = listOf(
            DriveFolder(
                id = "loc_z", parentId = null, name = "Zoo", subfolderCount = 0, mediaCount = 10,
                coverThumbnailLink = "u_zoo", coverItemId = "img_zoo", modifiedTimeEpochMs = 100L, isLocal = true
            ),
            DriveFolder(
                id = "loc_locked", parentId = null, name = "Aaa Locked", subfolderCount = 0, mediaCount = 999,
                coverThumbnailLink = "u_lock", coverItemId = "img_lock", modifiedTimeEpochMs = 9999L, isLocal = true, isLocked = true
            ),
            DriveFolder(
                id = "loc_b", parentId = null, name = "Beach", subfolderCount = 0, mediaCount = 50,
                coverThumbnailLink = "u_beach", coverItemId = "img_beach", modifiedTimeEpochMs = 300L, isLocal = true
            ),
            DriveFolder(
                id = "loc_c", parentId = null, name = "Camp", subfolderCount = 0, mediaCount = 30,
                coverThumbnailLink = "u_camp", coverItemId = "img_camp", modifiedTimeEpochMs = 400L, isLocal = true
            ),
            DriveFolder(
                id = "loc_d", parentId = null, name = "Dunes", subfolderCount = 0, mediaCount = 40,
                coverThumbnailLink = "u_dunes", coverItemId = "img_dunes", modifiedTimeEpochMs = 600L, isLocal = true
            )
        )
        val driveAlbums = listOf(
            DriveFolder(
                id = "drv_m", parentId = null, name = "Mountain", subfolderCount = 2, mediaCount = 25,
                coverThumbnailLink = "u_mtn_new", coverItemId = "img_mtn_new", modifiedTimeEpochMs = 500L, isLocal = false,
                previewCovers = listOf(
                    AlbumCoverPreview("img_mtn_sub_a", "u_mtn_a", isLocal = false, sourceAlbumId = "sub_a"),
                    AlbumCoverPreview("img_mtn_sub_b", "u_mtn_b", isLocal = false, sourceAlbumId = "sub_b")
                )
            ),
            DriveFolder(
                id = "drv_a", parentId = null, name = "Alps", subfolderCount = 0, mediaCount = 5,
                coverThumbnailLink = "u_alps", coverItemId = "img_alps", modifiedTimeEpochMs = 200L, isLocal = false
            )
        )
        val collections = listOf(
            AlbumCollectionEntity(id = "col_root", name = "Trips", parentCollectionId = null, createdAtEpochMs = 1L),
            AlbumCollectionEntity(id = "col_sub", name = "City", parentCollectionId = "col_root", createdAtEpochMs = 2L)
        )
        val layouts = listOf(
            AlbumLayoutEntity("loc_z", AlbumGridItem.KIND_LOCAL, "col_root", sortOrder = 0),
            AlbumLayoutEntity("col_sub", AlbumGridItem.KIND_COLLECTION, "col_root", sortOrder = 1),
            AlbumLayoutEntity("drv_m", AlbumGridItem.KIND_DRIVE, "col_root", sortOrder = 2),
            AlbumLayoutEntity("loc_locked", AlbumGridItem.KIND_LOCAL, "col_root", sortOrder = 3),
            AlbumLayoutEntity("loc_b", AlbumGridItem.KIND_LOCAL, "col_root", sortOrder = 4),
            AlbumLayoutEntity("loc_c", AlbumGridItem.KIND_LOCAL, "col_root", sortOrder = 5),
            AlbumLayoutEntity("loc_d", AlbumGridItem.KIND_LOCAL, "col_root", sortOrder = 6),
            AlbumLayoutEntity("drv_a", AlbumGridItem.KIND_DRIVE, "col_sub", sortOrder = 0)
        )

        for (cols in listOf(2, 3, 4)) {
            for (mode in AlbumSortMode.entries) {
                val rootGrid = AlbumOrganizationRepository.computeGridForParent(
                    targetParentId = null,
                    localAlbums = localAlbums,
                    driveRoots = driveAlbums,
                    collections = collections,
                    layouts = layouts,
                    sortMode = mode,
                    gridColumns = cols
                )
                val trips = rootGrid.filterIsInstance<AlbumGridItem.CollectionEntry>().single { it.id == "col_root" }
                val insideGrid = AlbumOrganizationRepository.computeGridForParent(
                    targetParentId = "col_root",
                    localAlbums = localAlbums,
                    driveRoots = driveAlbums,
                    collections = collections,
                    layouts = layouts,
                    sortMode = mode,
                    gridColumns = cols
                )
                val expectedIds = AlbumCoverGridMath.selectSpatialCovers(insideGrid, cols) { entry ->
                    if (entry is AlbumGridItem.AlbumEntry && entry.folder.isLocked) null
                    else AlbumCoverPreview("id", null, isLocal = true, sourceAlbumId = entry.itemId)
                }.map { it.sourceAlbumId }

                assertEquals(
                    "Cover sourceAlbumId mismatch for cols=$cols sortMode=$mode",
                    expectedIds,
                    trips.previewCovers.map { it.sourceAlbumId }
                )
                val mtnCover = trips.previewCovers.firstOrNull { it.sourceAlbumId == "drv_m" }
                if (mtnCover != null) {
                    assertTrue("Expected drv_m cover to be marked isNestedCollage=true", mtnCover.isNestedCollage)
                    assertEquals("img_mtn_sub_a", mtnCover.itemId)
                }
                val subCover = trips.previewCovers.firstOrNull { it.sourceAlbumId == "col_sub" }
                if (subCover != null) {
                    assertFalse("Expected single-child col_sub cover to have isNestedCollage=false", subCover.isNestedCollage)
                    assertEquals("img_alps", subCover.itemId)
                }
            }
        }
    }

    // --- 6. Drive subfolder cover order matches visual 2x2 block in alphabetical order ---

    @Test
    fun driveFolderRollups_matchesVisual2x2BlockInAlphabeticalOrder() {
        val folders = listOf(
            // Case A: 2 direct subfolders (where Zulu is newest and Alpha has 2 nested sub-subfolders)
            LightFolderRow("root2", null, "Root2", 1L),
            LightFolderRow("r2_z", "root2", "Zulu", 9000L),
            LightFolderRow("r2_a", "root2", "Alpha", 100L),
            LightFolderRow("r2_a_1", "r2_a", "Sub1", 200L),
            LightFolderRow("r2_a_2", "r2_a", "Sub2", 300L),

            // Case B: 3 direct subfolders (must keep EXACTLY 3 tiles — never padded to 4!)
            LightFolderRow("root3", null, "Root3", 1L),
            LightFolderRow("r3_c", "root3", "Charlie", 9000L),
            LightFolderRow("r3_a", "root3", "Alpha", 100L),
            LightFolderRow("r3_b", "root3", "Bravo", 500L),
            LightFolderRow("r3_a_1", "r3_a", "Deep1", 10L),
            LightFolderRow("r3_a_2", "r3_a", "Deep2", 20L),

            // Case C: 6 direct subfolders (must pick first 4 alphabetically: a, b, c, d)
            LightFolderRow("root6", null, "Root6", 1L),
            LightFolderRow("r6_f", "root6", "Foxtrot", 6000L),
            LightFolderRow("r6_e", "root6", "Echo", 5000L),
            LightFolderRow("r6_d", "root6", "Delta", 4000L),
            LightFolderRow("r6_c", "root6", "Charlie", 3000L),
            LightFolderRow("r6_b", "root6", "Bravo", 2000L),
            LightFolderRow("r6_a", "root6", "Alpha", 1000L)
        )
        fun summary(id: String, epoch: Long) = ParentCoverSummaryRow(
            parentId = id,
            mediaCount = 5,
            coverItemId = "img_$id",
            coverThumbnailLink = "link_$id",
            coverMediaType = MediaType.PHOTO.name,
            coverSizeBytes = 1024L,
            latestEpochMs = epoch
        )
        val summaries = listOf(
            summary("root2", 50L), // Direct media on 2-subfolder root must NOT overwrite/pad collage!
            summary("r2_z", 9000L),
            summary("r2_a_1", 200L),
            summary("r2_a_2", 300L),
            summary("root3", 50L),
            summary("r3_c", 9000L),
            summary("r3_b", 500L),
            summary("r3_a_1", 10L),
            summary("r3_a_2", 20L),
            summary("r6_f", 6000L),
            summary("r6_e", 5000L),
            summary("r6_d", 4000L),
            summary("r6_c", 3000L),
            summary("r6_b", 2000L),
            summary("r6_a", 1000L)
        )

        val rollups3 = GalleryRepository.computeFolderRollups(folders, summaries, gridColumns = 3)
        val rollups2 = GalleryRepository.computeFolderRollups(folders, summaries, gridColumns = 2)

        val r2 = rollups3.getValue("root2")
        assertEquals(listOf("r2_a", "r2_z"), r2.previewCovers.map { it.sourceAlbumId })
        assertTrue(r2.previewCovers[0].isNestedCollage)
        assertEquals("img_r2_a_1", r2.previewCovers[0].itemId)
        assertFalse(r2.previewCovers[1].isNestedCollage)
        assertEquals("img_r2_z", r2.previewCovers[1].itemId)

        val r3 = rollups3.getValue("root3")
        assertEquals(3, r3.previewCovers.size)
        assertEquals(listOf("r3_a", "r3_b", "r3_c"), r3.previewCovers.map { it.sourceAlbumId })

        // 3-column grid: top-left 2x2 block of [a, b, c, d, e, f] is [a, b, d, e] (indices 0, 1, 3, 4)
        val r6Cols3 = rollups3.getValue("root6")
        assertEquals(4, r6Cols3.previewCovers.size)
        assertEquals(listOf("r6_a", "r6_b", "r6_d", "r6_e"), r6Cols3.previewCovers.map { it.sourceAlbumId })

        // 2-column grid: top-left 2x2 block of [a, b, c, d, e, f] is [a, b, c, d]
        val r6Cols2 = rollups2.getValue("root6")
        assertEquals(4, r6Cols2.previewCovers.size)
        assertEquals(listOf("r6_a", "r6_b", "r6_c", "r6_d"), r6Cols2.previewCovers.map { it.sourceAlbumId })
    }

    // --- 5. Hit-test bypass, invisible open click block, ownership & route guard ---

    @Test
    fun shouldBypassMorphContentHitTest_handlesAllLifecycleStates() {
        // Active / Visible screen must always stay interactive
        assertFalse(
            shouldBypassMorphContentHitTest(
                isPostExit = false, morphEnabled = true, isPredictiveClose = false,
                backGestureActive = false, canAttemptPerTileCollage = true,
                closeAnimDone = true, closeAnimFlight = 1f, morphProgress = 1f, predictiveReleaseProgress = -1f
            )
        )
        // Non-morph PostExit (e.g. parent screen behind a newly pushed child route) stays placed
        // so it never blacks out behind the blooming child screen.
        assertFalse(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = false, isPredictiveClose = false,
                backGestureActive = false, canAttemptPerTileCollage = false,
                closeAnimDone = false, closeAnimFlight = 0f, morphProgress = 0f, predictiveReleaseProgress = -1f
            )
        )
        // Button-back collage stays interactive until dissolve finishes at flight >= 0.48f
        assertFalse(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = false,
                backGestureActive = false, canAttemptPerTileCollage = true,
                closeAnimDone = false, closeAnimFlight = 0.47f, morphProgress = 0.47f, predictiveReleaseProgress = -1f
            )
        )
        assertTrue(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = false,
                backGestureActive = false, canAttemptPerTileCollage = true,
                closeAnimDone = false, closeAnimFlight = 0.48f, morphProgress = 0.48f, predictiveReleaseProgress = -1f
            )
        )
        // Button-back decoupled single-album stays interactive until flight >= 0.66f
        assertFalse(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = false,
                backGestureActive = false, canAttemptPerTileCollage = false,
                closeAnimDone = false, closeAnimFlight = 0.65f, morphProgress = 0.65f, predictiveReleaseProgress = -1f,
                isDecoupledAlbumCardMorph = true
            )
        )
        assertTrue(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = false,
                backGestureActive = false, canAttemptPerTileCollage = false,
                closeAnimDone = false, closeAnimFlight = 0.66f, morphProgress = 0.66f, predictiveReleaseProgress = -1f,
                isDecoupledAlbumCardMorph = true
            )
        )
        // Button-back non-collage waits until closeAnimDone
        assertFalse(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = false,
                backGestureActive = false, canAttemptPerTileCollage = false,
                closeAnimDone = false, closeAnimFlight = 0.80f, morphProgress = 0.80f, predictiveReleaseProgress = -1f
            )
        )
        assertTrue(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = false,
                backGestureActive = false, canAttemptPerTileCollage = false,
                closeAnimDone = true, closeAnimFlight = 1f, morphProgress = 1f, predictiveReleaseProgress = -1f
            )
        )
        // Predictive back seeking (finger down) never bypasses
        assertFalse(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = true,
                backGestureActive = true, canAttemptPerTileCollage = true,
                closeAnimDone = false, closeAnimFlight = 0f, morphProgress = 0.90f, predictiveReleaseProgress = -1f
            )
        )
        // Predictive back cancelled (progress dropping below release) never bypasses
        assertFalse(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = true,
                backGestureActive = false, canAttemptPerTileCollage = true,
                closeAnimDone = false, closeAnimFlight = 0f, morphProgress = 0.30f, predictiveReleaseProgress = 0.40f
            )
        )
        // Predictive back released collage bypasses once local progress >= 0.48f
        assertFalse(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = true,
                backGestureActive = false, canAttemptPerTileCollage = true,
                closeAnimDone = false, closeAnimFlight = 0f, morphProgress = 0.65f, predictiveReleaseProgress = 0.40f
            )
        )
        assertTrue(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = true,
                backGestureActive = false, canAttemptPerTileCollage = true,
                closeAnimDone = false, closeAnimFlight = 0f, morphProgress = 0.70f, predictiveReleaseProgress = 0.40f
            )
        )
        // Predictive back released non-collage bypasses at morphProgress >= 0.94f
        assertFalse(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = true,
                backGestureActive = false, canAttemptPerTileCollage = false,
                closeAnimDone = false, closeAnimFlight = 0f, morphProgress = 0.90f, predictiveReleaseProgress = 0.40f
            )
        )
        assertTrue(
            shouldBypassMorphContentHitTest(
                isPostExit = true, morphEnabled = true, isPredictiveClose = true,
                backGestureActive = false, canAttemptPerTileCollage = false,
                closeAnimDone = false, closeAnimFlight = 0f, morphProgress = 0.94f, predictiveReleaseProgress = 0.40f
            )
        )
    }

    @Test
    fun shouldBlockInvisibleOpenMorphClicks_respectsThresholdsAndSettledState() {
        assertTrue(shouldBlockInvisibleOpenMorphClicks(true, true, false, canAttemptPerTileCollage = true, openAnimFlight = 0.51f))
        assertFalse(shouldBlockInvisibleOpenMorphClicks(true, true, false, canAttemptPerTileCollage = true, openAnimFlight = 0.50f))
        assertTrue(shouldBlockInvisibleOpenMorphClicks(true, true, false, canAttemptPerTileCollage = false, openAnimFlight = 0.66f))
        assertFalse(shouldBlockInvisibleOpenMorphClicks(true, true, false, canAttemptPerTileCollage = false, openAnimFlight = 0.65f))
        assertFalse(shouldBlockInvisibleOpenMorphClicks(true, true, true, canAttemptPerTileCollage = true, openAnimFlight = 1f))
        assertFalse(shouldBlockInvisibleOpenMorphClicks(false, true, false, canAttemptPerTileCollage = true, openAnimFlight = 1f))
        assertFalse(shouldBlockInvisibleOpenMorphClicks(true, false, false, canAttemptPerTileCollage = true, openAnimFlight = 1f))
    }

    @Test
    fun originTracker_rapidCloseReopen_preservesNewEnteringOwner() {
        val tracker = AlbumTransitionOriginTracker()
        val rect = Rect(100f, 200f, 400f, 500f)
        val tok = tracker.allocateBoundsToken()
        tracker.recordBounds("col_1", rect, 1080f, 2400f, scopeId = "home", token = tok)

        // New entry B starts opening the same collection
        tracker.setActiveMorph(entryId = "entry_b", key = "col_1", scopeId = "home", isEntering = true)
        assertTrue(tracker.isSourceHidden("home", "col_1"))

        // Stale closing entry A tries to steal ownership or clear it — must be ignored!
        tracker.setActiveMorph(entryId = "entry_a", key = "col_2", scopeId = "home", isEntering = false)
        assertTrue(tracker.isSourceHidden("home", "col_1"))
        assertFalse(tracker.isSourceHidden("home", "col_2"))

        tracker.clearActiveMorph(entryId = "entry_a")
        assertTrue(tracker.isSourceHidden("home", "col_1"))

        // Only owning entry B may clear it
        tracker.clearActiveMorph(entryId = "entry_b")
        assertFalse(tracker.isSourceHidden("home", "col_1"))
    }

    @Test
    fun isNavigationSourceRouteActive_rejectsPoppedEntry() {
        assertTrue(isNavigationSourceRouteActive(currentBackStackEntryId = "entry_2", sourceEntryId = "entry_2"))
        assertFalse(isNavigationSourceRouteActive(currentBackStackEntryId = "home_1", sourceEntryId = "entry_2"))
        assertFalse(isNavigationSourceRouteActive(currentBackStackEntryId = null, sourceEntryId = "entry_2"))
    }

    @Test
    fun hyperOsAlbumMorphMath_cornerSafeRectAndComplementaryFades() {
        val full = Rect(0f, 0f, 720f, 1600f)
        val corners = listOf(
            Rect(24f, 140f, 224f, 340f),     // top-left
            Rect(496f, 140f, 696f, 340f),    // top-right
            Rect(24f, 1220f, 224f, 1420f),   // bottom-left
            Rect(496f, 1220f, 696f, 1420f)   // bottom-right
        )
        for (target in corners) {
            assertEquals(full, HyperOsAlbumMorphMath.containerRect(full, target, 0f))
            assertEquals(target, HyperOsAlbumMorphMath.containerRect(full, target, 1f))
            val mid = HyperOsAlbumMorphMath.containerRect(full, target, 0.5f)
            assertTrue("mid left must stay inside screen", mid.left >= full.left)
            assertTrue("mid right must stay inside screen", mid.right <= full.right)
            assertTrue("mid top must stay inside screen", mid.top >= full.top)
            assertTrue("mid bottom must stay inside screen", mid.bottom <= full.bottom)
            assertTrue("mid width must stay wider than linear lerp for balanced aspect", mid.width > (full.width + target.width) * 0.5f)
        }
        // Complementary fades: zero double-exposure at both endpoints
        assertEquals(1f, HyperOsAlbumMorphMath.coverAlpha(flight = 1f, closing = false), 0.001f)
        assertEquals(0f, HyperOsAlbumMorphMath.contentAlpha(flight = 1f, closing = false), 0.001f)
        assertEquals(0f, HyperOsAlbumMorphMath.coverAlpha(flight = 0f, closing = false), 0.001f)
        assertEquals(1f, HyperOsAlbumMorphMath.contentAlpha(flight = 0f, closing = false), 0.001f)
        assertEquals(0f, HyperOsAlbumMorphMath.coverAlpha(flight = 0f, closing = true), 0.001f)
        assertEquals(1f, HyperOsAlbumMorphMath.contentAlpha(flight = 0f, closing = true), 0.001f)
        assertEquals(1f, HyperOsAlbumMorphMath.coverAlpha(flight = 1f, closing = true), 0.001f)
        assertEquals(0f, HyperOsAlbumMorphMath.contentAlpha(flight = 1f, closing = true), 0.001f)
        // Zero mid-flight dark dip on BOTH open and close (sampled every 0.02 step)
        for (closing in listOf(false, true)) {
            for (step in 0..50) {
                val f = step / 50f
                val cov = HyperOsAlbumMorphMath.coverAlpha(flight = f, closing = closing)
                val cnt = HyperOsAlbumMorphMath.contentAlpha(flight = f, closing = closing)
                val combined = 1f - (1f - cov) * (1f - cnt)
                assertTrue(
                    "Combined opacity dipped at closing=$closing flight=$f (cov=$cov cnt=$cnt combined=$combined)",
                    combined >= 0.90f
                )
            }
        }
    }

    @Test
    fun albumCoverGridMath_originAwareWavesAndSlidesMatchAllFourCorners() {
        val cols = 3
        val total = 9
        // Leftover indices outside the top-left 2x2 hero block [0, 1, 3, 4]
        val leftovers = listOf(2, 5, 6, 7, 8)

        // Top-left (0,0): idx 2 (0,2) and idx 6 (2,0) arrive before idx 8 (2,2)
        val wTL = AlbumCoverGridMath.computeOriginAwareLeftoverWaves(leftovers, cols, total, 0f, 0f)
        assertTrue(wTL.getValue(2) < wTL.getValue(8))
        assertTrue(wTL.getValue(6) < wTL.getValue(8))
        assertTrue(wTL.getValue(5) < wTL.getValue(8))
        val sTL8 = AlbumCoverGridMath.computeOriginAwareSlideDp(8, cols, total, 0f, 0f)
        assertTrue("bottom-right card must glide from top-left origin", sTL8.xDp < 0f && sTL8.yDp < 0f)

        // Top-right (1,0): idx 2 (0,2) arrives strictly first!
        val wTR = AlbumCoverGridMath.computeOriginAwareLeftoverWaves(leftovers, cols, total, 1f, 0f)
        assertEquals(0, wTR.getValue(2))
        assertTrue(wTR.getValue(2) < wTR.getValue(6))
        val sTR6 = AlbumCoverGridMath.computeOriginAwareSlideDp(6, cols, total, 1f, 0f)
        assertTrue("bottom-left card must glide from top-right origin", sTR6.xDp > 0f && sTR6.yDp < 0f)

        // Bottom-left (0,1): idx 6 (2,0) arrives strictly first!
        val wBL = AlbumCoverGridMath.computeOriginAwareLeftoverWaves(leftovers, cols, total, 0f, 1f)
        assertEquals(0, wBL.getValue(6))
        assertTrue(wBL.getValue(6) < wBL.getValue(2))
        val sBL2 = AlbumCoverGridMath.computeOriginAwareSlideDp(2, cols, total, 0f, 1f)
        assertTrue("top-right card must glide from bottom-left origin", sBL2.xDp < 0f && sBL2.yDp > 0f)

        // Bottom-right (1,1): idx 8 (2,2) arrives strictly first!
        val wBR = AlbumCoverGridMath.computeOriginAwareLeftoverWaves(leftovers, cols, total, 1f, 1f)
        assertEquals(0, wBR.getValue(8))
        assertTrue(wBR.getValue(8) < wBR.getValue(2))
        assertTrue(wBR.getValue(8) < wBR.getValue(6))
        val sBR2 = AlbumCoverGridMath.computeOriginAwareSlideDp(2, cols, total, 1f, 1f)
        assertTrue("top-right card must glide from bottom-right origin", sBR2.xDp >= 0f && sBR2.yDp > 0f)
    }

    @Test
    fun collageMorphMath_isPerTileCollageWithinReach_usesContainerMorphForBottomCorners() {
        // Upper / center folders stay crisp in 1:1 per-tile collage flight
        assertTrue(CollageMorphMath.isPerTileCollageWithinReach(0.18f, 0.18f))
        assertTrue(CollageMorphMath.isPerTileCollageWithinReach(0.50f, 0.36f))
        assertTrue(CollageMorphMath.isPerTileCollageWithinReach(0.50f, 0.50f))
        assertTrue(CollageMorphMath.isPerTileCollageWithinReach(0.82f, 0.36f))

        // Bottom-row / bottom-corner folders switch to cohesive decoupled container morph
        assertFalse(CollageMorphMath.isPerTileCollageWithinReach(0.18f, 0.72f))
        assertFalse(CollageMorphMath.isPerTileCollageWithinReach(0.50f, 0.75f))
        assertFalse(CollageMorphMath.isPerTileCollageWithinReach(0.82f, 0.72f))
        assertFalse(CollageMorphMath.isPerTileCollageWithinReach(0.85f, 0.88f))
        assertFalse(CollageMorphMath.isPerTileCollageWithinReach(0.85f, 0.58f))
    }

    @Test
    fun sidebarStaggerMath_syncsDelayWaveAndDirectionToOriginCorner() {
        val leftDelay = SidebarStaggerMath.initialDelayMs(0.1f)
        val centerDelay = SidebarStaggerMath.initialDelayMs(0.5f)
        val rightDelay = SidebarStaggerMath.initialDelayMs(0.9f)
        assertTrue("initialDelayMs must stay crisp in 35..60ms", leftDelay in 35L..60L && rightDelay in 35L..60L)
        assertTrue("left <= center <= right delay", leftDelay <= centerDelay && centerDelay <= rightDelay)

        // Both top (0.18f) and bottom (0.82f) origins MUST cascade strictly top-down and fall from above (< 0f)
        for (originY in listOf(0.18f, 0.82f)) {
            val waves = (0..5).map { SidebarStaggerMath.visibleWaveIndex(it, estimatedVisibleSlots = 6, originY = originY) }
            assertEquals("originY=$originY must cascade top-down", listOf(0, 1, 2, 3, 4, 5), waves)
            for (slot in 0..5) {
                assertEquals(
                    "originY=$originY slot=$slot must fall downward from above (-14f)",
                    -14f,
                    SidebarStaggerMath.slideYDp(slot, estimatedVisibleSlots = 6, originY = originY),
                    0.001f
                )
            }
        }
    }

    @Test
    fun sidebarNavigationMath_initialScrollIndexForActiveAlbum() {
        val nodes = (0 until 8).map { i ->
            com.luminagallery.drive.domain.model.SidebarAlbumNode(
                gridItem = AlbumGridItem.AlbumEntry(
                    folder = DriveFolder(
                        id = "f$i",
                        name = "Folder $i",
                        parentId = null,
                        mediaCount = 10,
                        subfolderCount = 0,
                        coverThumbnailLink = null,
                        coverItemId = null,
                        modifiedTimeEpochMs = 0L,
                        isLocal = true
                    ),
                    sortOrder = i
                ),
                children = emptyList()
            )
        }
        val level = SidebarNavigationMath.resolveLevel(nodes, emptyList(), activeFolderId = "f0")
        assertEquals(0, SidebarNavigationMath.initialScrollIndexForActiveAlbum(level, "f0"))
        assertEquals(0, SidebarNavigationMath.initialScrollIndexForActiveAlbum(level, "f1"))
        assertEquals(4, SidebarNavigationMath.initialScrollIndexForActiveAlbum(level, "f5"))
        assertEquals(0, SidebarNavigationMath.initialScrollIndexForActiveAlbum(level, "missing"))
    }

    @Test
    fun albumCoverGridMath_containerOpenStaggerRipplesUpwardFromBottomOrigins() {
        val cols = 3
        val indices9 = (0 until 9).toList()

        // Bottom-right (0.85, 0.85): bottom-right card (idx 8) leads wave 0, top-left (idx 0) arrives last,
        // and EVERY row carries smooth upward momentum (yDp > 0) with progressive parallax fan.
        val wavesBR = AlbumCoverGridMath.computeContainerOpenWaves(indices9, cols, originX = 0.85f, originY = 0.85f)
        assertEquals(0, wavesBR.getValue(8))
        assertTrue("row 2 should arrive before row 0 on bottom open", wavesBR.getValue(8) < wavesBR.getValue(0))
        assertTrue("bottom-right card should arrive before bottom-left", wavesBR.getValue(8) < wavesBR.getValue(6))
        assertTrue("multi-wave cascade should have >= 4 distinct waves", wavesBR.values.distinct().size >= 4)

        val slideRow0 = AlbumCoverGridMath.computeContainerOpenSlideDp(0, cols, originX = 0.85f, originY = 0.85f)
        val slideRow1 = AlbumCoverGridMath.computeContainerOpenSlideDp(3, cols, originX = 0.85f, originY = 0.85f)
        val slideRow2 = AlbumCoverGridMath.computeContainerOpenSlideDp(6, cols, originX = 0.85f, originY = 0.85f)
        assertTrue("all rows must glide upward (yDp > 0) on bottom open", slideRow0.yDp > 0f && slideRow1.yDp > 0f && slideRow2.yDp > 0f)
        assertTrue("upper rows fan progressively further than lower rows", slideRow0.yDp > slideRow1.yDp && slideRow1.yDp > slideRow2.yDp)
        assertTrue("left column glides rightward from right-edge origin", slideRow0.xDp > 0f)

        // Short 2-row collection (5 items) opened from bottom-center (0.5, 0.84):
        // Row 1 MUST still glide upward (yDp > 0), NOT inverted downward!
        val indices5 = (0 until 5).toList()
        val wavesShort = AlbumCoverGridMath.computeContainerOpenWaves(indices5, cols, originX = 0.50f, originY = 0.84f)
        assertEquals(0, wavesShort.getValue(4)) // row 1 col 1 is closest to bottom-center
        assertTrue(wavesShort.getValue(4) < wavesShort.getValue(0))
        for (idx in indices5) {
            val s = AlbumCoverGridMath.computeContainerOpenSlideDp(idx, cols, originX = 0.50f, originY = 0.84f)
            assertTrue("short collection idx=$idx must glide upward on bottom open (got ${s.yDp})", s.yDp > 0f)
        }

        // Bottom-left (0.15, 0.82): bottom-left card (idx 6) leads wave 0, right column fans leftward (xDp < 0)
        val wavesBL = AlbumCoverGridMath.computeContainerOpenWaves(indices9, cols, originX = 0.15f, originY = 0.82f)
        assertEquals(0, wavesBL.getValue(6))
        assertTrue(wavesBL.getValue(6) < wavesBL.getValue(2))
        val slideRightCol = AlbumCoverGridMath.computeContainerOpenSlideDp(2, cols, originX = 0.15f, originY = 0.82f)
        assertTrue("right column glides from left-edge origin (xDp < 0) and upward (yDp > 0)", slideRightCol.xDp < 0f && slideRightCol.yDp > 0f)

        // Zero-flicker container-open invariant: when startAlpha = 1f, child cards never drop to 0f
        // so HyperOsAlbumMorphMath's combined >= 0.90 opacity crossfade stays completely unbroken!
        for (step in 0..20) {
            val p = step / 20f
            assertEquals(
                1f,
                com.luminagallery.drive.ui.components.LuminaStaggerMath.computeRevealAlpha(
                    progress = p,
                    fadeFraction = 1f,
                    startAlpha = 1f
                ),
                0.0001f
            )
        }
        assertEquals(0f, com.luminagallery.drive.ui.components.LuminaStaggerMath.computeRevealAlpha(0f, 1f, 0f), 0.0001f)
        assertEquals(1f, com.luminagallery.drive.ui.components.LuminaStaggerMath.computeRevealAlpha(1f, 1f, 0f), 0.0001f)
    }

    @Test
    fun collageMorphMath_interpolateTileRect_handlesBottomLongTravelEndpointsAndEarlyBloom() {
        val openRect = Rect(40f, 240f, 340f, 540f) // 300x300 settled top-left album slot
        val collapsedRect = Rect(780f, 1860f, 920f, 2000f) // 140x140 bottom-right sub-tile

        // Exact endpoints on both open and close (pixel-for-pixel start & landing!)
        for (closing in listOf(false, true)) {
            val atOpen = CollageMorphMath.interpolateTileRect(openRect, collapsedRect, flight = 0f, isLongTravel = true, closing = closing)
            val atClosed = CollageMorphMath.interpolateTileRect(openRect, collapsedRect, flight = 1f, isLongTravel = true, closing = closing)
            assertEquals(openRect.left, atOpen.left, 0.01f)
            assertEquals(openRect.top, atOpen.top, 0.01f)
            assertEquals(openRect.right, atOpen.right, 0.01f)
            assertEquals(openRect.bottom, atOpen.bottom, 0.01f)
            assertEquals(collapsedRect.left, atClosed.left, 0.01f)
            assertEquals(collapsedRect.top, atClosed.top, 0.01f)
            assertEquals(collapsedRect.right, atClosed.right, 0.01f)
            assertEquals(collapsedRect.bottom, atClosed.bottom, 0.01f)
        }

        // Mid-flight on long-travel open: blooms slightly larger than linear & curves gently inward
        val midLinear = CollageMorphMath.interpolateTileRect(openRect, collapsedRect, flight = 0.5f, isLongTravel = false, closing = false)
        val midLongOpen = CollageMorphMath.interpolateTileRect(openRect, collapsedRect, flight = 0.5f, isLongTravel = true, closing = false)
        assertTrue(
            "Long-travel open tile must bloom larger than linear mid-flight (${midLongOpen.width} > ${midLinear.width})",
            midLongOpen.width > midLinear.width + 4f
        )
        assertTrue(
            "Long-travel open tile from bottom-right must arc gently inward toward destination X",
            midLongOpen.center.x < midLinear.center.x
        )
        assertEquals(midLinear.center.y, midLongOpen.center.y, 0.01f)
    }

    @Test
    fun albumCoverGridMath_leftoverBloomWavesAndSlidesRadiateCrisplyFromHeroBlock() {
        val cols = 3
        val leftovers = listOf(2, 5, 6, 7, 8, 9, 10, 11)
        val waves = AlbumCoverGridMath.computeLeftoverBloomWaves(leftovers, cols)
        // Row 0 Col 2 (idx 2) and Row 2 Col 0 (idx 6) immediately frame the 2x2 hero block -> wave 0
        assertEquals(0, waves.getValue(2))
        assertEquals(0, waves.getValue(6))
        // Row 1 Col 2 (idx 5), Row 2 Col 1 (idx 7), and Row 3 Col 0 (idx 9) -> wave 1
        assertEquals(1, waves.getValue(5))
        assertEquals(1, waves.getValue(7))
        assertEquals(1, waves.getValue(9))
        // Row 2 Col 2 (idx 8) and Row 3 Col 1 (idx 10) -> wave 2
        assertEquals(2, waves.getValue(8))
        assertEquals(2, waves.getValue(10))
        // Row 3 Col 2 (idx 11) -> wave 3
        assertEquals(3, waves.getValue(11))

        // Every leftover card receives full upward glide (no near-zero 1dp bottom-row dead spots!)
        for (idx in leftovers) {
            val s = AlbumCoverGridMath.computeLeftoverBloomSlideDp(idx, cols, maxSlideDp = 18f)
            assertEquals(18f, s.yDp, 0.01f)
        }
        // Cards beside the 2x2 hero block fan gently outward from the left
        assertTrue(AlbumCoverGridMath.computeLeftoverBloomSlideDp(2, cols, 18f).xDp < 0f)
        assertEquals(0f, AlbumCoverGridMath.computeLeftoverBloomSlideDp(7, cols, 18f).xDp, 0.01f)
    }
}
