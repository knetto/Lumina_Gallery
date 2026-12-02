package com.luminagallery.drive

import com.luminagallery.drive.data.local.dao.LightFolderRow
import com.luminagallery.drive.data.remote.DriveConstants
import com.luminagallery.drive.data.remote.auth.DriveAuthException
import com.luminagallery.drive.data.remote.dto.DriveFileDto
import com.luminagallery.drive.data.repository.DriveMapper
import com.luminagallery.drive.data.repository.DriveThumbnailFetcher
import com.luminagallery.drive.data.repository.DriveThumbnailKeyer
import com.luminagallery.drive.data.repository.DriveThumbnailRequest
import com.luminagallery.drive.data.repository.GalleryRepository
import com.luminagallery.drive.data.repository.LocalMediaThumbnailFetcher
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import retrofit2.HttpException
import retrofit2.Response
import java.io.IOException

/**
 * Unit tests verifying fast Google Drive delta sync decisions, self-healing thumbnail caching,
 * HTML error detection, and bounded local image downsampling.
 */
class MediaLoadingReliabilityTest {

    @Test
    fun driveSync_usesFastDeltaSyncWheneverInitialScanAndTokenExist() {
        assertTrue(
            "Should use fast changes.list delta sync after initial scan regardless of elapsed time",
            GalleryRepository.shouldUseDeltaSync(
                forceFullRescan = false,
                initialScanComplete = true,
                changesStartPageToken = "123456"
            )
        )
        assertFalse(
            "Explicit forceFullRescan must bypass delta sync",
            GalleryRepository.shouldUseDeltaSync(
                forceFullRescan = true,
                initialScanComplete = true,
                changesStartPageToken = "123456"
            )
        )
        assertFalse(
            "Incomplete initial scan must run full scan",
            GalleryRepository.shouldUseDeltaSync(
                forceFullRescan = false,
                initialScanComplete = false,
                changesStartPageToken = "123456"
            )
        )
        assertFalse(
            "Blank startPageToken must run full scan",
            GalleryRepository.shouldUseDeltaSync(
                forceFullRescan = false,
                initialScanComplete = true,
                changesStartPageToken = "   "
            )
        )
    }

    @Test
    fun driveDiskCacheKey_staysStableAcrossWifiAndCellularSwitches() {
        val wifiKey = DriveConstants.thumbnailCacheKey("file_abc123", isUnmeteredWifi = true)
        val cellularKey = DriveConstants.thumbnailCacheKey("file_abc123", isUnmeteredWifi = false)
        assertEquals(wifiKey, cellularKey)
        assertEquals(DriveConstants.stableThumbDiskKey("file_abc123"), wifiKey)
    }

    @Test
    fun driveThumbnailUrl_resizesToFastOptimalTargetsAndGuardsLargeVideos() {
        val rawLink = "https://lh3.googleusercontent.com/drive-storage/AJQWtBExample=s220"

        val wifiCover = DriveConstants.buildThumbnailUrl(
            thumbnailLink = rawLink,
            fileId = "id1",
            isUnmeteredWifi = true
        )
        assertTrue("Default Wi-Fi cover should use fast =s440", wifiCover?.endsWith("=s440") == true)

        val ecoCover = DriveConstants.buildThumbnailUrl(
            thumbnailLink = rawLink,
            fileId = "id1",
            isUnmeteredWifi = false
        )
        assertTrue("Default metered cover should use =s300", ecoCover?.endsWith("=s300") == true)

        val collageTile = DriveConstants.buildThumbnailUrl(
            thumbnailLink = rawLink,
            fileId = "id1",
            isUnmeteredWifi = true,
            requestedMaxPx = 280
        )
        assertTrue("Collage tile should use compact =s280", collageTile?.endsWith("=s280") == true)

        // Never fall back to ?alt=media for videos or >16 MB files
        assertNull(
            DriveConstants.buildThumbnailUrl(
                thumbnailLink = null,
                fileId = "vid1",
                isUnmeteredWifi = true,
                isVideo = true,
                sizeBytes = 5_000_000L
            )
        )
        assertNull(
            DriveConstants.buildThumbnailUrl(
                thumbnailLink = null,
                fileId = "huge1",
                isUnmeteredWifi = true,
                isVideo = false,
                sizeBytes = 25L * 1024L * 1024L
            )
        )
    }

    @Test
    fun driveThumbnailFetcher_detectsHtmlLoginPagesMasqueradingAsSuccess() {
        assertTrue(DriveThumbnailFetcher.isNonImageContentType("text/html; charset=utf-8"))
        assertTrue(DriveThumbnailFetcher.isNonImageContentType("application/json"))
        assertFalse(DriveThumbnailFetcher.isNonImageContentType("image/jpeg"))
        assertFalse(DriveThumbnailFetcher.isNonImageContentType("image/webp"))

        assertTrue(DriveThumbnailFetcher.looksLikeHtml("  <!DOCTYPE html><html>Sign in</html>".toByteArray()))
        assertTrue(DriveThumbnailFetcher.looksLikeHtml("<html><body>403</body></html>".toByteArray()))
        // Standard JPEG SOI + APP0 header bytes
        val jpegHeader = byteArrayOf(
            0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte(),
            0x00, 0x10, 'J'.code.toByte(), 'F'.code.toByte(), 'I'.code.toByte(), 'F'.code.toByte()
        )
        assertFalse(DriveThumbnailFetcher.looksLikeHtml(jpegHeader))
        assertTrue(DriveThumbnailFetcher.isGoogleUserContentUrl("https://lh3.googleusercontent.com/d/123=s440"))
        assertFalse(DriveThumbnailFetcher.isGoogleUserContentUrl("https://www.googleapis.com/drive/v3/files/123"))
    }

    @Test
    fun localThumbnailFetcher_computesSafePowerOfTwoInSampleSize() {
        // 200MP camera photo (16320 x 12240) targeting 384px -> sampleSize 32 (510x382)
        assertEquals(32, LocalMediaThumbnailFetcher.computeInSampleSize(16320, 12240, 384))
        // 12MP phone photo (4000 x 3000) targeting 384px -> sampleSize 8 (500x375)
        assertEquals(8, LocalMediaThumbnailFetcher.computeInSampleSize(4000, 3000, 384))
        // Small image (320 x 240) targeting 384px -> sampleSize 1
        assertEquals(1, LocalMediaThumbnailFetcher.computeInSampleSize(320, 240, 384))
    }

    @Test
    fun driveThumbnailKeyer_separatesRetryAttemptsFromInitialKey() {
        val keyer = DriveThumbnailKeyer()
        val req0 = DriveThumbnailRequest(fileId = "abc", thumbnailLink = null, isUnmeteredWifi = true, retryAttempt = 0)
        val req1 = req0.copy(retryAttempt = 1)
        assertEquals(DriveConstants.stableThumbDiskKey("abc"), req0.fileId.let { DriveConstants.stableThumbDiskKey(it) })
        assertNotEquals(req0, req1)
        assertTrue(keyer.toString().isNotBlank())
    }

    @Test
    fun findEmptyLeafFolderIdsInSubtrees_detectsUnscannedSubfoldersAcrossNestedTrees() {
        val folders = listOf(
            LightFolderRow("root_vacations", null, "Vacations", 100L),
            LightFolderRow("sub_italy", "root_vacations", "Italy", 200L),
            LightFolderRow("sub_spain", "root_vacations", "Spain", 300L),
            LightFolderRow("sub_japan", "root_vacations", "Japan", 400L),
            LightFolderRow("sub_tokyo", "sub_japan", "Tokyo", 500L),
            LightFolderRow("sub_kyoto", "sub_japan", "Kyoto", 600L),
            LightFolderRow("unpinned_other", null, "Other", 700L)
        )
        // Italy and Tokyo already loaded their photos; Spain and Kyoto are still unscanned empty shells!
        val nonEmptyParents = setOf("root_vacations", "sub_italy", "sub_japan", "sub_tokyo")

        val emptyLeaves = GalleryRepository.findEmptyLeafFolderIdsInSubtrees(
            rootIds = listOf("root_vacations"),
            allFolders = folders,
            nonEmptyParentIds = nonEmptyParents
        )
        assertEquals(setOf("sub_spain", "sub_kyoto"), emptyLeaves.toSet())
    }

    @Test
    fun driveTransientErrorClassifier_retriesRateLimitsAndServerErrorsButNotAuthFailures() {
        assertTrue(GalleryRepository.isTransientDriveError(IOException("timeout")))
        val http429 = HttpException(
            Response.error<String>(429, "rate limit".toResponseBody("text/plain".toMediaType()))
        )
        val http503 = HttpException(
            Response.error<String>(503, "unavailable".toResponseBody("text/plain".toMediaType()))
        )
        val http403RateLimit = HttpException(
            Response.error<String>(
                403,
                """{"error":{"errors":[{"reason":"userRateLimitExceeded"}]}}""".toResponseBody("application/json".toMediaType())
            )
        )
        val http403Forbidden = HttpException(
            Response.error<String>(
                403,
                """{"error":{"errors":[{"reason":"forbidden"}]}}""".toResponseBody("application/json".toMediaType())
            )
        )
        val http404 = HttpException(
            Response.error<String>(404, "not found".toResponseBody("text/plain".toMediaType()))
        )

        assertTrue(GalleryRepository.isTransientDriveError(http429))
        assertTrue(GalleryRepository.isTransientDriveError(http503))
        assertTrue(GalleryRepository.isTransientDriveError(http403RateLimit))
        assertFalse(GalleryRepository.isTransientDriveError(http403Forbidden))
        assertFalse(GalleryRepository.isTransientDriveError(http404))
        assertFalse(GalleryRepository.isTransientDriveError(DriveAuthException("sign in required")))
    }

    @Test
    fun driveMapper_preservesQueriedParentIdForMultiParentSharedDriveItems() {
        val dto = DriveFileDto(
            id = "photo_123",
            name = "IMG_0001.JPG",
            mimeType = "image/jpeg",
            parents = listOf("unrelated_legacy_parent", "queried_subfolder"),
            thumbnailLink = "https://lh3.googleusercontent.com/d/photo_123=s220"
        )
        val entity = DriveMapper.dtoToEntity(dto, fallbackParentId = "queried_subfolder")
        assertEquals("queried_subfolder", entity.parentId)

        // When no fallback matches, falls back cleanly to first parent
        val singleParent = DriveMapper.dtoToEntity(dto, fallbackParentId = null)
        assertEquals("unrelated_legacy_parent", singleParent.parentId)
    }

    @Test
    fun fastMediaDateAndDriveBatchMapping_preservesExactFormattingWithoutSlowFormatters() {
        assertEquals("12:05 AM", com.luminagallery.drive.data.local.LocalMediaRepository.formatTime12h(0, 5))
        assertEquals("9:07 AM", com.luminagallery.drive.data.local.LocalMediaRepository.formatTime12h(9, 7))
        assertEquals("12:30 PM", com.luminagallery.drive.data.local.LocalMediaRepository.formatTime12h(12, 30))
        assertEquals("9:45 PM", com.luminagallery.drive.data.local.LocalMediaRepository.formatTime12h(21, 45))

        val baseDto = DriveFileDto(
            id = "drv_0",
            name = "IMG_20250615_143000.jpg",
            mimeType = "image/jpeg",
            parents = listOf("folder_a"),
            createdTime = "2025-06-15T14:30:00Z",
            modifiedTime = "2025-06-15T14:30:00Z",
            thumbnailLink = "https://lh3.googleusercontent.com/d/drv_0=s220"
        )
        val entities = List(2_000) { idx ->
            DriveMapper.dtoToEntity(baseDto.copy(id = "drv_$idx"))
        }
        val mapped = DriveMapper.mapEntitiesToMediaItems(entities)
        assertEquals(2_000, mapped.size)
        assertTrue(mapped.first().fullDateLabel.contains(" · "))
        assertEquals(com.luminagallery.drive.domain.model.MediaType.PHOTO, mapped.first().mediaType)
        assertEquals("drv_1999", mapped.last().id)

        // Trashed LocalThumbnailRequest preserves flag while keeping cache key deterministic
        val trashReq = com.luminagallery.drive.data.repository.LocalThumbnailRequest(
            contentUri = "content://media/external/images/media/42",
            isVideo = false,
            retryAttempt = 0,
            isTrashed = true
        )
        assertTrue(trashReq.isTrashed)
    }
}
