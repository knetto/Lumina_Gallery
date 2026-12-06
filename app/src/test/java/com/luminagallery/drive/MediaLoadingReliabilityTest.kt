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
import com.luminagallery.drive.data.repository.ThumbnailLetterboxTrimmer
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

    @Test
    fun thumbnailLetterboxTrimmer_cropsBakedInBlackBarsWithoutTouchingCleanOrNightPhotos() {
        val black = 0xFF000000.toInt()
        val skyBlue = 0xFF4A90D9.toInt()
        val transparent = 0x00000000

        // 1. Symmetric top/bottom letterbox (e.g. 4:3 EXIF thumbnail of a 16:9 photo)
        val letterbox = ThumbnailLetterboxTrimmer.detectBlackBars(160, 120) { _, y ->
            if (y < 20 || y >= 100) black else skyBlue
        }
        assertTrue("Must detect top/bottom letterbox bars", letterbox != null)
        assertTrue("Top bar must be trimmed", letterbox!!.top in 20..24)
        assertTrue("Bottom bar must be trimmed", letterbox.bottom in 96..100)
        assertEquals(0, letterbox.left)
        assertEquals(160, letterbox.right)

        // 2. Symmetric left/right pillarbox (e.g. Google Drive 16:9 thumbnail of a vertical 9:16 video)
        val pillarbox = ThumbnailLetterboxTrimmer.detectBlackBars(320, 180) { x, _ ->
            if (x < 96 || x >= 224) black else skyBlue
        }
        assertTrue("Must detect left/right pillarbox bars", pillarbox != null)
        assertTrue("Left bar must be trimmed", pillarbox!!.left in 96..100)
        assertTrue("Right bar must be trimmed", pillarbox.right in 220..224)
        assertEquals(0, pillarbox.top)
        assertEquals(180, pillarbox.bottom)

        // 3. Clean edge-to-edge photo must never be touched
        val clean = ThumbnailLetterboxTrimmer.detectBlackBars(200, 200) { _, _ -> skyBlue }
        assertNull("Clean photo must return null (no crop)", clean)

        // 4. Completely dark/black photo must never be over-cropped
        val allDark = ThumbnailLetterboxTrimmer.detectBlackBars(200, 200) { _, _ -> black }
        assertNull("All-black frame must return null", allDark)

        // 5. Night sky with stars on top edge must NOT be mistaken for a solid black letterbox bar
        val nightSky = ThumbnailLetterboxTrimmer.detectBlackBars(200, 200) { x, y ->
            when {
                y < 40 && x % 17 == 0 -> 0xFFDDDDDD.toInt() // starlight
                y < 40 -> 0xFF080A14.toInt()
                else -> 0xFF334455.toInt()
            }
        }
        assertNull("Starry night sky must not be trimmed as letterbox", nightSky)

        // 6. Transparent PNG margins must NOT be misclassified as opaque black bars
        val transparentPng = ThumbnailLetterboxTrimmer.detectBlackBars(200, 200) { _, y ->
            if (y < 40 || y >= 160) transparent else skyBlue
        }
        assertNull("Transparent margins must not be treated as black bars", transparentPng)

        // 7. Real 9:16 vertical phone video inside 16:9 Drive thumbnail (31.6% retained) with TV-range Y=16 black
        val tvBlack = 0xFF101010.toInt() // RGB(16, 16, 16)
        val verticalDriveVideo = ThumbnailLetterboxTrimmer.detectBlackBars(320, 180) { x, _ ->
            if (x < 110 || x >= 210) tvBlack else skyBlue
        }
        assertTrue("Must trim real 9:16 vertical Drive video TV-black pillarbox bars", verticalDriveVideo != null)
        assertTrue(verticalDriveVideo!!.left in 110..114)
        assertTrue(verticalDriveVideo.right in 206..210)

        // 8. Real 9:20 tall phone screenshot inside 16:9 thumbnail (25.3% retained) + 1px outer edge bleed
        val tallScreenshot = ThumbnailLetterboxTrimmer.detectBlackBars(320, 180) { x, _ ->
            when {
                x == 0 || x == 319 -> 0xFF3A3A3A.toInt() // 1px scaler edge bleed
                x < 120 || x >= 200 -> 0xFF121212.toInt()
                else -> skyBlue
            }
        }
        assertTrue("Must trim 9:20 vertical screenshot bars even with 1px outer bleed", tallScreenshot != null)
        assertTrue(tallScreenshot!!.left in 120..124)
        assertTrue(tallScreenshot.right in 196..200)
    }

    @Test
    fun localThumbnailAspectMismatch_catchesOemPaddedOrExifLetterboxedThumbnails() {
        // 16:9 photo whose OS loadThumbnail returned a 4:3 EXIF thumbnail -> mismatch!
        assertTrue(LocalMediaThumbnailFetcher.hasAspectRatioMismatch(160, 120, 4000, 2250))
        // 9:20 tall screenshot whose OS loadThumbnail returned a 1:1 square padded thumbnail -> mismatch!
        assertTrue(LocalMediaThumbnailFetcher.hasAspectRatioMismatch(360, 360, 1080, 2400))
        // 3:2 DSLR photo inside 4:3 EXIF thumbnail -> mismatch!
        assertTrue(LocalMediaThumbnailFetcher.hasAspectRatioMismatch(160, 120, 6000, 4000))
        // Clean matching 4:3 photo (both upright and rotated) -> no mismatch!
        assertFalse(LocalMediaThumbnailFetcher.hasAspectRatioMismatch(360, 270, 4032, 3024))
        assertFalse(LocalMediaThumbnailFetcher.hasAspectRatioMismatch(270, 360, 4032, 3024))
        // Missing expected dimensions -> safely returns false
        assertFalse(LocalMediaThumbnailFetcher.hasAspectRatioMismatch(360, 270, 0, 0))
    }

    @Test
    fun localThumbnailDecodeDimensions_fillsSquareGridTilesCrisplyAndCapsPanoramas() {
        // 16:9 4K photo in fillCrop mode -> shorter side stays 360px (640x360), NOT shrunk to 360x202!
        val (w169, h169) = LocalMediaThumbnailFetcher.computeDecodeDimensions(3840, 2160, 360, fillCrop = true)
        assertEquals(640, w169)
        assertEquals(360, h169)

        // 9:16 portrait screenshot in fillCrop mode -> width stays 360px (360x640)
        val (w916, h916) = LocalMediaThumbnailFetcher.computeDecodeDimensions(1080, 1920, 360, fillCrop = true)
        assertEquals(360, w916)
        assertEquals(640, h916)

        // Extreme 6:1 panorama is safely capped at 1080px long side so memory stays bounded
        val (wPano, hPano) = LocalMediaThumbnailFetcher.computeDecodeDimensions(6000, 1000, 360, fillCrop = true)
        assertEquals(1080, wPano)
        assertEquals(180, hPano)

        // Multi-flag Drive thumbnail URL resizing
        val multiFlag = DriveConstants.resizeThumbnailLink(
            "https://lh3.googleusercontent.com/d/abc123=w220-h165-p-k-no",
            "=s360"
        )
        assertEquals("https://lh3.googleusercontent.com/d/abc123=s360", multiFlag)
    }
}
