package com.luminagallery.drive.data.remote

object DriveScopes {
    const val DRIVE_READONLY: String = "https://www.googleapis.com/auth/drive.readonly"
    const val DRIVE_APPDATA: String = "https://www.googleapis.com/auth/drive.appdata"
}

object DriveConstants {
    const val BASE_URL: String = "https://www.googleapis.com/"
    const val FOLDER_MIME_TYPE: String = "application/vnd.google-apps.folder"
    const val DEFAULT_PAGE_SIZE: Int = 1000
    const val MAX_DIRECT_MEDIA_THUMB_BYTES: Long = 16L * 1024L * 1024L

    private const val FILE_FIELDS_BODY: String =
        "id,name,mimeType,parents,size,createdTime,modifiedTime,thumbnailLink,trashed," +
            "imageMediaMetadata(width,height,rotation,time,cameraMake,cameraModel,exposureTime,aperture,isoSpeed,focalLength,lens)," +
            "videoMediaMetadata(width,height,durationMillis)"

    const val DETAIL_FILE_FIELDS: String =
        "id,name,mimeType,parents,size,createdTime,modifiedTime,thumbnailLink,trashed," +
            "imageMediaMetadata(width,height,rotation,time,cameraMake,cameraModel,exposureTime,aperture,isoSpeed,focalLength,lens,flashUsed,meteringMode,exposureMode,colorSpace,whiteBalance,exposureBias,location(latitude,longitude,altitude))," +
            "videoMediaMetadata(width,height,durationMillis)"

    const val SINGLE_FILE_FIELDS: String = FILE_FIELDS_BODY
    const val FILES_LIST_FIELDS: String = "nextPageToken,files($FILE_FIELDS_BODY)"
    const val CHANGES_LIST_FIELDS: String =
        "nextPageToken,newStartPageToken,changes(fileId,removed,file($FILE_FIELDS_BODY))"

    private val THUMB_SIZE_REGEX = Regex("=s\\d+(-[a-zA-Z0-9]+)*$")
    private val THUMB_WH_REGEX = Regex("=w\\d+-h\\d+(-[a-zA-Z0-9]+)*$")
    private val DRIVE_FOLDER_URL_REGEX = Regex("/folders/([A-Za-z0-9_-]{10,128})")
    private val DRIVE_OPEN_ID_REGEX = Regex("[?&]id=([A-Za-z0-9_-]{10,128})")
    private val RAW_ID_REGEX = Regex("^[A-Za-z0-9_-]{10,128}$")

    fun buildFullMediaUrl(fileId: String): String =
        "${BASE_URL}drive/v3/files/$fileId?alt=media&supportsAllDrives=true"

    /**
     * Builds a fast, crisp thumbnail URL for grids & album covers.
     * Uses optimal pixel targets (`=s440` Wi-Fi / `=s300` metered, or caller-requested size)
     * so Drive covers load ~2× faster than oversized `=s600` downloads while staying razor-sharp.
     * NEVER falls back to `?alt=media` for videos or huge >16 MB files (preventing
     * 200+ MB video downloads from trying to render as album cover images!).
     */
    fun buildThumbnailUrl(
        thumbnailLink: String?,
        fileId: String,
        isUnmeteredWifi: Boolean,
        isVideo: Boolean = false,
        sizeBytes: Long = 0L,
        requestedMaxPx: Int = 0
    ): String? {
        val defaultPx = if (isUnmeteredWifi) 440 else 300
        val clampedPx = if (requestedMaxPx > 0) {
            requestedMaxPx.coerceIn(220, if (isUnmeteredWifi) 512 else 360)
        } else {
            defaultPx
        }
        val targetSize = "=s$clampedPx"
        if (!thumbnailLink.isNullOrBlank()) {
            return resizeThumbnailLink(thumbnailLink, targetSize)
        }
        if (isVideo || sizeBytes > MAX_DIRECT_MEDIA_THUMB_BYTES) {
            return null
        }
        return buildFullMediaUrl(fileId)
    }

    /**
     * Higher-resolution thumbnail URL dedicated to on-device AI face/group scanning (`=s1024` on
     * Wi-Fi, `=s768` on metered/videos) so smaller faces in multi-person group photos keep crisp
     * landmarks and sharp embeddings without slowing down normal grid thumbnails.
     */
    fun buildScanThumbnailUrl(
        thumbnailLink: String?,
        fileId: String,
        isUnmeteredWifi: Boolean,
        isVideo: Boolean = false,
        sizeBytes: Long = 0L
    ): String? {
        val targetPx = if (isUnmeteredWifi && !isVideo) 1024 else 768
        if (!thumbnailLink.isNullOrBlank()) {
            return resizeThumbnailLink(thumbnailLink, "=s$targetPx")
        }
        if (isVideo || sizeBytes > MAX_DIRECT_MEDIA_THUMB_BYTES) {
            return null
        }
        return buildFullMediaUrl(fileId)
    }

    /**
     * For Google Drive RAW photos (.DNG, .CR2, .CR3, .NEF, .ARW, .RAF, etc.) in the
     * full-screen viewer: upgrades Google Drive's server-rendered high-res JPEG preview
     * to `=s2400` (fast & compatible with every camera RAW codec), falling back to
     * `?alt=media` decoded by `RawImageDecoder` if no server thumbnail exists.
     */
    fun buildRawViewerUrl(thumbnailLink: String?, fileId: String, isUnmeteredWifi: Boolean): String {
        if (!thumbnailLink.isNullOrBlank()) {
            val targetSize = if (isUnmeteredWifi) "=s2400" else "=s1440"
            return resizeThumbnailLink(thumbnailLink, targetSize)
        }
        return buildFullMediaUrl(fileId)
    }

    fun resizeThumbnailLink(thumbnailLink: String, targetSize: String): String {
        val normalized = if (targetSize.startsWith("=")) targetSize else "=$targetSize"
        return when {
            THUMB_SIZE_REGEX.containsMatchIn(thumbnailLink) ->
                thumbnailLink.replace(THUMB_SIZE_REGEX, normalized)
            THUMB_WH_REGEX.containsMatchIn(thumbnailLink) ->
                thumbnailLink.replace(THUMB_WH_REGEX, normalized)
            thumbnailLink.contains("googleusercontent.com", ignoreCase = true) &&
                !thumbnailLink.contains("=") ->
                "$thumbnailLink$normalized"
            else -> thumbnailLink
        }
    }

    /**
     * Single stable disk cache key per Drive file ID (independent of Wi-Fi/cellular switches
     * and expiring `thumbnailLink` URLs) so cached Drive covers load instantaneously offline.
     */
    fun stableThumbDiskKey(fileId: String): String = "drive_thumb_v4_$fileId"

    fun thumbnailCacheKey(fileId: String, @Suppress("UNUSED_PARAMETER") isUnmeteredWifi: Boolean): String =
        stableThumbDiskKey(fileId)

    fun stableThumbMemoryKey(fileId: String): String = "thumb_mem_$fileId"

    fun fullResMemoryKey(fileId: String): String = "full_mem_$fileId"

    fun extractFolderId(rawInput: String): String? {
        val trimmed = rawInput.trim()
        if (trimmed.isEmpty()) return null

        DRIVE_FOLDER_URL_REGEX.find(trimmed)?.groupValues?.getOrNull(1)?.let { return it }
        DRIVE_OPEN_ID_REGEX.find(trimmed)?.groupValues?.getOrNull(1)?.let { return it }
        if (RAW_ID_REGEX.matches(trimmed)) return trimmed
        return null
    }
}
