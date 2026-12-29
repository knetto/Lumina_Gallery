package com.luminagallery.drive.domain.model

import androidx.compose.runtime.Immutable
import kotlin.math.hypot

enum class MediaType {
    PHOTO,
    VIDEO,
    RAW
}

enum class FolderViewMode {
    HIERARCHY,
    FLATTENED
}

enum class ThemeMode {
    AMOLED_BLACK,
    DARK,
    LIGHT,
    SYSTEM
}

enum class CredentialSource {
    GOOGLE_SIGN_IN,
    ENCRYPTED_PREFS,
    BUNDLED_ASSETS
}

@Immutable
sealed interface ServiceAccountState {
    data object NotConfigured : ServiceAccountState

    @Immutable
    data class Configured(
        val clientEmail: String,
        val projectId: String,
        val source: CredentialSource
    ) : ServiceAccountState
}

@Immutable
data class NetworkState(
    val isOnline: Boolean = true,
    val isUnmeteredWifi: Boolean = true
)

enum class MainTab {
    PICTURES,
    ALBUMS,
    STORIES
}

enum class AlbumSortMode(val label: String) {
    CUSTOM("Custom order"),
    NAME_ASC("Name (A–Z)"),
    COUNT_DESC("Most items"),
    DATE_DESC("Recently updated")
}

enum class AlbumsTabFilter(val label: String) {
    ALL("All albums"),
    ON_DEVICE("On device"),
    GOOGLE_DRIVE("Google Drive"),
    COLLECTIONS("Collections")
}

enum class AlbumMediaFilter(val label: String) {
    ALL("All"),
    IMAGES("Images"),
    VIDEOS("Videos"),
    RAW("RAW"),
    FAVORITES("Favorites")
}

enum class AlbumMediaGroupBy(val label: String, val chipLabel: String) {
    NONE("No grouping", "Flat"),
    DAY("Date (Day)", "By day"),
    MONTH("Month", "By month")
}

enum class AlbumMediaSort(val label: String, val chipLabel: String) {
    DATE_DESC("Date created (Newest)", "Newest"),
    DATE_ASC("Date created (Oldest)", "Oldest"),
    NAME_ASC("Name (A–Z)", "A–Z"),
    SIZE_DESC("File size (Largest)", "Largest")
}

@Immutable
data class SidebarAlbumNode(
    val gridItem: AlbumGridItem,
    val children: List<SidebarAlbumNode> = emptyList()
)

@Immutable
data class DuplicateCluster(
    val clusterKey: String,
    val sizeBytes: Long,
    val items: List<MediaItem>
)

enum class SpecialGalleryFilter(val title: String) {
    VIDEOS("Videos"),
    FAVORITES("Favorites"),
    RECENT("Recent"),
    TRASH("Trash")
}

enum class StoryKind(val chipLabel: String) {
    ON_THIS_DAY("On this day"),
    TRIP_RECAP("Trip"),
    DAY_TRIP("Day trip"),
    WEEKEND_ESCAPE("Weekend"),
    DAY_SPOTLIGHT("Day"),
    PERSON_SPOTLIGHT("Person"),
    PET_SPOTLIGHT("Pet"),
    TOGETHER("Together"),
    FAVORITES("Favorites"),
    MONTHLY_CHAPTER("Month"),
    SEASON_CHAPTER("Season"),
    VIDEO_REEL("Videos"),
    CAMERA_CRAFT("Camera"),
    AI_SCENE_THEME("Highlight"),
    VISUAL_ECHOES("Similar"),
    CUSTOM("Custom")
}

enum class StoryLook(
    val label: String,
    val tagline: String,
    val exposure: Float = 0f,
    val brightness: Float = 0f,
    val contrast: Float = 0f,
    val saturation: Float = 0f,
    val warmth: Float = 0f,
    val fade: Float = 0f,
    val accentArgb: Long = 0xFF4E8BFFL
) {
    NATURAL("Original", "True colors", accentArgb = 0xFF7FA8FFL),
    GOLDEN(
        label = "Golden Hour",
        tagline = "Warm sunlit glow",
        exposure = 0.06f,
        contrast = 0.12f,
        saturation = 0.16f,
        warmth = 0.56f,
        accentArgb = 0xFFFFA94DL
    ),
    FILM_35MM(
        label = "35mm Film",
        tagline = "Analog nostalgic fade",
        contrast = 0.14f,
        saturation = -0.10f,
        warmth = 0.24f,
        fade = 0.26f,
        accentArgb = 0xFFE8A87CL
    ),
    CINEMA(
        label = "Cinema",
        tagline = "Moody film grade",
        contrast = 0.26f,
        saturation = -0.16f,
        warmth = -0.15f,
        fade = 0.15f,
        accentArgb = 0xFF38BDF8L
    ),
    VIVID(
        label = "Vivid Pop",
        tagline = "Crisp punchy color",
        brightness = 0.04f,
        contrast = 0.22f,
        saturation = 0.34f,
        accentArgb = 0xFFFF6B8BL
    ),
    DREAMY(
        label = "Soft Matte",
        tagline = "Airy pastel tone",
        contrast = -0.08f,
        saturation = -0.10f,
        warmth = 0.16f,
        fade = 0.34f,
        accentArgb = 0xFFC084FCL
    ),
    MOODY_COOL(
        label = "Nordic Cool",
        tagline = "Crisp twilight tones",
        contrast = 0.18f,
        saturation = 0.04f,
        warmth = -0.44f,
        fade = 0.12f,
        accentArgb = 0xFF5CE1E6L
    ),
    NOIR(
        label = "Noir B&W",
        tagline = "Gallery monochrome",
        exposure = -0.05f,
        contrast = 0.42f,
        saturation = -1.0f,
        fade = 0.08f,
        accentArgb = 0xFFD4D4D8L
    )
}

enum class MagicEditFrame(val label: String) {
    NONE("Clean"),
    POLAROID("Polaroid"),
    FILM_35MM("35mm Film"),
    GALLERY_MAT("Gallery Mat"),
    CINEMA_WIDE("Cinema 21:9")
}

enum class CollageAspectRatio(val label: String, val ratio: Float) {
    SQUARE("1:1", 1f),
    PORTRAIT_4_5("4:5", 0.8f),
    CLASSIC_3_4("3:4", 0.75f),
    STORY_9_16("9:16", 9f / 16f),
    WIDE_16_9("16:9", 16f / 9f)
}

enum class CollageBackdropPreset(
    val label: String,
    val startArgb: Long,
    val endArgb: Long,
    val isDark: Boolean
) {
    OBSIDIAN("Obsidian", 0xFF0A0A0EL, 0xFF14141CL, isDark = true),
    CRISP_WHITE("Pure White", 0xFFFFFFFFL, 0xFFF7F7FAL, isDark = false),
    WARM_PAPER("Warm Cream", 0xFFF5EFE6L, 0xFFEAE0D0L, isDark = false),
    AURORA("Aurora", 0xFF0E1B36L, 0xFF24133BL, isDark = true),
    SUNSET("Sunset", 0xFF3E192DL, 0xFF8C3F37L, isDark = true),
    OCEAN("Ocean", 0xFF092434L, 0xFF15475EL, isDark = true),
    SAGE("Sage", 0xFFDCE6DCL, 0xFFC8D7CAL, isDark = false),
    BLUSH("Blush", 0xFFF4DFD8L, 0xFFE8C8BFL, isDark = false),
    CHARCOAL("Charcoal", 0xFF1B1C22L, 0xFF292B36L, isDark = true)
}

enum class CollageCaptionFont(val label: String) {
    EDITORIAL_SERIF("Editorial"),
    MODERN_SANS("Clean"),
    FILM_MONO("35mm Mono")
}

enum class PremadeCollageKind(val label: String) {
    DAY_RECAP("Day"),
    TRIP_POSTCARD("Trip"),
    PERSON_COLLAGE("Person"),
    PET_COLLAGE("Pet"),
    FAVORITES_GRID("Favorites"),
    MONTH_MOSAIC("Month"),
    VISUAL_VIBE("Visual match")
}

@Immutable
data class StoryAiThemeInput(
    val themeId: String,
    val title: String,
    val itemIds: List<String>
)

@Immutable
data class StoryPersonInput(
    val personId: String,
    val name: String,
    val isPet: Boolean,
    val speciesLabel: String? = null,
    val isFavorite: Boolean = false,
    val coverPhotoId: String? = null,
    val avatarCropPath: String? = null,
    val photoIds: Set<String>
)

@Immutable
data class GalleryStory(
    val id: String,
    val title: String,
    val subtitle: String,
    val dateRangeLabel: String,
    val daySpanLabel: String?,
    val category: StoryCategory,
    val coverItem: MediaItem,
    val items: List<MediaItem>,
    val isNew: Boolean = false,
    val isFavorited: Boolean = false,
    val kind: StoryKind = StoryKind.DAY_SPOTLIGHT,
    val defaultLook: StoryLook = StoryLook.NATURAL,
    val locationLabel: String? = null,
    val badgeLabel: String? = null,
    val accentColorArgb: Long = 0xFF4E8BFFL,
    val previewItems: List<MediaItem> = emptyList(),
    val personId: String? = null,
    val avatarCropPath: String? = null
)

enum class StoryCategory {
    FEATURED,
    TRIP,
    DAY_TRIP,
    PERSON,
    PET,
    AI_HIGHLIGHT,
    OTHER
}

@Immutable
data class PremadeCollage(
    val id: String,
    val title: String,
    val subtitle: String,
    val stampLabel: String,
    val kind: PremadeCollageKind,
    val items: List<MediaItem>,
    val layoutName: String,
    val aspectRatio: CollageAspectRatio = CollageAspectRatio.PORTRAIT_4_5,
    val backdrop: CollageBackdropPreset = CollageBackdropPreset.OBSIDIAN,
    val look: StoryLook = StoryLook.NATURAL,
    val showCaptionStamp: Boolean = true,
    val captionFont: CollageCaptionFont = CollageCaptionFont.EDITORIAL_SERIF,
    val accentColorArgb: Long = 0xFF4E8BFFL
)

@Immutable
data class StoryMagicEdit(
    val id: String,
    val title: String,
    val subtitle: String,
    val badge: String,
    val item: MediaItem,
    val look: StoryLook,
    val frame: MagicEditFrame,
    val intensity: Float = 0.88f,
    val showDateStamp: Boolean = true,
    val stampText: String = "",
    val accentColorArgb: Long = 0xFFFFA94DL
)

@Immutable
data class StoryDayBucket(
    val id: String,
    val title: String,
    val subtitle: String,
    val locationLabel: String?,
    val items: List<MediaItem>
)

@Immutable
data class StoriesFeedData(
    val stories: List<GalleryStory> = emptyList(),
    val premadeCollages: List<PremadeCollage> = emptyList(),
    val magicEdits: List<StoryMagicEdit> = emptyList(),
    val dayBuckets: List<StoryDayBucket> = emptyList()
)

@Immutable
data class GeoTaggedMediaItem(
    val item: MediaItem,
    val latitude: Double,
    val longitude: Double
)

@Immutable
data class LocationPhotoGroup(
    val locationKey: String,
    val displayName: String,
    val country: String = "",
    val subtitle: String,
    val latitude: Double,
    val longitude: Double,
    val coverItem: MediaItem,
    val items: List<MediaItem>,
    val geoItems: List<GeoTaggedMediaItem> = emptyList()
)

enum class CleanOutCategory(val title: String, val description: String) {
    LARGE_FILES("Large videos & files", "Files larger than 50 MB taking up space"),
    DUPLICATES("Duplicate files", "Exact copies found across your storage"),
    BURST_SIMILAR("Similar burst shots", "Rapid shots taken within 2 seconds"),
    OLD_SCREENSHOTS("Old screenshots", "Screenshots older than 30 days"),
    RECEIPTS_AND_DOCS("Receipts & documents", "Receipts, invoices & printed docs older than 14 days")
}

@Immutable
data class CleanOutGroup(
    val category: CleanOutCategory,
    val items: List<MediaItem>,
    val reclaimableBytes: Long,
    val preselectedIds: Set<String>,
    val duplicateClusters: List<DuplicateCluster> = emptyList(),
    val bestShotIds: Set<String> = emptySet(),
    val bestShotReasonById: Map<String, String> = emptyMap()
)

@Immutable
data class DriveFolder(
    val id: String,
    val parentId: String?,
    val name: String,
    val subfolderCount: Int,
    val mediaCount: Int,
    val coverThumbnailLink: String?,
    val coverItemId: String?,
    val modifiedTimeEpochMs: Long,
    val isPinned: Boolean = false,
    val isLocal: Boolean = false,
    val coverIsVideo: Boolean = false,
    val coverSizeBytes: Long = 0L,
    val previewCovers: List<AlbumCoverPreview> = emptyList(),
    val relativePath: String? = null,
    val isLocked: Boolean = false
)

@Immutable
data class AlbumCoverPreview(
    val itemId: String,
    val thumbnailLink: String?,
    val isLocal: Boolean,
    val isVideo: Boolean = false,
    val sizeBytes: Long = 0L,
    val sourceAlbumId: String? = null,
    val isNestedCollage: Boolean = false
)

/**
 * Pure-Kotlin 2D spatial layout math matching 1/2/3/4 split album/collection covers directly
 * to the visual top-left block inside a `columns`-column grid (zero X-crossing!).
 */
internal object AlbumCoverGridMath {
    /**
     * Selects up to 4 item indices from a `columns`-column grid so a 1/2/3/4 split cover
     * spatially matches the exact visual layout inside the opened folder:
     *  - 1 item  -> [0]
     *  - 2 items -> [0, 1]              (Row 0 Col 0, Row 0 Col 1)
     *  - 3 items -> [0, 1, 2]           (all 3 items)
     *  - >= C+2  -> [0, 1, C, C+1]      (exact top-left 2x2 visual block of the C-column grid!)
     *  - == C+1  -> [0, 1, C, 2]        (C >= 3: Row 0 Col 0/1 + Row 1 Col 0 straight, Col 2 fills BR)
     *  - == 4 (C >= 4) -> [0, 1, 2, 3]
     */
    fun selectSpatialCoverIndices(itemCount: Int, columns: Int): List<Int> {
        if (itemCount <= 0) return emptyList()
        val cols = columns.coerceIn(2, 5)
        return when {
            itemCount == 1 -> listOf(0)
            itemCount == 2 -> listOf(0, 1)
            itemCount == 3 -> listOf(0, 1, 2)
            itemCount >= cols + 2 -> listOf(0, 1, cols, cols + 1)
            itemCount == cols + 1 && cols >= 3 -> listOf(0, 1, cols, 2)
            else -> listOf(0, 1, 2, 3)
        }
    }

    /**
     * Picks up to 4 covers aligned to the visual top-left 2x2 grid block. If a preferred grid
     * slot is locked or coverless, backfills cleanly from the next remaining coverable item
     * while preserving spatial order for all intact slots.
     */
    fun <T> selectSpatialCovers(
        items: List<T>,
        columns: Int,
        coverOf: (T) -> AlbumCoverPreview?
    ): List<AlbumCoverPreview> {
        if (items.isEmpty()) return emptyList()
        val preferred = selectSpatialCoverIndices(items.size, columns)
        val out = ArrayList<AlbumCoverPreview>(4)
        val usedIndices = HashSet<Int>(4)
        for (idx in preferred) {
            val cover = coverOf(items[idx])
            if (cover != null) {
                out.add(cover)
                usedIndices.add(idx)
            }
        }
        val desiredCount = preferred.size
        if (out.size < desiredCount) {
            for (idx in items.indices) {
                if (out.size >= desiredCount) break
                if (idx in usedIndices) continue
                val cover = coverOf(items[idx])
                if (cover != null) {
                    out.add(cover)
                    usedIndices.add(idx)
                }
            }
        }
        return out
    }

    /**
     * Computes radial diagonal wave index (`0, 1, 2, ...`) for leftover folders outside the
     * expanding 2x2 hero block so they ripple outward smoothly around it.
     */
    fun computeLeftoverWaveIndex(gridIndex: Int, columns: Int): Int {
        val cols = columns.coerceIn(2, 5)
        val row = (gridIndex / cols).coerceAtLeast(0)
        val col = (gridIndex % cols).coerceAtLeast(0)
        return (row + col - 2).coerceAtLeast(0)
    }

    data class OriginSlideDp(
        val xDp: Float,
        val yDp: Float
    )

    /**
     * Computes origin-aware radial wave indices for leftover cards outside an expanding collage
     * hero block so cards nearest the tapped screen corner arrive first and equidistant peers
     * settle together cleanly.
     */
    fun computeOriginAwareLeftoverWaves(
        leftoverGridIndices: List<Int>,
        columns: Int,
        totalItems: Int,
        originX: Float,
        originY: Float,
        groupEps: Float = 0.14f
    ): Map<Int, Int> {
        if (leftoverGridIndices.isEmpty()) return emptyMap()
        val cols = columns.coerceIn(2, 5)
        val rows = ((totalItems.coerceAtLeast(1) + cols - 1) / cols).coerceAtLeast(1)
        val ox = originX.coerceIn(0f, 1f)
        val oy = originY.coerceIn(0f, 1f)
        val safeEps = groupEps.coerceAtLeast(0f)

        val entries = leftoverGridIndices.map { gridIdx ->
            val row = (gridIdx / cols).coerceAtLeast(0)
            val col = (gridIdx % cols).coerceAtLeast(0)
            val nx = if (cols > 1) col.toFloat() / (cols - 1).toFloat() else 0.5f
            val ny = if (rows > 1) row.toFloat() / (rows - 1).toFloat() else 0.5f
            val dist = hypot((nx - ox).toDouble(), (ny - oy).toDouble()).toFloat()
            gridIdx to dist
        }.sortedWith(compareBy<Pair<Int, Float>> { it.second }.thenBy { it.first })

        val out = LinkedHashMap<Int, Int>(entries.size)
        var wave = 0
        var anchorDist = entries.first().second
        for ((gridIdx, dist) in entries) {
            if (dist - anchorDist > safeEps) {
                wave++
                anchorDist = dist
            }
            out[gridIdx] = wave
        }
        return out
    }

    /**
     * Subtle directional slide vector (in dp) pointing from a leftover card toward the tapped
     * origin corner so cards glide outward in physical harmony with the expanding folder.
     */
    fun computeOriginAwareSlideDp(
        gridIndex: Int,
        columns: Int,
        totalItems: Int,
        originX: Float,
        originY: Float,
        maxSlideDp: Float = 8f
    ): OriginSlideDp {
        val cols = columns.coerceIn(2, 5)
        val rows = ((totalItems.coerceAtLeast(1) + cols - 1) / cols).coerceAtLeast(1)
        val ox = originX.coerceIn(0f, 1f)
        val oy = originY.coerceIn(0f, 1f)
        val row = (gridIndex / cols).coerceAtLeast(0)
        val col = (gridIndex % cols).coerceAtLeast(0)
        val nx = if (cols > 1) col.toFloat() / (cols - 1).toFloat() else 0.5f
        val ny = if (rows > 1) row.toFloat() / (rows - 1).toFloat() else 0.5f
        val safeMax = maxSlideDp.coerceAtLeast(0f)
        return OriginSlideDp(
            xDp = ((ox - nx) * safeMax).coerceIn(-safeMax, safeMax),
            yDp = ((oy - ny) * safeMax).coerceIn(-safeMax, safeMax)
        )
    }

    /**
     * Computes origin-anchored radial wave indices for ALL visible child albums when a Collection
     * or multi-subfolder Drive album opens via the cohesive growing container morph (e.g. from the
     * bottom of the screen where per-tile 2x2 flight is intentionally disabled).
     *
     * Uses realistic viewport row positions (`0.18 + row * 0.22`) instead of normalizing row
     * index against `rows - 1`, so short 1–2 row collections opened from the bottom ripple cleanly
     * from the cards closest to the expanding folder outward instead of inverting row distances.
     */
    fun computeContainerOpenWaves(
        itemGridIndices: List<Int>,
        columns: Int,
        originX: Float,
        originY: Float,
        groupEps: Float = 0.085f
    ): Map<Int, Int> {
        if (itemGridIndices.isEmpty()) return emptyMap()
        val cols = columns.coerceIn(2, 5)
        val ox = originX.coerceIn(0f, 1f)
        val oy = originY.coerceIn(0f, 1f)
        val safeEps = groupEps.coerceAtLeast(0f)

        val entries = itemGridIndices.map { gridIdx ->
            val row = (gridIdx / cols).coerceAtLeast(0)
            val col = (gridIdx % cols).coerceAtLeast(0)
            val nx = if (cols > 1) col.toFloat() / (cols - 1).toFloat() else 0.5f
            val screenY = (0.18f + row * 0.22f).coerceAtMost(0.92f)
            val dx = (nx - ox) * 0.58f
            val dy = screenY - oy
            val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
            gridIdx to dist
        }.sortedWith(compareBy<Pair<Int, Float>> { it.second }.thenBy { it.first })

        val out = LinkedHashMap<Int, Int>(entries.size)
        var wave = 0
        var anchorDist = entries.first().second
        for ((gridIdx, dist) in entries) {
            if (dist - anchorDist > safeEps) {
                wave++
                anchorDist = dist
            }
            out[gridIdx] = wave
        }
        return out
    }

    /**
     * Directional slide vector (in dp) matched to the expanding container morph's momentum.
     * For bottom-of-screen opens (`originY >= 0.55f`), every visible row glides cleanly UPWARD
     * (`yDp > 0f`) with progressive vertical parallax fan so child cards unfold smoothly with the
     * rising folder container rather than sliding backwards or popping in flat.
     */
    fun computeContainerOpenSlideDp(
        gridIndex: Int,
        columns: Int,
        originX: Float,
        originY: Float,
        maxSlideDp: Float = 16f
    ): OriginSlideDp {
        val cols = columns.coerceIn(2, 5)
        val ox = originX.coerceIn(0f, 1f)
        val oy = originY.coerceIn(0f, 1f)
        val row = (gridIndex / cols).coerceAtLeast(0)
        val col = (gridIndex % cols).coerceAtLeast(0)
        val nx = if (cols > 1) col.toFloat() / (cols - 1).toFloat() else 0.5f
        val screenY = (0.18f + row * 0.22f).coerceAtMost(0.92f)
        val safeMax = maxSlideDp.coerceAtLeast(0f)
        val xLimit = safeMax * 0.55f
        val xDp = ((ox - nx) * xLimit).coerceIn(-xLimit, xLimit)
        val yDp = if (oy >= 0.55f) {
            val upwardBias = ((oy - screenY).coerceAtLeast(0f) + 0.35f).coerceIn(0.35f, 1f)
            safeMax * upwardBias
        } else {
            ((oy - screenY) * safeMax).coerceIn(-safeMax, safeMax)
        }
        return OriginSlideDp(xDp = xDp, yDp = yDp)
    }

    /**
     * Computes compressed diagonal wave indices (`0, 1, 2, ...`) radiating outward from the
     * top-left 2x2 flying collage hero block so leftover albums ripple cleanly around the
     * arriving hero covers regardless of whether the folder was tapped at top, middle, or bottom.
     */
    fun computeLeftoverBloomWaves(
        leftoverGridIndices: List<Int>,
        columns: Int
    ): Map<Int, Int> {
        if (leftoverGridIndices.isEmpty()) return emptyMap()
        val cols = columns.coerceIn(2, 5)
        val rawWaves = leftoverGridIndices.map { gridIdx ->
            val row = (gridIdx / cols).coerceAtLeast(0)
            val col = (gridIdx % cols).coerceAtLeast(0)
            gridIdx to (row + col - 2).coerceAtLeast(0)
        }
        val distinctSorted = rawWaves.map { it.second }.distinct().sorted()
        val rankByRaw = HashMap<Int, Int>(distinctSorted.size * 2)
        distinctSorted.forEachIndexed { rank, raw -> rankByRaw[raw] = rank }
        val out = LinkedHashMap<Int, Int>(rawWaves.size)
        for ((gridIdx, raw) in rawWaves) {
            out[gridIdx] = rankByRaw[raw] ?: 0
        }
        return out
    }

    /**
     * Full-amplitude upward glide + gentle outward fan from the top-left 2x2 hero block for
     * leftover albums on per-tile collage opens (eliminating near-zero `1dp` dead rows on bottom
     * opens so every remaining album clearly and smoothly blooms into place).
     */
    fun computeLeftoverBloomSlideDp(
        gridIndex: Int,
        columns: Int,
        maxSlideDp: Float = 18f
    ): OriginSlideDp {
        val cols = columns.coerceIn(2, 5)
        val row = (gridIndex / cols).coerceAtLeast(0)
        val col = (gridIndex % cols).coerceAtLeast(0)
        val safeMax = maxSlideDp.coerceAtLeast(0f)
        val xDp = if (row < 2 && col >= 2) -safeMax * 0.28f else 0f
        return OriginSlideDp(xDp = xDp, yDp = safeMax)
    }
}

@Immutable
sealed interface AlbumGridItem {
    val itemId: String
    val itemKind: String
    val displayName: String
    val sortOrder: Int

    @Immutable
    data class AlbumEntry(
        val folder: DriveFolder,
        override val sortOrder: Int
    ) : AlbumGridItem {
        override val itemId: String get() = folder.id
        override val itemKind: String get() = if (folder.isLocal) KIND_LOCAL else KIND_DRIVE
        override val displayName: String get() = folder.name
    }

    @Immutable
    data class CollectionEntry(
        val id: String,
        val name: String,
        val parentCollectionId: String?,
        val childCount: Int,
        val totalMediaCount: Int,
        val previewCovers: List<AlbumCoverPreview>,
        val hasDriveChild: Boolean,
        override val sortOrder: Int
    ) : AlbumGridItem {
        override val itemId: String get() = id
        override val itemKind: String get() = KIND_COLLECTION
        override val displayName: String get() = name
    }

    companion object {
        const val KIND_LOCAL = "LOCAL_ALBUM"
        const val KIND_DRIVE = "DRIVE_ROOT"
        const val KIND_COLLECTION = "COLLECTION"
    }
}

@Immutable
data class ExifMetadata(
    val cameraMake: String?,
    val cameraModel: String?,
    val lens: String?,
    val aperture: Float?,
    val exposureTime: Float?,
    val isoSpeed: Int?,
    val focalLength: Float?,
    val dateTakenDisplay: String?,
    val focalLength35mm: Int? = null,
    val exposureBiasEv: Float? = null,
    val flashDescription: String? = null,
    val whiteBalance: String? = null,
    val meteringMode: String? = null,
    val colorSpace: String? = null,
    val digitalZoomRatio: Float? = null,
    val software: String? = null,
    val orientationLabel: String? = null,
    val exifDateOriginal: String? = null,
    val latitude: Double? = null,
    val longitude: Double? = null,
    val altitudeMeters: Double? = null,
    val locationAddress: String? = null,
    val videoFrameRate: Float? = null,
    val videoBitrateBps: Long? = null,
    val videoCodec: String? = null,
    val audioSummary: String? = null,
    val exposureMode: String? = null
) {
    val hasCameraDetails: Boolean
        get() = !cameraMake.isNullOrBlank() ||
            !cameraModel.isNullOrBlank() ||
            !lens.isNullOrBlank() ||
            aperture != null ||
            exposureTime != null ||
            isoSpeed != null ||
            focalLength != null

    val hasLocation: Boolean
        get() = latitude != null && longitude != null &&
            (latitude != 0.0 || longitude != 0.0) &&
            latitude in -90.0..90.0 && longitude in -180.0..180.0

    val cameraDisplayName: String?
        get() = when {
            !cameraMake.isNullOrBlank() && !cameraModel.isNullOrBlank() -> {
                if (cameraModel.startsWith(cameraMake, ignoreCase = true)) {
                    cameraModel
                } else {
                    "$cameraMake $cameraModel"
                }
            }
            !cameraModel.isNullOrBlank() -> cameraModel
            !cameraMake.isNullOrBlank() -> cameraMake
            else -> null
        }
}

@Immutable
data class MediaItem(
    val id: String,
    val parentId: String?,
    val name: String,
    val mimeType: String,
    val mediaType: MediaType,
    val sizeBytes: Long,
    val createdTimeEpochMs: Long,
    val monthYearLabel: String,
    val fullDateLabel: String,
    val thumbnailLink: String?,
    val width: Int?,
    val height: Int?,
    val rotation: Int?,
    val durationMillis: Long?,
    val exif: ExifMetadata,
    val isLocal: Boolean = false,
    val localContentUri: String? = null,
    val relativePath: String? = null,
    val storagePath: String? = null,
    val daySectionLabel: String = monthYearLabel,
    val dateRecoveredFromFilename: Boolean = false,
    val fileModifiedEpochMs: Long = 0L,
    val ownerPackageName: String? = null
) {
    val isVideo: Boolean get() = mediaType == MediaType.VIDEO
    val isRaw: Boolean get() = mediaType == MediaType.RAW

    val effectiveWidth: Int?
        get() = if (rotation == 90 || rotation == 270) height else width

    val effectiveHeight: Int?
        get() = if (rotation == 90 || rotation == 270) width else height

    val aspectRatio: Float
        get() {
            val w = effectiveWidth ?: return 1f
            val h = effectiveHeight ?: return 1f
            return if (w > 0 && h > 0) (w.toFloat() / h.toFloat()).coerceIn(0.4f, 2.5f) else 1f
        }
}

@Immutable
data class BreadcrumbItem(
    val id: String,
    val name: String
)

@Immutable
data class DateSectionHeader(
    val label: String,
    val itemCount: Int
)

@Immutable
data class StorageStats(
    val diskCacheUsedBytes: Long,
    val maxCacheLimitMb: Int,
    val cachedMediaCount: Int,
    val cachedFolderCount: Int
)

@Immutable
data class SyncStatus(
    val isSyncing: Boolean = false,
    val lastSyncEpochMs: Long? = null,
    val initialScanComplete: Boolean = false,
    val errorMessage: String? = null
)

@Immutable
data class UserPreferences(
    val maxCacheSizeMb: Int = 500,
    val themeMode: ThemeMode = ThemeMode.AMOLED_BLACK,
    val dynamicColor: Boolean = true,
    val gridColumns: Int = 4,
    val albumGridColumns: Int = 3,
    val backgroundSyncEnabled: Boolean = false,
    val albumSortMode: AlbumSortMode = AlbumSortMode.CUSTOM,
    val defaultStartTab: MainTab = MainTab.ALBUMS,
    val showDayLocationHeaders: Boolean = true,
    val showAlbumSidebarDefault: Boolean = true,
    val showCloudBadges: Boolean = true,
    val autoPlayVideos: Boolean = true,
    val startVideosMuted: Boolean = false,
    val loopVideos: Boolean = false,
    val showViewerFilmstrip: Boolean = true,
    val maxViewerBrightness: Boolean = false,
    val keepScreenOnViewer: Boolean = true,
    val swipeDownToDismiss: Boolean = true,
    val prefetchAdjacentMedia: Boolean = true,
    val wifiOnlyHighRes: Boolean = true,
    val externalGalleryPackage: String = "",
    val externalGalleryLabel: String = "",
    val autoCheckUpdates: Boolean = true,
    val stripLocationOnShare: Boolean = true,
    val lockHiddenAlbums: Boolean = false,
    val skipYoungChildrenInPeople: Boolean = false,
    val enabledPetSpecies: Set<String> = DEFAULT_ENABLED_PET_SPECIES,
    val qwenSceneReasoningEnabled: Boolean = true,
    val qwenChargingOnly: Boolean = true,
    // Null preserves previously imported AdaFace models without opting new installs in.
    val adaFaceEnabled: Boolean? = null,
    val lvFaceVerifierEnabled: Boolean = true,
    // Opt-in read-only JSON audit export for ADB diagnostics (never modifies photos or DB rows).
    val developerAiDiagnostics: Boolean = false,
    // Opt-in live AI recognition telemetry stream (logcat `LuminaAiMonitor` + diagnostics JSONL).
    val developerAiLiveMonitor: Boolean = false
) {
    companion object {
        val DEFAULT_ENABLED_PET_SPECIES: Set<String> = linkedSetOf(
            "PET_DOG",
            "PET_CAT",
            "PET_RABBIT",
            "PET_GUINEA_PIG",
            "PET_SMALL"
        )

        val ALL_PET_SPECIES: Set<String> = linkedSetOf(
            "PET_DOG",
            "PET_CAT",
            "PET_RABBIT",
            "PET_GUINEA_PIG",
            "PET_SMALL",
            "PET_BIRD",
            "PET_HORSE",
            "PET_REPTILE"
        )
    }
}
