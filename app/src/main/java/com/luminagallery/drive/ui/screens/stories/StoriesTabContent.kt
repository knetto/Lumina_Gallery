package com.luminagallery.drive.ui.screens.stories

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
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
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesomeMosaic
import androidx.compose.material.icons.rounded.Casino
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.Explore
import androidx.compose.material.icons.rounded.LocationOn
import androidx.compose.material.icons.rounded.PhotoFilter
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Shuffle
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminagallery.drive.data.repository.CollageLayoutMode
import com.luminagallery.drive.data.repository.StoryCurator
import com.luminagallery.drive.domain.model.CollageAspectRatio
import com.luminagallery.drive.domain.model.CollageBackdropPreset
import com.luminagallery.drive.domain.model.CollageCaptionFont
import com.luminagallery.drive.domain.model.GalleryStory
import com.luminagallery.drive.domain.model.MagicEditFrame
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.PremadeCollage
import com.luminagallery.drive.domain.model.StoriesFeedData
import com.luminagallery.drive.domain.model.StoryCategory
import com.luminagallery.drive.domain.model.StoryKind
import com.luminagallery.drive.domain.model.StoryLook
import com.luminagallery.drive.domain.model.StoryMagicEdit
import com.luminagallery.drive.ui.components.AnimatedFavoriteIcon
import com.luminagallery.drive.ui.components.AnimatedStoriesNavIcon
import com.luminagallery.drive.ui.components.ShimmerBox
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlin.math.abs

private data class StoryCardOrigin(
    val rectInScreen: Rect,
    val cornerRadius: Dp
)

private enum class ChapterFilter(val label: String) {
    ALL("All"),
    MONTHS("Months"),
    SEASONS("Seasons"),
    VIDEOS("Videos"),
    FAVORITES("Favorites"),
    RAW("RAW")
}

private fun measureRectInScreen(
    coords: LayoutCoordinates,
    hostView: android.view.View,
    outLoc: IntArray
): Rect? {
    if (!coords.isAttached) return null
    val r = coords.boundsInRoot()
    if (r.width <= 1f || r.height <= 1f) return null
    hostView.getLocationOnScreen(outLoc)
    val ox = outLoc[0].toFloat()
    val oy = outLoc[1].toFloat()
    return Rect(r.left + ox, r.top + oy, r.right + ox, r.bottom + oy)
}

/**
 * Next-Generation Lumina Stories & Creative Studio Tab:
 *  1. Living Editorial Hero Pager with scroll-linked parallax, gentle live Ken Burns breath,
 *     multi-photo stack peek, morphing pill indicator, and 1-tap Play / Collage / Favorite.
 *  2. Tactile Creative Studio Launcher Strip (Collage Maker, Remix a Day, Custom Story, Photo Map).
 *  3. Ready-Made Day & Trip Collages rendered LIVE as physical Polaroid / Bento / 35mm Film / Postcard
 *     artifacts with 1-tap remix & shuffle.
 *  4. Auto-Styled Magic Edits of Days & Trips with live framing & interactive Before/After Studio.
 *  5. Travel-Passport Trips Carousel with mini filmstrip previews & direct Postcard maker.
 *  6. Filterable Editorial Chapters & Reels grid with multi-photo mosaic covers.
 */
@Composable
fun StoriesTabContent(
    feed: StoriesFeedData,
    allPhotos: List<MediaItem>,
    isStoriesLoaded: Boolean = true,
    isUnmeteredWifi: Boolean,
    onToggleFavoriteStory: (GalleryStory) -> Unit,
    onOpenLocations: () -> Unit,
    onOpenPhotoViewer: ((MediaItem) -> Unit)? = null,
    onOpenPhotoEditor: ((MediaItem) -> Unit)? = null,
    onShowMessage: (String) -> Unit = {},
    onActiveHeroAccentChanged: ((Color) -> Unit)? = null,
    openCollageStudioSignal: Int = 0,
    modifier: Modifier = Modifier
) {
    val haptic = LocalHapticFeedback.current
    val hostView = LocalView.current
    val locBuf = remember { IntArray(2) }

    var activeStory by remember { mutableStateOf<GalleryStory?>(null) }
    var activeStoryOrigin by remember { mutableStateOf<StoryCardOrigin?>(null) }
    var collageStudioRequest by remember { mutableStateOf<CollageStudioRequest?>(null) }
    var activeMagicEdit by remember { mutableStateOf<StoryMagicEdit?>(null) }
    var showCustomStoryPicker by remember { mutableStateOf(false) }
    var collageShuffleSeed by remember { mutableIntStateOf(0) }
    var chapterFilter by remember { mutableStateOf(ChapterFilter.ALL) }

    val cardOrigins = remember { mutableStateMapOf<String, StoryCardOrigin>() }

    val stories = feed.stories
    val featured = remember(stories) { stories.filter { it.category == StoryCategory.FEATURED } }
    val trips = remember(stories) { stories.filter { it.category == StoryCategory.TRIP } }
    val otherStories = remember(stories) { stories.filter { it.category == StoryCategory.OTHER } }

    // Allow parent header "+" button to open Collage Studio directly
    var handledCollageSignal by remember { mutableIntStateOf(openCollageStudioSignal) }
    LaunchedEffect(openCollageStudioSignal) {
        if (openCollageStudioSignal > handledCollageSignal) {
            handledCollageSignal = openCollageStudioSignal
            collageStudioRequest = CollageStudioRequest(
                initialItems = emptyList(),
                openPickerImmediately = true
            )
        }
    }

    // Reorder/remix premade collages playfully when user taps "Shuffle"
    val displayedCollages = remember(feed.premadeCollages, collageShuffleSeed) {
        if (collageShuffleSeed == 0 || feed.premadeCollages.size <= 1) {
            feed.premadeCollages
        } else {
            val layouts = listOf(
                CollageLayoutMode.BENTO_EDITORIAL,
                CollageLayoutMode.POLAROID_STACK,
                CollageLayoutMode.FILM_STRIP,
                CollageLayoutMode.POSTCARD_HERO,
                CollageLayoutMode.SPOTLIGHT_SPLIT,
                CollageLayoutMode.HERO_TOP
            )
            val backdrops = CollageBackdropPreset.entries
            val looks = listOf(StoryLook.NATURAL, StoryLook.GOLDEN, StoryLook.FILM_35MM, StoryLook.VIVID, StoryLook.CINEMA, StoryLook.DREAMY)
            feed.premadeCollages.shuffled().mapIndexed { idx, c ->
                c.copy(
                    items = c.items.shuffled(),
                    layoutName = layouts[(idx + collageShuffleSeed) % layouts.size].name,
                    backdrop = backdrops[(idx + collageShuffleSeed * 2) % backdrops.size],
                    look = looks[(idx + collageShuffleSeed) % looks.size]
                )
            }
        }
    }

    fun launchStory(story: GalleryStory) {
        activeStoryOrigin = cardOrigins[story.id]
        activeStory = story
    }

    fun launchCollageFromStory(story: GalleryStory) {
        val photos = story.items.filterNot { it.isVideo }
        if (photos.size < 2) {
            onShowMessage("Need at least 2 photos in this story to create a collage")
            return
        }
        val picked = StoryCurator.selectDiversePhotos(photos, minOf(6, photos.size))
        collageStudioRequest = CollageStudioRequest(
            initialItems = picked,
            initialLayout = if (story.category == StoryCategory.TRIP) CollageLayoutMode.POSTCARD_HERO else CollageLayoutMode.BENTO_EDITORIAL,
            initialAspect = CollageAspectRatio.PORTRAIT_4_5,
            initialBackdrop = if (story.category == StoryCategory.TRIP) CollageBackdropPreset.WARM_PAPER else CollageBackdropPreset.OBSIDIAN,
            initialLook = story.defaultLook,
            initialCaptionTitle = story.title,
            initialCaptionSubtitle = story.dateRangeLabel,
            initialShowCaption = true,
            initialFont = CollageCaptionFont.EDITORIAL_SERIF
        )
    }

    fun launchInstantDayRemix() {
        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
        val bucket = feed.dayBuckets.randomOrNull()
        val sourcePhotos = bucket?.items?.filterNot { it.isVideo }
            ?: allPhotos.filterNot { it.isVideo }.take(24)
        if (sourcePhotos.size < 2) {
            collageStudioRequest = CollageStudioRequest(initialItems = emptyList(), openPickerImmediately = true)
            return
        }
        val picked = StoryCurator.selectDiversePhotos(sourcePhotos, minOf(5, sourcePhotos.size)).shuffled()
        val layouts = listOf(
            CollageLayoutMode.BENTO_EDITORIAL,
            CollageLayoutMode.POLAROID_STACK,
            CollageLayoutMode.FILM_STRIP,
            CollageLayoutMode.POSTCARD_HERO,
            CollageLayoutMode.SPOTLIGHT_SPLIT
        )
        val backdrops = listOf(
            CollageBackdropPreset.OBSIDIAN,
            CollageBackdropPreset.WARM_PAPER,
            CollageBackdropPreset.AURORA,
            CollageBackdropPreset.SUNSET,
            CollageBackdropPreset.OCEAN,
            CollageBackdropPreset.BLUSH
        )
        val looks = listOf(StoryLook.GOLDEN, StoryLook.FILM_35MM, StoryLook.VIVID, StoryLook.CINEMA, StoryLook.DREAMY)
        collageStudioRequest = CollageStudioRequest(
            initialItems = picked,
            initialLayout = layouts.random(),
            initialAspect = listOf(CollageAspectRatio.PORTRAIT_4_5, CollageAspectRatio.SQUARE, CollageAspectRatio.CLASSIC_3_4).random(),
            initialBackdrop = backdrops.random(),
            initialLook = looks.random(),
            initialCaptionTitle = bucket?.title ?: "Day Remix",
            initialCaptionSubtitle = "${picked.size} MOMENTS",
            initialShowCaption = true,
            initialFont = CollageCaptionFont.entries.random()
        )
    }

    // Loading Shimmer while initial curation warms up (zero empty-state flicker!)
    if (!isStoriesLoaded && stories.isEmpty() && feed.premadeCollages.isEmpty()) {
        Column(
            modifier = modifier
                .fillMaxSize()
                .padding(horizontal = 20.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(20.dp)
        ) {
            ShimmerBox(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(0.88f)
                    .clip(RoundedCornerShape(28.dp))
            )
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                repeat(3) {
                    ShimmerBox(
                        modifier = Modifier
                            .weight(1f)
                            .height(58.dp)
                            .clip(RoundedCornerShape(18.dp))
                    )
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                repeat(2) {
                    ShimmerBox(
                        modifier = Modifier
                            .weight(1f)
                            .height(210.dp)
                            .clip(RoundedCornerShape(22.dp))
                    )
                }
            }
        }
    } else if (stories.isEmpty() && feed.premadeCollages.isEmpty() && feed.magicEdits.isEmpty()) {
        Box(
            modifier = modifier.fillMaxSize(),
            contentAlignment = Alignment.Center
        ) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(14.dp),
                modifier = Modifier.padding(32.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(82.dp)
                        .clip(CircleShape)
                        .background(
                            Brush.radialGradient(
                                colors = listOf(
                                    MaterialTheme.colorScheme.primary.copy(alpha = 0.24f),
                                    MaterialTheme.colorScheme.primary.copy(alpha = 0.04f)
                                )
                            )
                        )
                        .border(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.35f), CircleShape),
                    contentAlignment = Alignment.Center
                ) {
                    AnimatedStoriesNavIcon(
                        selected = true,
                        tint = MaterialTheme.colorScheme.primary,
                        size = 38.dp,
                        contentDescription = null
                    )
                }
                Text(
                    text = "Your Story Studio awaits",
                    style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.SemiBold),
                    textAlign = TextAlign.Center
                )
                Text(
                    text = "Memories, ready-made day collages, trip postcards, and stylized photo edits appear here automatically as your library grows.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
                if (allPhotos.count { !it.isVideo } >= 2) {
                    Spacer(Modifier.height(4.dp))
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.oneUiClickable {
                            collageStudioRequest = CollageStudioRequest(
                                initialItems = emptyList(),
                                openPickerImmediately = true
                            )
                        }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 20.dp, vertical = 11.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Icon(
                                Icons.Rounded.AutoAwesomeMosaic,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onPrimary,
                                modifier = Modifier.size(18.dp)
                            )
                            Text(
                                text = "Open Collage Maker",
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.onPrimary
                            )
                        }
                    }
                }
            }
        }
    } else {
        // Compute available chapter filter tabs
        val availableChapterFilters = remember(stories) {
            buildList {
                add(ChapterFilter.ALL)
                if (otherStories.any { it.kind == StoryKind.MONTHLY_CHAPTER }) add(ChapterFilter.MONTHS)
                if (otherStories.any { it.kind == StoryKind.SEASON_CHAPTER }) add(ChapterFilter.SEASONS)
                if (otherStories.any { it.kind == StoryKind.VIDEO_REEL }) add(ChapterFilter.VIDEOS)
                if (stories.any { it.isFavorited }) add(ChapterFilter.FAVORITES)
                if (otherStories.any { it.kind == StoryKind.CAMERA_CRAFT }) add(ChapterFilter.RAW)
            }
        }
        val effectiveFilter = if (chapterFilter in availableChapterFilters) chapterFilter else ChapterFilter.ALL
        val filteredChapters = remember(stories, otherStories, effectiveFilter) {
            when (effectiveFilter) {
                ChapterFilter.ALL -> otherStories
                ChapterFilter.MONTHS -> otherStories.filter { it.kind == StoryKind.MONTHLY_CHAPTER }
                ChapterFilter.SEASONS -> otherStories.filter { it.kind == StoryKind.SEASON_CHAPTER }
                ChapterFilter.VIDEOS -> otherStories.filter { it.kind == StoryKind.VIDEO_REEL }
                ChapterFilter.FAVORITES -> stories.filter { it.isFavorited }
                ChapterFilter.RAW -> otherStories.filter { it.kind == StoryKind.CAMERA_CRAFT }
            }
        }
        val chapterRows = remember(filteredChapters) { filteredChapters.chunked(2) }

        LazyColumn(
            modifier = modifier.fillMaxSize(),
            contentPadding = PaddingValues(top = 4.dp, bottom = 104.dp),
            verticalArrangement = Arrangement.spacedBy(26.dp)
        ) {
            // 1. LIVING EDITORIAL HERO CAROUSEL
            if (featured.isNotEmpty()) {
                item(key = "hero_editorial_pager") {
                    val pagerState = rememberPagerState(pageCount = { featured.size })
                    val focusedStory = featured.getOrNull(pagerState.currentPage)
                    LaunchedEffect(focusedStory?.accentColorArgb) {
                        focusedStory?.let { onActiveHeroAccentChanged?.invoke(Color(it.accentColorArgb)) }
                    }

                    Column(
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        HorizontalPager(
                            state = pagerState,
                            contentPadding = PaddingValues(horizontal = 20.dp),
                            pageSpacing = 12.dp,
                            beyondViewportPageCount = 1,
                            modifier = Modifier.fillMaxWidth()
                        ) { page ->
                            val story = featured[page]
                            val pageOffset = ((pagerState.currentPage - page) + pagerState.currentPageOffsetFraction)
                                .coerceIn(-1f, 1f)
                            val absOffset = abs(pageOffset)
                            val isFocused = pagerState.currentPage == page
                            val isMorphSourceHidden = activeStory?.id == story.id

                            EditorialHeroStoryCard(
                                story = story,
                                isFocused = isFocused,
                                pageOffset = pageOffset,
                                absOffset = absOffset,
                                isUnmeteredWifi = isUnmeteredWifi,
                                isSourceHidden = isMorphSourceHidden,
                                onBoundsChanged = { rect ->
                                    cardOrigins[story.id] = StoryCardOrigin(rect, 28.dp)
                                },
                                hostView = hostView,
                                locBuf = locBuf,
                                onPlayClick = { launchStory(story) },
                                onCollageClick = { launchCollageFromStory(story) },
                                onToggleFavorite = { onToggleFavoriteStory(story) }
                            )
                        }

                        // Morphing Pill Page Indicator
                        if (featured.size > 1) {
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                featured.indices.forEach { idx ->
                                    val selected = idx == pagerState.currentPage
                                    val dotWidth by animateDpAsState(
                                        targetValue = if (selected) 22.dp else 6.dp,
                                        animationSpec = spring(dampingRatio = 0.72f, stiffness = 460f),
                                        label = "heroDotW"
                                    )
                                    val dotColor by animateColorAsState(
                                        targetValue = if (selected) {
                                            Color(featured[idx].accentColorArgb)
                                        } else {
                                            MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.34f)
                                        },
                                        animationSpec = tween(220),
                                        label = "heroDotC"
                                    )
                                    Box(
                                        modifier = Modifier
                                            .height(6.dp)
                                            .width(dotWidth)
                                            .clip(CircleShape)
                                            .background(dotColor)
                                    )
                                }
                            }
                        }
                    }
                }
            }

            // 2. CREATIVE STUDIO LAUNCHER STRIP
            item(key = "creative_studio_strip") {
                CreativeStudioActionStrip(
                    onOpenCollageMaker = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        collageStudioRequest = CollageStudioRequest(
                            initialItems = emptyList(),
                            openPickerImmediately = true
                        )
                    },
                    onInstantDayRemix = ::launchInstantDayRemix,
                    onCreateCustomStory = {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        showCustomStoryPicker = true
                    },
                    onOpenPlacesMap = onOpenLocations
                )
            }

            // 3. READY-MADE COLLAGES OF YOUR DAYS & TRIPS (LIVE RENDERED!)
            if (displayedCollages.isNotEmpty()) {
                item(key = "premade_collages_section") {
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        StoriesSectionHeader(
                            title = "Ready-made collages",
                            subtitle = "Crafted from your best days & trips",
                            count = displayedCollages.size,
                            actionLabel = "Shuffle",
                            actionIcon = Icons.Rounded.Shuffle,
                            onActionClick = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                collageShuffleSeed++
                            }
                        )

                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 20.dp),
                            horizontalArrangement = Arrangement.spacedBy(14.dp)
                        ) {
                            items(
                                items = displayedCollages,
                                key = { "${it.id}_$collageShuffleSeed" }
                            ) { collage ->
                                PremadeCollageCard(
                                    collage = collage,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    onClick = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        collageStudioRequest = CollageStudioRequest.fromPremade(collage)
                                    }
                                )
                            }
                        }
                    }
                }
            }

            // 4. AUTO-STYLED MAGIC EDITS (DAYS & TRIPS)
            if (feed.magicEdits.isNotEmpty()) {
                item(key = "magic_edits_section") {
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        StoriesSectionHeader(
                            title = "Edits for you",
                            subtitle = "Tap any shot to compare Before / After & save",
                            count = feed.magicEdits.size
                        )

                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 20.dp),
                            horizontalArrangement = Arrangement.spacedBy(14.dp)
                        ) {
                            items(
                                items = feed.magicEdits,
                                key = { it.id }
                            ) { edit ->
                                MagicEditShowcaseCard(
                                    edit = edit,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    onClick = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        activeMagicEdit = edit
                                    }
                                )
                            }
                        }
                    }
                }
            }

            // 5. TRIPS & ADVENTURES (PASSPORT-STYLE CARDS)
            if (trips.isNotEmpty()) {
                item(key = "trips_passport_section") {
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        StoriesSectionHeader(
                            title = "Trips & places",
                            subtitle = "Explore your adventures by city",
                            count = trips.size,
                            actionLabel = "Map",
                            actionIcon = Icons.Rounded.ChevronRight,
                            onActionClick = onOpenLocations
                        )

                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 20.dp),
                            horizontalArrangement = Arrangement.spacedBy(14.dp)
                        ) {
                            items(
                                items = trips,
                                key = { it.id }
                            ) { trip ->
                                val isMorphSourceHidden = activeStory?.id == trip.id
                                TripPassportCard(
                                    story = trip,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    isSourceHidden = isMorphSourceHidden,
                                    onBoundsChanged = { rect ->
                                        cardOrigins[trip.id] = StoryCardOrigin(rect, 24.dp)
                                    },
                                    hostView = hostView,
                                    locBuf = locBuf,
                                    onClick = { launchStory(trip) },
                                    onCollageClick = { launchCollageFromStory(trip) },
                                    onToggleFavorite = { onToggleFavoriteStory(trip) }
                                )
                            }
                        }
                    }
                }
            }

            // 6. FILTERABLE CHAPTERS & REELS (2-COLUMN MULTI-PHOTO MOSAIC GRID)
            if (otherStories.isNotEmpty() || stories.any { it.isFavorited }) {
                item(key = "chapters_header") {
                    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        StoriesSectionHeader(
                            title = "Chapters & reels",
                            subtitle = "Months, seasons, videos & highlights",
                            count = filteredChapters.size
                        )

                        if (availableChapterFilters.size > 1) {
                            LazyRow(
                                contentPadding = PaddingValues(horizontal = 20.dp),
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                items(availableChapterFilters, key = { it.name }) { filter ->
                                    val active = effectiveFilter == filter
                                    Surface(
                                        shape = RoundedCornerShape(50),
                                        color = if (active) {
                                            MaterialTheme.colorScheme.primary
                                        } else {
                                            MaterialTheme.colorScheme.surfaceContainerHigh
                                        },
                                        modifier = Modifier.oneUiClickable {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            chapterFilter = filter
                                        }
                                    ) {
                                        Text(
                                            text = filter.label,
                                            style = MaterialTheme.typography.labelMedium.copy(
                                                fontWeight = if (active) FontWeight.SemiBold else FontWeight.Medium
                                            ),
                                            color = if (active) {
                                                MaterialTheme.colorScheme.onPrimary
                                            } else {
                                                MaterialTheme.colorScheme.onSurfaceVariant
                                            },
                                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                items(
                    items = chapterRows,
                    key = { row -> row.joinToString("_") { it.id } }
                ) { rowItems ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 20.dp),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        rowItems.forEach { story ->
                            val isMorphSourceHidden = activeStory?.id == story.id
                            ChapterMosaicCard(
                                story = story,
                                isUnmeteredWifi = isUnmeteredWifi,
                                isSourceHidden = isMorphSourceHidden,
                                onBoundsChanged = { rect ->
                                    cardOrigins[story.id] = StoryCardOrigin(rect, 22.dp)
                                },
                                hostView = hostView,
                                locBuf = locBuf,
                                onClick = { launchStory(story) },
                                onToggleFavorite = { onToggleFavoriteStory(story) },
                                modifier = Modifier.weight(1f)
                            )
                        }
                        if (rowItems.size == 1) {
                            Spacer(Modifier.weight(1f))
                        }
                    }
                }
            }
        }
    }

    // Full-screen Cinematic Story Player with HyperOS Rect-to-Rect card morph
    activeStory?.let { playingStory ->
        val latestOrigin = cardOrigins[playingStory.id] ?: activeStoryOrigin
        StorySlideshowDialog(
            story = playingStory,
            isUnmeteredWifi = isUnmeteredWifi,
            originBoundsInScreen = latestOrigin?.rectInScreen,
            originCornerRadius = latestOrigin?.cornerRadius ?: 24.dp,
            onToggleFavorite = {
                onToggleFavoriteStory(playingStory)
                activeStory = playingStory.copy(isFavorited = !playingStory.isFavorited)
            },
            onOpenItem = onOpenPhotoViewer,
            onMakeCollage = { storyToCollage -> launchCollageFromStory(storyToCollage) },
            onStyleItem = { mediaItem, look ->
                activeMagicEdit = StoryMagicEdit(
                    id = "custom_edit_${mediaItem.id}_${look.name}",
                    title = playingStory.title,
                    subtitle = mediaItem.fullDateLabel,
                    badge = look.label.uppercase(),
                    item = mediaItem,
                    look = if (look == StoryLook.NATURAL) StoryLook.GOLDEN else look,
                    frame = MagicEditFrame.POLAROID,
                    stampText = mediaItem.fullDateLabel.uppercase(),
                    accentColorArgb = look.accentArgb
                )
            },
            onDismiss = {
                activeStory = null
                activeStoryOrigin = null
            }
        )
    }

    // Full-screen Interactive Collage Studio
    collageStudioRequest?.let { req ->
        CollageStudioDialog(
            request = req,
            allPhotos = allPhotos,
            dayBuckets = feed.dayBuckets,
            trips = trips,
            isUnmeteredWifi = isUnmeteredWifi,
            onCompletedMessage = onShowMessage,
            onDismiss = { collageStudioRequest = null }
        )
    }

    // Full-screen Interactive Magic Edit Studio
    activeMagicEdit?.let { edit ->
        MagicEditStudioDialog(
            edit = edit,
            isUnmeteredWifi = isUnmeteredWifi,
            onOpenInFullEditor = onOpenPhotoEditor,
            onCompletedMessage = onShowMessage,
            onDismiss = { activeMagicEdit = null }
        )
    }

    // Custom Story Builder Photo Picker
    if (showCustomStoryPicker) {
        StoryPhotoPickerDialog(
            title = "Pick moments for your Story",
            allPhotos = allPhotos,
            dayBuckets = feed.dayBuckets,
            trips = trips,
            initialSelected = emptyList(),
            minSelection = 2,
            maxSelection = 20,
            isUnmeteredWifi = isUnmeteredWifi,
            onConfirm = { picked, suggestedTitle ->
                showCustomStoryPicker = false
                if (picked.isNotEmpty()) {
                    val customStory = GalleryStory(
                        id = "custom_story_${System.currentTimeMillis()}",
                        title = suggestedTitle ?: "My Custom Reel",
                        subtitle = "${picked.size} chosen moments",
                        dateRangeLabel = picked.first().fullDateLabel,
                        daySpanLabel = "${picked.size} moments",
                        category = StoryCategory.FEATURED,
                        coverItem = picked.first(),
                        items = picked,
                        kind = StoryKind.CUSTOM,
                        defaultLook = StoryLook.GOLDEN,
                        badgeLabel = "CUSTOM REEL",
                        accentColorArgb = 0xFFC084FCL,
                        previewItems = picked.take(4)
                    )
                    activeStoryOrigin = null
                    activeStory = customStory
                }
            },
            onDismiss = { showCustomStoryPicker = false }
        )
    }
}

@Composable
private fun EditorialHeroStoryCard(
    story: GalleryStory,
    isFocused: Boolean,
    pageOffset: Float,
    absOffset: Float,
    isUnmeteredWifi: Boolean,
    isSourceHidden: Boolean,
    onBoundsChanged: (Rect) -> Unit,
    hostView: android.view.View,
    locBuf: IntArray,
    onPlayClick: () -> Unit,
    onCollageClick: () -> Unit,
    onToggleFavorite: () -> Unit
) {
    val accent = Color(story.accentColorArgb)

    // Gentle living Ken Burns breath on the focused hero cover so the tab feels alive
    val infiniteTransition = rememberInfiniteTransition(label = "heroKenBurns")
    val liveScale by infiniteTransition.animateFloat(
        initialValue = 1.02f,
        targetValue = 1.095f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 7800, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse
        ),
        label = "heroScale"
    )
    val coverScale = if (isFocused) liveScale else 1.02f
    val cardScale = 1f - 0.06f * absOffset
    val cardAlpha = (1f - 0.25f * absOffset).coerceIn(0.65f, 1f)
    val previewStack = remember(story.previewItems, story.items) {
        (story.previewItems.ifEmpty { story.items }).take(3)
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(0.86f)
            .onGloballyPositioned { coords ->
                measureRectInScreen(coords, hostView, locBuf)?.let(onBoundsChanged)
            }
            .graphicsLayer {
                scaleX = cardScale
                scaleY = cardScale
                rotationZ = -1.2f * pageOffset
                alpha = if (isSourceHidden) 0f else cardAlpha
            }
            .oneUiClickable(pressedScale = 0.965f, hoveredScale = 1.01f, onClick = onPlayClick)
            .shadow(16.dp, RoundedCornerShape(28.dp), ambientColor = accent.copy(alpha = 0.35f))
            .clip(RoundedCornerShape(28.dp))
            .background(MaterialTheme.colorScheme.surfaceContainer)
            .border(0.9.dp, Color.White.copy(alpha = 0.14f), RoundedCornerShape(28.dp))
    ) {
        // Parallax + Living Ken Burns Cover Photo
        StoryPhotoImage(
            item = story.coverItem,
            isUnmeteredWifi = isUnmeteredWifi,
            colorFilter = rememberStoryColorFilter(story.defaultLook, 0.45f),
            requestedMaxPx = 920,
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer {
                    scaleX = coverScale
                    scaleY = coverScale
                    translationX = pageOffset * 42f
                }
        )

        // Rich Editorial Vignette Scrim
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    Brush.verticalGradient(
                        colorStops = arrayOf(
                            0.0f to Color.Black.copy(alpha = 0.32f),
                            0.36f to Color.Transparent,
                            0.64f to Color.Black.copy(alpha = 0.45f),
                            1.0f to Color.Black.copy(alpha = 0.90f)
                        )
                    )
                )
        )

        // Subtle accent light rim at top edge
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(90.dp)
                .background(
                    Brush.verticalGradient(
                        colors = listOf(accent.copy(alpha = 0.22f), Color.Transparent)
                    )
                )
        )

        // Top Row: Category Glass Pill + Multi-Photo Mini Stack / NEW badge
        Row(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Surface(
                shape = RoundedCornerShape(50),
                color = Color.Black.copy(alpha = 0.48f),
                border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.22f))
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 5.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(7.dp)
                            .clip(CircleShape)
                            .background(accent)
                    )
                    Text(
                        text = story.badgeLabel ?: story.kind.chipLabel.uppercase(),
                        fontSize = 10.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 1.1.sp,
                        color = Color.White
                    )
                }
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                if (previewStack.size >= 2) {
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color.Black.copy(alpha = 0.48f),
                        border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.20f))
                    ) {
                        Row(
                            modifier = Modifier.padding(start = 5.dp, end = 9.dp, top = 4.dp, bottom = 4.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Box(modifier = Modifier.width((20 + (previewStack.size - 1) * 11).dp).height(20.dp)) {
                                previewStack.forEachIndexed { idx, mini ->
                                    StoryPhotoImage(
                                        item = mini,
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        requestedMaxPx = 100,
                                        modifier = Modifier
                                            .offset(x = (idx * 11).dp)
                                            .size(20.dp)
                                            .clip(CircleShape)
                                            .border(1.2.dp, Color.Black.copy(alpha = 0.7f), CircleShape)
                                    )
                                }
                            }
                            Spacer(Modifier.width(5.dp))
                            Text(
                                text = "${story.items.size}",
                                fontSize = 11.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = Color.White
                            )
                        }
                    }
                }
                if (story.isNew) {
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color(0xFFFF5C35)
                    ) {
                        Text(
                            text = "NEW",
                            fontSize = 9.5.sp,
                            fontWeight = FontWeight.Bold,
                            letterSpacing = 0.8.sp,
                            color = Color.White,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                        )
                    }
                }
            }
        }

        // Bottom Editorial Content & Tactile Controls
        Column(
            modifier = Modifier
                .align(Alignment.BottomStart)
                .fillMaxWidth()
                .padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            story.locationLabel?.let { loc ->
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.LocationOn,
                        contentDescription = null,
                        tint = accent,
                        modifier = Modifier.size(14.dp)
                    )
                    Text(
                        text = loc,
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                        color = Color.White.copy(alpha = 0.92f)
                    )
                }
            }

            Text(
                text = story.title,
                fontFamily = FontFamily.Serif,
                fontSize = 27.sp,
                lineHeight = 32.sp,
                fontWeight = FontWeight.Medium,
                color = Color.White,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis
            )

            Text(
                text = story.subtitle,
                style = MaterialTheme.typography.bodyMedium,
                color = Color.White.copy(alpha = 0.80f),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )

            Spacer(Modifier.height(4.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    // Prominent Play Reel Pill
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color.White,
                        modifier = Modifier.oneUiClickable(onClick = onPlayClick)
                    ) {
                        Row(
                            modifier = Modifier.padding(start = 11.dp, end = 15.dp, top = 8.dp, bottom = 8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.PlayArrow,
                                contentDescription = "Play story",
                                tint = Color.Black,
                                modifier = Modifier.size(18.dp)
                            )
                            Text(
                                text = "Play reel",
                                color = Color.Black,
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold)
                            )
                        }
                    }

                    // 1-Tap Turn Story into Collage
                    if (story.items.count { !it.isVideo } >= 2) {
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color.White.copy(alpha = 0.16f),
                            border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.25f)),
                            modifier = Modifier.oneUiClickable(onClick = onCollageClick)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.AutoAwesomeMosaic,
                                    contentDescription = "Make collage",
                                    tint = Color.White,
                                    modifier = Modifier.size(16.dp)
                                )
                                Text(
                                    text = "Collage",
                                    color = Color.White,
                                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold)
                                )
                            }
                        }
                    }
                }

                // Animated Heart Burst Button
                Surface(
                    shape = CircleShape,
                    color = Color.Black.copy(alpha = 0.42f),
                    border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.22f)),
                    modifier = Modifier
                        .size(40.dp)
                        .oneUiClickable(onClick = onToggleFavorite)
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        AnimatedFavoriteIcon(
                            isFavorite = story.isFavorited,
                            size = 21.dp,
                            activeTint = Color(0xFFFF5C77),
                            animationKey = story.id
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun CreativeStudioActionStrip(
    onOpenCollageMaker: () -> Unit,
    onInstantDayRemix: () -> Unit,
    onCreateCustomStory: () -> Unit,
    onOpenPlacesMap: () -> Unit
) {
    val isDark = MaterialTheme.colorScheme.background.luminance() < 0.5f

    LazyRow(
        contentPadding = PaddingValues(horizontal = 20.dp),
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        item(key = "act_collage") {
            CreativeStudioActionCard(
                title = "Collage Maker",
                subtitle = "9 templates",
                icon = Icons.Rounded.AutoAwesomeMosaic,
                accent = Color(0xFF4E8BFF),
                isDark = isDark,
                onClick = onOpenCollageMaker
            )
        }
        item(key = "act_remix") {
            CreativeStudioActionCard(
                title = "Remix a Day",
                subtitle = "Instant mix",
                icon = Icons.Rounded.Casino,
                accent = Color(0xFFFF9F43),
                isDark = isDark,
                onClick = onInstantDayRemix
            )
        }
        item(key = "act_story") {
            CreativeStudioActionCard(
                title = "Custom Reel",
                subtitle = "Pick moments",
                icon = Icons.Rounded.PlayArrow,
                accent = Color(0xFFC084FC),
                isDark = isDark,
                onClick = onCreateCustomStory
            )
        }
        item(key = "act_map") {
            CreativeStudioActionCard(
                title = "Places Map",
                subtitle = "Trip pins",
                icon = Icons.Rounded.Explore,
                accent = Color(0xFF38BDF8),
                isDark = isDark,
                onClick = onOpenPlacesMap
            )
        }
    }
}

@Composable
private fun CreativeStudioActionCard(
    title: String,
    subtitle: String,
    icon: ImageVector,
    accent: Color,
    isDark: Boolean,
    onClick: () -> Unit
) {
    val bgBrush = if (isDark) {
        Brush.linearGradient(
            colors = listOf(
                accent.copy(alpha = 0.22f),
                MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.92f)
            )
        )
    } else {
        Brush.linearGradient(
            colors = listOf(
                accent.copy(alpha = 0.16f),
                MaterialTheme.colorScheme.surfaceContainer
            )
        )
    }

    Box(
        modifier = Modifier
            .width(136.dp)
            .oneUiClickable(pressedScale = 0.94f, onClick = onClick)
            .clip(RoundedCornerShape(20.dp))
            .background(bgBrush)
            .border(0.85.dp, accent.copy(alpha = if (isDark) 0.34f else 0.26f), RoundedCornerShape(20.dp))
            .padding(horizontal = 13.dp, vertical = 12.dp)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(34.dp)
                    .clip(RoundedCornerShape(11.dp))
                    .background(accent.copy(alpha = if (isDark) 0.28f else 0.22f)),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = if (isDark) accent else accent.copy(alpha = 0.92f),
                    modifier = Modifier.size(19.dp)
                )
            }
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSurface,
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
        }
    }
}

@Composable
private fun PremadeCollageCard(
    collage: PremadeCollage,
    isUnmeteredWifi: Boolean,
    onClick: () -> Unit
) {
    val layout = remember(collage.layoutName) { resolveCollageLayout(collage.layoutName) }
    val accent = Color(collage.accentColorArgb)

    Column(
        modifier = Modifier
            .width(184.dp)
            .oneUiClickable(pressedScale = 0.945f, onClick = onClick),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .shadow(10.dp, RoundedCornerShape(22.dp))
                .clip(RoundedCornerShape(22.dp))
                .border(0.85.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f), RoundedCornerShape(22.dp))
        ) {
            CollageLiveCanvas(
                items = collage.items,
                layout = layout,
                aspectRatio = CollageAspectRatio.PORTRAIT_4_5,
                backdrop = collage.backdrop,
                spacingRatio = 0.024f,
                cornerRadiusRatio = 0.036f,
                look = collage.look,
                lookIntensity = 0.85f,
                captionTitle = collage.title,
                captionSubtitle = collage.stampLabel,
                captionFont = collage.captionFont,
                isUnmeteredWifi = isUnmeteredWifi,
                animateLayout = false,
                requestedMaxPx = 320,
                modifier = Modifier.fillMaxWidth()
            )

            // Subtle floating "Remix" pill in top-right
            Surface(
                shape = RoundedCornerShape(50),
                color = Color.Black.copy(alpha = 0.58f),
                border = BorderStroke(0.65.dp, Color.White.copy(alpha = 0.24f)),
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(10.dp)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(3.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Tune,
                        contentDescription = null,
                        tint = accent,
                        modifier = Modifier.size(11.dp)
                    )
                    Text(
                        text = "Remix",
                        color = Color.White,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                }
            }
        }

        Column(
            modifier = Modifier.padding(horizontal = 4.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            Text(
                text = collage.title,
                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = "${collage.kind.label} · ${layout.label}",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun MagicEditShowcaseCard(
    edit: StoryMagicEdit,
    isUnmeteredWifi: Boolean,
    onClick: () -> Unit
) {
    val accent = Color(edit.accentColorArgb)

    Column(
        modifier = Modifier
            .width(164.dp)
            .oneUiClickable(pressedScale = 0.945f, onClick = onClick),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(210.dp)
                .shadow(10.dp, RoundedCornerShape(20.dp))
                .clip(RoundedCornerShape(20.dp))
                .background(MaterialTheme.colorScheme.surfaceContainer)
                .border(0.85.dp, accent.copy(alpha = 0.30f), RoundedCornerShape(20.dp))
        ) {
            MagicEditFramedPreview(
                item = edit.item,
                look = edit.look,
                intensity = edit.intensity,
                frame = edit.frame,
                showStamp = edit.showDateStamp,
                stampText = edit.stampText,
                isUnmeteredWifi = isUnmeteredWifi,
                requestedMaxPx = 420,
                compactCard = true,
                modifier = Modifier.fillMaxSize()
            )

            // Look Badge top-left
            Surface(
                shape = RoundedCornerShape(50),
                color = Color.Black.copy(alpha = 0.62f),
                border = BorderStroke(0.65.dp, accent.copy(alpha = 0.65f)),
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(9.dp)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.5.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.PhotoFilter,
                        contentDescription = null,
                        tint = accent,
                        modifier = Modifier.size(11.dp)
                    )
                    Text(
                        text = edit.badge,
                        color = Color.White,
                        fontSize = 9.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 0.7.sp
                    )
                }
            }
        }

        Column(
            modifier = Modifier.padding(horizontal = 4.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            Text(
                text = edit.title,
                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = edit.subtitle,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun TripPassportCard(
    story: GalleryStory,
    isUnmeteredWifi: Boolean,
    isSourceHidden: Boolean,
    onBoundsChanged: (Rect) -> Unit,
    hostView: android.view.View,
    locBuf: IntArray,
    onClick: () -> Unit,
    onCollageClick: () -> Unit,
    onToggleFavorite: () -> Unit
) {
    val accent = Color(story.accentColorArgb)
    val miniStrip = remember(story.previewItems, story.items) {
        (story.previewItems.ifEmpty { story.items }).drop(1).take(3)
    }

    Box(
        modifier = Modifier
            .width(214.dp)
            .height(238.dp)
            .onGloballyPositioned { coords ->
                measureRectInScreen(coords, hostView, locBuf)?.let(onBoundsChanged)
            }
            .graphicsLayer { alpha = if (isSourceHidden) 0f else 1f }
            .oneUiClickable(pressedScale = 0.945f, onClick = onClick)
            .shadow(10.dp, RoundedCornerShape(24.dp))
            .clip(RoundedCornerShape(24.dp))
            .background(MaterialTheme.colorScheme.surfaceContainer)
            .border(0.8.dp, Color.White.copy(alpha = 0.12f), RoundedCornerShape(24.dp))
    ) {
        StoryPhotoImage(
            item = story.coverItem,
            isUnmeteredWifi = isUnmeteredWifi,
            requestedMaxPx = 560,
            modifier = Modifier.fillMaxSize()
        )

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    Brush.verticalGradient(
                        colorStops = arrayOf(
                            0.0f to Color.Black.copy(alpha = 0.34f),
                            0.42f to Color.Transparent,
                            0.72f to Color.Black.copy(alpha = 0.56f),
                            1.0f to Color.Black.copy(alpha = 0.92f)
                        )
                    )
                )
        )

        // Top Row: Location Pin Pill + Actions
        Row(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .padding(12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Surface(
                shape = RoundedCornerShape(50),
                color = Color.Black.copy(alpha = 0.52f),
                border = BorderStroke(0.65.dp, Color.White.copy(alpha = 0.20f))
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.LocationOn,
                        contentDescription = null,
                        tint = accent,
                        modifier = Modifier.size(12.dp)
                    )
                    Text(
                        text = story.badgeLabel ?: "TRIP",
                        fontSize = 9.5.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 0.8.sp,
                        color = Color.White,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                if (story.items.count { !it.isVideo } >= 2) {
                    Surface(
                        shape = CircleShape,
                        color = Color.Black.copy(alpha = 0.48f),
                        modifier = Modifier
                            .size(30.dp)
                            .oneUiClickable(onClick = onCollageClick)
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = Icons.Rounded.AutoAwesomeMosaic,
                                contentDescription = "Trip postcard",
                                tint = Color.White,
                                modifier = Modifier.size(15.dp)
                            )
                        }
                    }
                }
                Surface(
                    shape = CircleShape,
                    color = Color.Black.copy(alpha = 0.48f),
                    modifier = Modifier
                        .size(30.dp)
                        .oneUiClickable(onClick = onToggleFavorite)
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        AnimatedFavoriteIcon(
                            isFavorite = story.isFavorited,
                            size = 16.dp,
                            activeTint = Color(0xFFFF5C77),
                            animationKey = story.id
                        )
                    }
                }
            }
        }

        // Bottom Passport Content + Mini 3-Photo Strip
        Column(
            modifier = Modifier
                .align(Alignment.BottomStart)
                .fillMaxWidth()
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(7.dp)
        ) {
            if (miniStrip.isNotEmpty()) {
                Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                    miniStrip.forEach { mini ->
                        StoryPhotoImage(
                            item = mini,
                            isUnmeteredWifi = isUnmeteredWifi,
                            requestedMaxPx = 150,
                            modifier = Modifier
                                .size(34.dp)
                                .clip(RoundedCornerShape(8.dp))
                                .border(1.dp, Color.White.copy(alpha = 0.5f), RoundedCornerShape(8.dp))
                        )
                    }
                }
            }

            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = story.title,
                    fontFamily = FontFamily.Serif,
                    fontSize = 20.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = Color.White,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = "${story.dateRangeLabel}${story.daySpanLabel?.let { " · $it" } ?: ""}",
                    style = MaterialTheme.typography.labelSmall,
                    color = Color.White.copy(alpha = 0.80f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

@Composable
private fun ChapterMosaicCard(
    story: GalleryStory,
    isUnmeteredWifi: Boolean,
    isSourceHidden: Boolean,
    onBoundsChanged: (Rect) -> Unit,
    hostView: android.view.View,
    locBuf: IntArray,
    onClick: () -> Unit,
    onToggleFavorite: () -> Unit,
    modifier: Modifier = Modifier
) {
    val sideThumbs = remember(story.previewItems, story.items) {
        (story.previewItems.ifEmpty { story.items }).filter { it.id != story.coverItem.id }.take(2)
    }
    val accent = Color(story.accentColorArgb)

    Box(
        modifier = modifier
            .height(176.dp)
            .onGloballyPositioned { coords ->
                measureRectInScreen(coords, hostView, locBuf)?.let(onBoundsChanged)
            }
            .graphicsLayer { alpha = if (isSourceHidden) 0f else 1f }
            .oneUiClickable(pressedScale = 0.945f, onClick = onClick)
            .clip(RoundedCornerShape(22.dp))
            .background(MaterialTheme.colorScheme.surfaceContainer)
            .border(0.75.dp, Color.White.copy(alpha = 0.10f), RoundedCornerShape(22.dp))
    ) {
        // Multi-photo split mosaic cover when 3+ photos exist
        if (sideThumbs.size == 2) {
            Row(
                modifier = Modifier.fillMaxSize(),
                horizontalArrangement = Arrangement.spacedBy(2.dp)
            ) {
                StoryPhotoImage(
                    item = story.coverItem,
                    isUnmeteredWifi = isUnmeteredWifi,
                    requestedMaxPx = 420,
                    modifier = Modifier
                        .weight(0.68f)
                        .fillMaxHeight()
                )
                Column(
                    modifier = Modifier
                        .weight(0.32f)
                        .fillMaxHeight(),
                    verticalArrangement = Arrangement.spacedBy(2.dp)
                ) {
                    StoryPhotoImage(
                        item = sideThumbs[0],
                        isUnmeteredWifi = isUnmeteredWifi,
                        requestedMaxPx = 220,
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                    )
                    StoryPhotoImage(
                        item = sideThumbs[1],
                        isUnmeteredWifi = isUnmeteredWifi,
                        requestedMaxPx = 220,
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth()
                    )
                }
            }
        } else {
            StoryPhotoImage(
                item = story.coverItem,
                isUnmeteredWifi = isUnmeteredWifi,
                requestedMaxPx = 440,
                modifier = Modifier.fillMaxSize()
            )
        }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    Brush.verticalGradient(
                        colorStops = arrayOf(
                            0.0f to Color.Black.copy(alpha = 0.25f),
                            0.45f to Color.Transparent,
                            1.0f to Color.Black.copy(alpha = 0.88f)
                        )
                    )
                )
        )

        // Top badge + Favorite
        Row(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .padding(10.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (story.kind == StoryKind.VIDEO_REEL) {
                Surface(
                    shape = RoundedCornerShape(50),
                    color = Color.Black.copy(alpha = 0.56f)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 7.dp, vertical = 3.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(3.dp)
                    ) {
                        Icon(
                            Icons.Rounded.Videocam,
                            contentDescription = null,
                            tint = accent,
                            modifier = Modifier.size(12.dp)
                        )
                        Text(
                            text = "REEL",
                            fontSize = 9.sp,
                            fontWeight = FontWeight.Bold,
                            color = Color.White
                        )
                    }
                }
            } else {
                story.badgeLabel?.let { b ->
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color.Black.copy(alpha = 0.48f)
                    ) {
                        Text(
                            text = b,
                            fontSize = 8.5.sp,
                            fontWeight = FontWeight.Bold,
                            letterSpacing = 0.8.sp,
                            color = accent,
                            modifier = Modifier.padding(horizontal = 7.dp, vertical = 3.dp)
                        )
                    }
                } ?: Spacer(Modifier.width(1.dp))
            }

            Box(
                modifier = Modifier
                    .size(26.dp)
                    .clip(CircleShape)
                    .background(Color.Black.copy(alpha = 0.42f))
                    .clickable(onClick = onToggleFavorite),
                contentAlignment = Alignment.Center
            ) {
                AnimatedFavoriteIcon(
                    isFavorite = story.isFavorited,
                    size = 15.dp,
                    activeTint = Color(0xFFFF5C77),
                    animationKey = story.id
                )
            }
        }

        Column(
            modifier = Modifier
                .align(Alignment.BottomStart)
                .fillMaxWidth()
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            Text(
                text = story.title,
                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                color = Color.White,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = story.daySpanLabel ?: story.subtitle,
                style = MaterialTheme.typography.labelSmall,
                color = Color.White.copy(alpha = 0.82f),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun StoriesSectionHeader(
    title: String,
    subtitle: String,
    count: Int,
    actionLabel: String? = null,
    actionIcon: ImageVector? = null,
    onActionClick: (() -> Unit)? = null
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleMedium.copy(
                        fontWeight = FontWeight.Bold,
                        fontSize = 18.sp
                    ),
                    color = MaterialTheme.colorScheme.onBackground
                )
                Surface(
                    shape = RoundedCornerShape(50),
                    color = MaterialTheme.colorScheme.surfaceContainerHigh
                ) {
                    Text(
                        text = count.toString(),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp)
                    )
                }
            }
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }

        if (actionLabel != null && onActionClick != null) {
            Surface(
                shape = RoundedCornerShape(50),
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                modifier = Modifier.oneUiClickable(onClick = onActionClick)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Text(
                        text = actionLabel,
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                        color = MaterialTheme.colorScheme.primary
                    )
                    if (actionIcon != null) {
                        Icon(
                            imageVector = actionIcon,
                            contentDescription = actionLabel,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(15.dp)
                        )
                    }
                }
            }
        }
    }
}
