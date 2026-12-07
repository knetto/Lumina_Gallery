package com.luminagallery.drive.ui.screens.stories

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateDpAsState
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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesomeMosaic
import androidx.compose.material.icons.rounded.PlayArrow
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
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil3.compose.AsyncImage
import coil3.request.ImageRequest
import coil3.request.crossfade
import com.luminagallery.drive.LocalGalleryImageLoader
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
import com.luminagallery.drive.domain.model.StoryLook
import com.luminagallery.drive.domain.model.StoryMagicEdit
import com.luminagallery.drive.ui.components.AnimatedFavoriteIcon
import com.luminagallery.drive.ui.components.blockSystemEdgeBackHorizontalScroll
import com.luminagallery.drive.ui.components.AnimatedStoriesNavIcon
import com.luminagallery.drive.ui.components.ShimmerBox
import com.luminagallery.drive.ui.components.luminaStaggeredReveal
import com.luminagallery.drive.ui.components.oneUiClickable
import com.luminagallery.drive.ui.components.rememberLuminaStaggerState
import java.io.File
import kotlin.math.abs

private data class StoryCardOrigin(
    val rectInScreen: Rect,
    val cornerRadius: Dp
)

private val HeroCardShape = RoundedCornerShape(22.dp)
private val MemoryCardShape = RoundedCornerShape(18.dp)

private val HeroBottomScrim = Brush.verticalGradient(
    colorStops = arrayOf(
        0.0f to Color.Transparent,
        0.48f to Color.Transparent,
        0.78f to Color.Black.copy(alpha = 0.44f),
        1.0f to Color.Black.copy(alpha = 0.80f)
    )
)

private val MemoryBottomScrim = Brush.verticalGradient(
    colorStops = arrayOf(
        0.0f to Color.Transparent,
        0.50f to Color.Transparent,
        0.80f to Color.Black.copy(alpha = 0.46f),
        1.0f to Color.Black.copy(alpha = 0.80f)
    )
)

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
 * Clean, minimal Stories tab inspired by Apple Photos, Google Photos, and Samsung One UI Gallery:
 *  1. Featured Memories pager with natural photography and subtle typography.
 *  2. Trips & Day Trips carousel.
 *  3. People & Pets spotlights.
 *  4. Clean edge-to-edge Collages built from trips, day trips, people, and pets.
 */
@Composable
fun StoriesTabContent(
    feed: StoriesFeedData,
    allPhotos: List<MediaItem>,
    isStoriesLoaded: Boolean = true,
    isUnmeteredWifi: Boolean,
    onToggleFavoriteStory: (GalleryStory) -> Unit,
    onOpenLocations: () -> Unit,
    onOpenPeople: () -> Unit = {},
    onOpenPhotoViewer: ((MediaItem) -> Unit)? = null,
    onOpenPhotoEditor: ((MediaItem) -> Unit)? = null,
    onShowMessage: (String) -> Unit = {},
    openCollageStudioSignal: Int = 0,
    modifier: Modifier = Modifier
) {
    val haptic = LocalHapticFeedback.current
    val hostView = LocalView.current
    val locBuf = remember { IntArray(2) }

    var activeStory by remember { mutableStateOf<GalleryStory?>(null) }
    var activeStoryOrigin by remember { mutableStateOf<StoryCardOrigin?>(null) }
    var collageStudioRequest by remember { mutableStateOf<CollageStudioRequest?>(null) }
    var activeCollageCardId by remember { mutableStateOf<String?>(null) }
    var activeCollageOrigin by remember { mutableStateOf<StoryCardOrigin?>(null) }
    var activeMagicEdit by remember { mutableStateOf<StoryMagicEdit?>(null) }

    val cardOrigins = remember { mutableStateMapOf<String, StoryCardOrigin>() }

    val stories = feed.stories
    val featured = remember(stories) {
        stories.filter { it.category == StoryCategory.FEATURED }.take(6)
    }
    val tripsOnly = remember(stories) {
        stories.filter { it.category == StoryCategory.TRIP }
    }
    val tripsAndDayTrips = remember(stories) {
        stories
            .filter { it.category == StoryCategory.TRIP || it.category == StoryCategory.DAY_TRIP }
            .sortedByDescending { it.items.firstOrNull()?.createdTimeEpochMs ?: 0L }
    }
    val peopleStories = remember(stories) {
        stories.filter { it.category == StoryCategory.PERSON }
    }
    val petStories = remember(stories) {
        stories.filter { it.category == StoryCategory.PET }
    }
    val aiHighlightStories = remember(stories) {
        stories.filter { it.category == StoryCategory.AI_HIGHLIGHT }
    }
    val hasAnyContent = featured.isNotEmpty() ||
        tripsAndDayTrips.isNotEmpty() ||
        peopleStories.isNotEmpty() ||
        petStories.isNotEmpty() ||
        aiHighlightStories.isNotEmpty() ||
        feed.premadeCollages.isNotEmpty()

    // Allow parent header button to open Collage Studio directly
    var handledCollageSignal by remember { mutableIntStateOf(openCollageStudioSignal) }
    LaunchedEffect(openCollageStudioSignal) {
        if (openCollageStudioSignal > handledCollageSignal) {
            handledCollageSignal = openCollageStudioSignal
            collageStudioRequest = CollageStudioRequest(
                initialItems = emptyList(),
                initialLayout = CollageLayoutMode.BENTO_EDITORIAL,
                initialBackdrop = CollageBackdropPreset.OBSIDIAN,
                initialLook = StoryLook.NATURAL,
                initialShowCaption = false,
                initialFont = CollageCaptionFont.MODERN_SANS,
                openPickerImmediately = true
            )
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
            initialLayout = CollageLayoutMode.BENTO_EDITORIAL,
            initialAspect = CollageAspectRatio.PORTRAIT_4_5,
            initialBackdrop = CollageBackdropPreset.OBSIDIAN,
            initialLook = StoryLook.NATURAL,
            initialCaptionTitle = story.title,
            initialCaptionSubtitle = story.dateRangeLabel,
            initialShowCaption = false,
            initialFont = CollageCaptionFont.MODERN_SANS
        )
    }

    if (!isStoriesLoaded && !hasAnyContent) {
        Column(
            modifier = modifier
                .fillMaxSize()
                .padding(horizontal = 20.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(24.dp)
        ) {
            ShimmerBox(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(1.04f)
                    .clip(HeroCardShape)
            )
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                repeat(2) {
                    ShimmerBox(
                        modifier = Modifier
                            .weight(1f)
                            .height(208.dp)
                            .clip(MemoryCardShape)
                    )
                }
            }
        }
    } else if (!hasAnyContent) {
        Box(
            modifier = modifier.fillMaxSize(),
            contentAlignment = Alignment.Center
        ) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp),
                modifier = Modifier.padding(32.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(72.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.surfaceContainerHigh),
                    contentAlignment = Alignment.Center
                ) {
                    AnimatedStoriesNavIcon(
                        selected = true,
                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        size = 32.dp,
                        contentDescription = null
                    )
                }
                Text(
                    text = "No stories yet",
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSurface,
                    textAlign = TextAlign.Center
                )
                Text(
                    text = "Trips, day trips, people, pets, and collages will appear here automatically.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
                if (allPhotos.count { !it.isVideo } >= 2) {
                    Spacer(Modifier.height(4.dp))
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = MaterialTheme.colorScheme.surfaceContainerHighest,
                        modifier = Modifier.oneUiClickable {
                            collageStudioRequest = CollageStudioRequest(
                                initialItems = emptyList(),
                                initialLayout = CollageLayoutMode.BENTO_EDITORIAL,
                                initialBackdrop = CollageBackdropPreset.OBSIDIAN,
                                initialLook = StoryLook.NATURAL,
                                initialShowCaption = false,
                                initialFont = CollageCaptionFont.MODERN_SANS,
                                openPickerImmediately = true
                            )
                        }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 18.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Icon(
                                Icons.Rounded.AutoAwesomeMosaic,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.size(17.dp)
                            )
                            Text(
                                text = "Create collage",
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Medium),
                                color = MaterialTheme.colorScheme.onSurface
                            )
                        }
                    }
                }
            }
        }
    } else {
        LazyColumn(
            modifier = modifier.fillMaxSize(),
            contentPadding = PaddingValues(top = 6.dp, bottom = 104.dp),
            verticalArrangement = Arrangement.spacedBy(28.dp)
        ) {
            // 1. FEATURED MEMORIES PAGER
            if (featured.isNotEmpty()) {
                item(key = "featured_memories_pager") {
                    val pagerState = rememberPagerState(pageCount = { featured.size })

                    Column(
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        HorizontalPager(
                            state = pagerState,
                            contentPadding = PaddingValues(horizontal = 20.dp),
                            pageSpacing = 12.dp,
                            beyondViewportPageCount = 1,
                            modifier = Modifier
                                .fillMaxWidth()
                                .blockSystemEdgeBackHorizontalScroll()
                        ) { page ->
                            val story = featured[page]
                            val pageOffset = ((pagerState.currentPage - page) + pagerState.currentPageOffsetFraction)
                                .coerceIn(-1f, 1f)
                            val absOffset = abs(pageOffset)
                            val isMorphSourceHidden = activeStory?.id == story.id

                            CleanFeaturedMemoryCard(
                                story = story,
                                absOffset = absOffset,
                                isUnmeteredWifi = isUnmeteredWifi,
                                isSourceHidden = isMorphSourceHidden,
                                onBoundsChanged = { rect ->
                                    cardOrigins[story.id] = StoryCardOrigin(rect, 22.dp)
                                },
                                hostView = hostView,
                                locBuf = locBuf,
                                onClick = { launchStory(story) },
                                onToggleFavorite = { onToggleFavoriteStory(story) }
                            )
                        }

                        if (featured.size > 1) {
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(5.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                featured.indices.forEach { idx ->
                                    val selected = idx == pagerState.currentPage
                                    val dotWidth by animateDpAsState(
                                        targetValue = if (selected) 18.dp else 5.dp,
                                        animationSpec = spring(dampingRatio = 0.8f, stiffness = 460f),
                                        label = "heroDotW"
                                    )
                                    val dotColor by animateColorAsState(
                                        targetValue = if (selected) {
                                            MaterialTheme.colorScheme.onSurface
                                        } else {
                                            MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.28f)
                                        },
                                        animationSpec = tween(200),
                                        label = "heroDotC"
                                    )
                                    Box(
                                        modifier = Modifier
                                            .height(5.dp)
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

            // 2. TRIPS & DAY TRIPS
            if (tripsAndDayTrips.isNotEmpty()) {
                item(key = "trips_and_day_trips_section") {
                    val rowStagger = rememberLuminaStaggerState("trips_row")
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        CleanSectionHeader(
                            title = "Trips & day trips",
                            actionLabel = if (tripsOnly.isNotEmpty()) "Map" else null,
                            onActionClick = if (tripsOnly.isNotEmpty()) onOpenLocations else null
                        )

                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 20.dp),
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            itemsIndexed(
                                items = tripsAndDayTrips,
                                key = { _, it -> it.id }
                            ) { idx, story ->
                                CleanMemoryPortraitCard(
                                    story = story,
                                    width = 164.dp,
                                    height = 208.dp,
                                    subtitle = story.daySpanLabel ?: story.dateRangeLabel,
                                    showAvatarBadge = false,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    isSourceHidden = activeStory?.id == story.id,
                                    onBoundsChanged = { rect ->
                                        cardOrigins[story.id] = StoryCardOrigin(rect, 18.dp)
                                    },
                                    hostView = hostView,
                                    locBuf = locBuf,
                                    onClick = { launchStory(story) },
                                    onToggleFavorite = { onToggleFavoriteStory(story) },
                                    modifier = Modifier.luminaStaggeredReveal(
                                        key = story.id,
                                        index = idx,
                                        state = rowStagger,
                                        stepMs = 26L,
                                        maxSteps = 4,
                                        maxAnimatedIndex = 5,
                                        slideY = 10.dp,
                                        slideX = 8.dp,
                                        startScale = 0.97f,
                                        durationMs = 260
                                    )
                                )
                            }
                        }
                    }
                }
            }

            // 3. PEOPLE
            if (peopleStories.isNotEmpty()) {
                item(key = "people_stories_section") {
                    val rowStagger = rememberLuminaStaggerState("people_row")
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        CleanSectionHeader(
                            title = "People",
                            actionLabel = "See all",
                            onActionClick = onOpenPeople
                        )

                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 20.dp),
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            itemsIndexed(
                                items = peopleStories,
                                key = { _, it -> it.id }
                            ) { idx, story ->
                                CleanMemoryPortraitCard(
                                    story = story,
                                    width = 152.dp,
                                    height = 194.dp,
                                    subtitle = story.daySpanLabel ?: story.subtitle,
                                    showAvatarBadge = true,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    isSourceHidden = activeStory?.id == story.id,
                                    onBoundsChanged = { rect ->
                                        cardOrigins[story.id] = StoryCardOrigin(rect, 18.dp)
                                    },
                                    hostView = hostView,
                                    locBuf = locBuf,
                                    onClick = { launchStory(story) },
                                    onToggleFavorite = { onToggleFavoriteStory(story) },
                                    modifier = Modifier.luminaStaggeredReveal(
                                        key = story.id,
                                        index = idx,
                                        state = rowStagger,
                                        stepMs = 26L,
                                        maxSteps = 4,
                                        maxAnimatedIndex = 5,
                                        slideY = 10.dp,
                                        slideX = 8.dp,
                                        startScale = 0.97f,
                                        durationMs = 260
                                    )
                                )
                            }
                        }
                    }
                }
            }

            // 4. PETS
            if (petStories.isNotEmpty()) {
                item(key = "pet_stories_section") {
                    val rowStagger = rememberLuminaStaggerState("pets_row")
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        CleanSectionHeader(
                            title = "Pets",
                            actionLabel = if (peopleStories.isEmpty()) "See all" else null,
                            onActionClick = if (peopleStories.isEmpty()) onOpenPeople else null
                        )

                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 20.dp),
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            itemsIndexed(
                                items = petStories,
                                key = { _, it -> it.id }
                            ) { idx, story ->
                                CleanMemoryPortraitCard(
                                    story = story,
                                    width = 152.dp,
                                    height = 194.dp,
                                    subtitle = story.subtitle,
                                    showAvatarBadge = true,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    isSourceHidden = activeStory?.id == story.id,
                                    onBoundsChanged = { rect ->
                                        cardOrigins[story.id] = StoryCardOrigin(rect, 18.dp)
                                    },
                                    hostView = hostView,
                                    locBuf = locBuf,
                                    onClick = { launchStory(story) },
                                    onToggleFavorite = { onToggleFavoriteStory(story) },
                                    modifier = Modifier.luminaStaggeredReveal(
                                        key = story.id,
                                        index = idx,
                                        state = rowStagger,
                                        stepMs = 26L,
                                        maxSteps = 4,
                                        maxAnimatedIndex = 5,
                                        slideY = 10.dp,
                                        slideX = 8.dp,
                                        startScale = 0.97f,
                                        durationMs = 260
                                    )
                                )
                            }
                        }
                    }
                }
            }

            // 5. SMART HIGHLIGHTS (on-device AI visual echoes & curated visual themes)
            if (aiHighlightStories.isNotEmpty()) {
                item(key = "ai_highlights_section") {
                    val rowStagger = rememberLuminaStaggerState("ai_row")
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        CleanSectionHeader(title = "Smart highlights")

                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 20.dp),
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            itemsIndexed(
                                items = aiHighlightStories,
                                key = { _, it -> it.id }
                            ) { idx, story ->
                                CleanMemoryPortraitCard(
                                    story = story,
                                    width = 160.dp,
                                    height = 204.dp,
                                    subtitle = story.daySpanLabel ?: story.dateRangeLabel,
                                    showAvatarBadge = false,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    isSourceHidden = activeStory?.id == story.id,
                                    onBoundsChanged = { rect ->
                                        cardOrigins[story.id] = StoryCardOrigin(rect, 18.dp)
                                    },
                                    hostView = hostView,
                                    locBuf = locBuf,
                                    onClick = { launchStory(story) },
                                    onToggleFavorite = { onToggleFavoriteStory(story) },
                                    modifier = Modifier.luminaStaggeredReveal(
                                        key = story.id,
                                        index = idx,
                                        state = rowStagger,
                                        stepMs = 26L,
                                        maxSteps = 4,
                                        maxAnimatedIndex = 5,
                                        slideY = 10.dp,
                                        slideX = 8.dp,
                                        startScale = 0.97f,
                                        durationMs = 260
                                    )
                                )
                            }
                        }
                    }
                }
            }

            // 6. COLLAGES (clean edge-to-edge photo grids from trips, AI visual match, people & pets)
            if (feed.premadeCollages.isNotEmpty()) {
                item(key = "collages_section") {
                    val rowStagger = rememberLuminaStaggerState("collages_row")
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        CleanSectionHeader(
                            title = "Collages",
                            actionLabel = "Create",
                            onActionClick = {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                collageStudioRequest = CollageStudioRequest(
                                    initialItems = emptyList(),
                                    initialLayout = CollageLayoutMode.BENTO_EDITORIAL,
                                    initialBackdrop = CollageBackdropPreset.OBSIDIAN,
                                    initialLook = StoryLook.NATURAL,
                                    initialShowCaption = false,
                                    initialFont = CollageCaptionFont.MODERN_SANS,
                                    openPickerImmediately = true
                                )
                            }
                        )

                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 20.dp),
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            itemsIndexed(
                                items = feed.premadeCollages,
                                key = { _, it -> it.id }
                            ) { idx, collage ->
                                val collageKey = "collage_${collage.id}"
                                CleanCollageCard(
                                    collage = collage,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    isSourceHidden = activeCollageCardId == collage.id,
                                    onBoundsChanged = { rect ->
                                        cardOrigins[collageKey] = StoryCardOrigin(rect, 20.dp)
                                    },
                                    hostView = hostView,
                                    locBuf = locBuf,
                                    onClick = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        activeCollageCardId = collage.id
                                        activeCollageOrigin = cardOrigins[collageKey]
                                        collageStudioRequest = CollageStudioRequest.fromPremade(collage)
                                    },
                                    modifier = Modifier.luminaStaggeredReveal(
                                        key = collageKey,
                                        index = idx,
                                        state = rowStagger,
                                        stepMs = 26L,
                                        maxSteps = 4,
                                        maxAnimatedIndex = 5,
                                        slideY = 10.dp,
                                        slideX = 8.dp,
                                        startScale = 0.97f,
                                        durationMs = 260
                                    )
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    // Full-screen Story Player with HyperOS Rect-to-Rect card morph
    activeStory?.let { playingStory ->
        val latestOrigin = cardOrigins[playingStory.id] ?: activeStoryOrigin
        StorySlideshowDialog(
            story = playingStory,
            isUnmeteredWifi = isUnmeteredWifi,
            originBoundsInScreen = latestOrigin?.rectInScreen,
            originCornerRadius = latestOrigin?.cornerRadius ?: 20.dp,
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
                    frame = MagicEditFrame.NONE,
                    stampText = mediaItem.fullDateLabel.uppercase(),
                    accentColorArgb = 0xFF4E8BFFL
                )
            },
            onDismiss = {
                activeStory = null
                activeStoryOrigin = null
            }
        )
    }

    // Full-screen Interactive Collage Studio (HyperOS rect-to-rect morph from tapped collage card!)
    collageStudioRequest?.let { req ->
        val latestCollageOrigin = activeCollageCardId?.let { cardOrigins["collage_$it"] } ?: activeCollageOrigin
        CollageStudioDialog(
            request = req,
            allPhotos = allPhotos,
            dayBuckets = feed.dayBuckets,
            trips = tripsOnly,
            isUnmeteredWifi = isUnmeteredWifi,
            originBoundsInScreen = latestCollageOrigin?.rectInScreen,
            originCornerRadius = latestCollageOrigin?.cornerRadius ?: 20.dp,
            onCompletedMessage = onShowMessage,
            onDismiss = {
                collageStudioRequest = null
                activeCollageCardId = null
                activeCollageOrigin = null
            }
        )
    }

    // Optional Magic Edit Studio (launched from Story Player "Style" action)
    activeMagicEdit?.let { edit ->
        MagicEditStudioDialog(
            edit = edit,
            isUnmeteredWifi = isUnmeteredWifi,
            onOpenInFullEditor = onOpenPhotoEditor,
            onCompletedMessage = onShowMessage,
            onDismiss = { activeMagicEdit = null }
        )
    }
}

@Composable
private fun CleanFeaturedMemoryCard(
    story: GalleryStory,
    absOffset: Float,
    isUnmeteredWifi: Boolean,
    isSourceHidden: Boolean,
    onBoundsChanged: (Rect) -> Unit,
    hostView: android.view.View,
    locBuf: IntArray,
    onClick: () -> Unit,
    onToggleFavorite: () -> Unit
) {
    val cardScale = 1f - 0.03f * absOffset
    val cardAlpha = (1f - 0.16f * absOffset).coerceIn(0.76f, 1f)

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(1.04f)
            .onGloballyPositioned { coords ->
                measureRectInScreen(coords, hostView, locBuf)?.let(onBoundsChanged)
            }
            .graphicsLayer {
                scaleX = cardScale
                scaleY = cardScale
                alpha = if (isSourceHidden) 0f else cardAlpha
            }
            .oneUiClickable(pressedScale = 0.97f, hoveredScale = 1.01f, onClick = onClick)
            .clip(HeroCardShape)
            .background(MaterialTheme.colorScheme.surfaceContainer)
            .border(
                width = 0.5.dp,
                color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.35f),
                shape = HeroCardShape
            )
    ) {
        StoryPhotoImage(
            item = story.coverItem,
            isUnmeteredWifi = isUnmeteredWifi,
            requestedMaxPx = 920,
            fallbackItems = story.items,
            modifier = Modifier.fillMaxSize()
        )

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(HeroBottomScrim)
        )

        // Subtle favorite button top-right
        Box(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(14.dp)
                .size(36.dp)
                .clip(CircleShape)
                .background(Color.Black.copy(alpha = 0.34f))
                .oneUiClickable(pressedScale = 0.88f, onClick = onToggleFavorite),
            contentAlignment = Alignment.Center
        ) {
            AnimatedFavoriteIcon(
                isFavorite = story.isFavorited,
                size = 19.dp,
                activeTint = Color(0xFFFF5C77),
                animationKey = story.id
            )
        }

        // Bottom clean title, subtitle, and discreet play cue
        Row(
            modifier = Modifier
                .align(Alignment.BottomStart)
                .fillMaxWidth()
                .padding(horizontal = 18.dp, vertical = 18.dp),
            verticalAlignment = Alignment.Bottom,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(3.dp)
            ) {
                Text(
                    text = story.title,
                    style = MaterialTheme.typography.headlineSmall.copy(
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 22.sp,
                        lineHeight = 27.sp
                    ),
                    color = Color.White,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = story.subtitle,
                    style = MaterialTheme.typography.bodySmall.copy(fontSize = 13.sp),
                    color = Color.White.copy(alpha = 0.82f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            Surface(
                shape = CircleShape,
                color = Color.White.copy(alpha = 0.22f),
                border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.32f)),
                modifier = Modifier.size(38.dp)
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(
                        imageVector = Icons.Rounded.PlayArrow,
                        contentDescription = "Play story",
                        tint = Color.White,
                        modifier = Modifier.size(20.dp)
                    )
                }
            }
        }
    }
}

@Composable
private fun CleanMemoryPortraitCard(
    story: GalleryStory,
    width: Dp,
    height: Dp,
    subtitle: String,
    showAvatarBadge: Boolean,
    isUnmeteredWifi: Boolean,
    isSourceHidden: Boolean,
    onBoundsChanged: (Rect) -> Unit,
    hostView: android.view.View,
    locBuf: IntArray,
    onClick: () -> Unit,
    onToggleFavorite: () -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val imageLoader = LocalGalleryImageLoader.current
    val avatarFile = remember(story.avatarCropPath) {
        story.avatarCropPath?.takeIf { it.isNotBlank() }?.let { File(it) }?.takeIf { it.exists() }
    }

    Box(
        modifier = modifier
            .width(width)
            .height(height)
            .onGloballyPositioned { coords ->
                measureRectInScreen(coords, hostView, locBuf)?.let(onBoundsChanged)
            }
            .graphicsLayer { alpha = if (isSourceHidden) 0f else 1f }
            .oneUiClickable(pressedScale = 0.95f, onClick = onClick)
            .clip(MemoryCardShape)
            .background(MaterialTheme.colorScheme.surfaceContainer)
            .border(
                width = 0.5.dp,
                color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.35f),
                shape = MemoryCardShape
            )
    ) {
        StoryPhotoImage(
            item = story.coverItem,
            isUnmeteredWifi = isUnmeteredWifi,
            requestedMaxPx = 480,
            fallbackItems = story.items,
            modifier = Modifier.fillMaxSize()
        )

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(MemoryBottomScrim)
        )

        // Subtle person/pet avatar indicator top-left when available
        if (showAvatarBadge && avatarFile != null) {
            val stamp = remember(avatarFile) { avatarFile.lastModified() }
            val avatarRequest = remember(avatarFile, stamp) {
                ImageRequest.Builder(context)
                    .data(avatarFile)
                    .memoryCacheKey("person_avatar_${avatarFile.name}_$stamp")
                    .size(96)
                    .crossfade(false)
                    .build()
            }
            AsyncImage(
                model = avatarRequest,
                imageLoader = imageLoader,
                contentDescription = null,
                contentScale = ContentScale.Crop,
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(10.dp)
                    .size(30.dp)
                    .clip(CircleShape)
                    .border(1.25.dp, Color.White.copy(alpha = 0.88f), CircleShape)
            )
        }

        // Discreet favorite toggle top-right
        Box(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(10.dp)
                .size(30.dp)
                .clip(CircleShape)
                .background(Color.Black.copy(alpha = 0.32f))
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

        Column(
            modifier = Modifier
                .align(Alignment.BottomStart)
                .fillMaxWidth()
                .padding(horizontal = 13.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            Text(
                text = story.title,
                style = MaterialTheme.typography.titleSmall.copy(
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 15.sp,
                    lineHeight = 19.sp
                ),
                color = Color.White,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = subtitle,
                style = MaterialTheme.typography.labelSmall.copy(fontSize = 11.5.sp),
                color = Color.White.copy(alpha = 0.78f),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun CleanCollageCard(
    collage: PremadeCollage,
    isUnmeteredWifi: Boolean,
    isSourceHidden: Boolean,
    onBoundsChanged: (Rect) -> Unit,
    hostView: android.view.View,
    locBuf: IntArray,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val layout = remember(collage.layoutName) { resolveCollageLayout(collage.layoutName) }
    val photos = remember(collage.items) { collage.items.take(4) }
    val dividerColor = MaterialTheme.colorScheme.surfaceContainerLowest
    val gap = 2.dp

    Column(
        modifier = modifier
            .width(168.dp)
            .oneUiClickable(pressedScale = 0.95f, onClick = onClick),
        verticalArrangement = Arrangement.spacedBy(7.dp)
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(0.82f)
                .onGloballyPositioned { coords ->
                    measureRectInScreen(coords, hostView, locBuf)?.let(onBoundsChanged)
                }
                .graphicsLayer { alpha = if (isSourceHidden) 0f else 1f }
                .clip(MemoryCardShape)
                .background(dividerColor)
                .border(
                    width = 0.5.dp,
                    color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.40f),
                    shape = MemoryCardShape
                )
        ) {
            when (photos.size) {
                0 -> Unit
                1 -> {
                    StoryPhotoImage(
                        item = photos[0],
                        isUnmeteredWifi = isUnmeteredWifi,
                        requestedMaxPx = 360,
                        modifier = Modifier.fillMaxSize()
                    )
                }
                2 -> {
                    Row(
                        modifier = Modifier.fillMaxSize(),
                        horizontalArrangement = Arrangement.spacedBy(gap)
                    ) {
                        StoryPhotoImage(
                            item = photos[0],
                            isUnmeteredWifi = isUnmeteredWifi,
                            requestedMaxPx = 320,
                            modifier = Modifier
                                .weight(1f)
                                .fillMaxHeight()
                        )
                        StoryPhotoImage(
                            item = photos[1],
                            isUnmeteredWifi = isUnmeteredWifi,
                            requestedMaxPx = 320,
                            modifier = Modifier
                                .weight(1f)
                                .fillMaxHeight()
                        )
                    }
                }
                3 -> {
                    Column(
                        modifier = Modifier.fillMaxSize(),
                        verticalArrangement = Arrangement.spacedBy(gap)
                    ) {
                        StoryPhotoImage(
                            item = photos[0],
                            isUnmeteredWifi = isUnmeteredWifi,
                            requestedMaxPx = 360,
                            modifier = Modifier
                                .fillMaxWidth()
                                .weight(0.56f)
                        )
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .weight(0.44f),
                            horizontalArrangement = Arrangement.spacedBy(gap)
                        ) {
                            StoryPhotoImage(
                                item = photos[1],
                                isUnmeteredWifi = isUnmeteredWifi,
                                requestedMaxPx = 260,
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxHeight()
                            )
                            StoryPhotoImage(
                                item = photos[2],
                                isUnmeteredWifi = isUnmeteredWifi,
                                requestedMaxPx = 260,
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxHeight()
                            )
                        }
                    }
                }
                else -> {
                    when (layout) {
                        CollageLayoutMode.HERO_TOP -> {
                            Column(
                                modifier = Modifier.fillMaxSize(),
                                verticalArrangement = Arrangement.spacedBy(gap)
                            ) {
                                StoryPhotoImage(
                                    item = photos[0],
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    requestedMaxPx = 360,
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .weight(0.60f)
                                )
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .weight(0.40f),
                                    horizontalArrangement = Arrangement.spacedBy(gap)
                                ) {
                                    for (i in 1..3) {
                                        StoryPhotoImage(
                                            item = photos[i],
                                            isUnmeteredWifi = isUnmeteredWifi,
                                            requestedMaxPx = 220,
                                            modifier = Modifier
                                                .weight(1f)
                                                .fillMaxHeight()
                                        )
                                    }
                                }
                            }
                        }
                        CollageLayoutMode.BENTO_EDITORIAL -> {
                            Row(
                                modifier = Modifier.fillMaxSize(),
                                horizontalArrangement = Arrangement.spacedBy(gap)
                            ) {
                                Column(
                                    modifier = Modifier
                                        .weight(1f)
                                        .fillMaxHeight(),
                                    verticalArrangement = Arrangement.spacedBy(gap)
                                ) {
                                    StoryPhotoImage(
                                        item = photos[0],
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        requestedMaxPx = 280,
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .weight(0.62f)
                                    )
                                    StoryPhotoImage(
                                        item = photos[2],
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        requestedMaxPx = 240,
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .weight(0.38f)
                                    )
                                }
                                Column(
                                    modifier = Modifier
                                        .weight(1f)
                                        .fillMaxHeight(),
                                    verticalArrangement = Arrangement.spacedBy(gap)
                                ) {
                                    StoryPhotoImage(
                                        item = photos[1],
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        requestedMaxPx = 240,
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .weight(0.38f)
                                    )
                                    StoryPhotoImage(
                                        item = photos[3],
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        requestedMaxPx = 280,
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .weight(0.62f)
                                    )
                                }
                            }
                        }
                        else -> {
                            // Crisp 2x2 architectural grid
                            Column(
                                modifier = Modifier.fillMaxSize(),
                                verticalArrangement = Arrangement.spacedBy(gap)
                            ) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .weight(1f),
                                    horizontalArrangement = Arrangement.spacedBy(gap)
                                ) {
                                    StoryPhotoImage(
                                        item = photos[0],
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        requestedMaxPx = 260,
                                        modifier = Modifier
                                            .weight(1f)
                                            .fillMaxHeight()
                                    )
                                    StoryPhotoImage(
                                        item = photos[1],
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        requestedMaxPx = 260,
                                        modifier = Modifier
                                            .weight(1f)
                                            .fillMaxHeight()
                                    )
                                }
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .weight(1f),
                                    horizontalArrangement = Arrangement.spacedBy(gap)
                                ) {
                                    StoryPhotoImage(
                                        item = photos[2],
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        requestedMaxPx = 260,
                                        modifier = Modifier
                                            .weight(1f)
                                            .fillMaxHeight()
                                    )
                                    StoryPhotoImage(
                                        item = photos[3],
                                        isUnmeteredWifi = isUnmeteredWifi,
                                        requestedMaxPx = 260,
                                        modifier = Modifier
                                            .weight(1f)
                                            .fillMaxHeight()
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        Column(
            modifier = Modifier.padding(horizontal = 3.dp),
            verticalArrangement = Arrangement.spacedBy(1.dp)
        ) {
            Text(
                text = collage.title,
                style = MaterialTheme.typography.labelLarge.copy(
                    fontWeight = FontWeight.Medium,
                    fontSize = 13.5.sp
                ),
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = collage.subtitle,
                style = MaterialTheme.typography.bodySmall.copy(fontSize = 11.5.sp),
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun CleanSectionHeader(
    title: String,
    actionLabel: String? = null,
    onActionClick: (() -> Unit)? = null
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 20.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = title,
            style = MaterialTheme.typography.titleMedium.copy(
                fontWeight = FontWeight.SemiBold,
                fontSize = 18.sp
            ),
            color = MaterialTheme.colorScheme.onBackground,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(1f)
        )

        if (actionLabel != null && onActionClick != null) {
            Text(
                text = actionLabel,
                style = MaterialTheme.typography.labelLarge.copy(
                    fontWeight = FontWeight.Medium,
                    fontSize = 13.5.sp
                ),
                color = MaterialTheme.colorScheme.primary,
                modifier = Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .clickable(onClick = onActionClick)
                    .padding(horizontal = 6.dp, vertical = 4.dp)
            )
        }
    }
}
