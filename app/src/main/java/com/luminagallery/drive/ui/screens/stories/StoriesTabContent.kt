package com.luminagallery.drive.ui.screens.stories

import androidx.activity.BackEventCompat
import androidx.activity.compose.PredictiveBackHandler
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.FavoriteBorder
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Favorite
import androidx.compose.material.icons.rounded.HourglassEmpty
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import kotlinx.coroutines.launch
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Outline
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import coil3.compose.AsyncImage
import coil3.request.ImageRequest
import coil3.request.crossfade
import com.luminagallery.drive.LocalGalleryImageLoader
import com.luminagallery.drive.data.remote.DriveConstants
import com.luminagallery.drive.data.repository.LocalThumbnailRequest
import com.luminagallery.drive.domain.model.GalleryStory
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.StoryCategory
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlin.math.abs
import kotlin.math.max

/**
 * Samsung One UI Gallery-inspired Stories Tab:
 *  - Featured Hero Story Pager with ambient top glow, NEW pill, editorial title & day count.
 *  - Horizontal "Trips" carousel (geotagged locations).
 *  - Horizontal "Other stories" carousel (monthly memories & video reels).
 *  - Tapping any Story launches a cinematic Ken Burns animated slideshow player!
 */
private data class StoryCardOrigin(
    val rectInScreen: Rect,
    val cornerRadius: Dp
)

internal data class StoryMorphTransform(
    val scale: Float,
    val translationX: Float,
    val translationY: Float,
    val clipLeft: Float,
    val clipTop: Float,
    val clipRight: Float,
    val clipBottom: Float,
    val localCornerRadiusPx: Float,
    val needsClip: Boolean,
    val contentAlpha: Float,
    val chromeAlpha: Float,
    val backdropAlpha: Float
)

/**
 * Pure-Kotlin HyperOS aspect-preserving rect-to-rect morph math for Stories open & return transitions:
 * uses uniform cover scaling + an animated rounded-rect clip window so the photo NEVER stretches
 * while smoothly blooming out of, tracking predictive back/swipe-down, and flying straight back
 * into the exact tapped Story card — matching Photos, Albums, Collections & People.
 */
internal object StoryMorphMath {
    const val MAX_BACKDROP_ALPHA = 0.94f

    fun transformForRect(
        containerW: Float,
        containerH: Float,
        rect: Rect,
        cornerPx: Float,
        contentAlpha: Float,
        chromeAlpha: Float,
        backdropAlpha: Float
    ): StoryMorphTransform {
        if (containerW <= 1f || containerH <= 1f) {
            return StoryMorphTransform(
                scale = 1f,
                translationX = 0f,
                translationY = 0f,
                clipLeft = 0f,
                clipTop = 0f,
                clipRight = containerW.coerceAtLeast(1f),
                clipBottom = containerH.coerceAtLeast(1f),
                localCornerRadiusPx = 0f,
                needsClip = false,
                contentAlpha = contentAlpha,
                chromeAlpha = chromeAlpha,
                backdropAlpha = backdropAlpha
            )
        }
        val curW = (rect.right - rect.left).coerceAtLeast(1f)
        val curH = (rect.bottom - rect.top).coerceAtLeast(1f)
        val scale = max(curW / containerW, curH / containerH).coerceIn(0.05f, 1.5f)
        val clipW = (curW / scale).coerceIn(1f, containerW)
        val clipH = (curH / scale).coerceIn(1f, containerH)
        val clipLeft = (containerW - clipW) * 0.5f
        val clipTop = (containerH - clipH) * 0.5f
        val clipRight = clipLeft + clipW
        val clipBottom = clipTop + clipH
        val tx = rect.left - clipLeft * scale
        val ty = rect.top - clipTop * scale
        val localCorner = (cornerPx / scale).coerceAtLeast(0f)
        val needsClip = localCorner > 0.5f ||
            clipLeft > 0.5f ||
            clipTop > 0.5f ||
            (containerW - clipRight) > 0.5f ||
            (containerH - clipBottom) > 0.5f

        return StoryMorphTransform(
            scale = scale,
            translationX = tx,
            translationY = ty,
            clipLeft = clipLeft,
            clipTop = clipTop,
            clipRight = clipRight,
            clipBottom = clipBottom,
            localCornerRadiusPx = localCorner,
            needsClip = needsClip,
            contentAlpha = contentAlpha.coerceIn(0f, 1f),
            chromeAlpha = chromeAlpha.coerceIn(0f, 1f),
            backdropAlpha = backdropAlpha.coerceIn(0f, 1f)
        )
    }

    fun computeRectMorphTransform(
        containerW: Float,
        containerH: Float,
        fromRect: Rect,
        toRect: Rect,
        fromCornerPx: Float,
        toCornerPx: Float,
        progress: Float,
        isClosing: Boolean,
        hasOrigin: Boolean = true,
        fromBackdropAlpha: Float = MAX_BACKDROP_ALPHA,
        fromChromeAlpha: Float = 1f
    ): StoryMorphTransform {
        val t = progress.coerceIn(0f, 1f)
        val curRect = Rect(
            left = fromRect.left + (toRect.left - fromRect.left) * t,
            top = fromRect.top + (toRect.top - fromRect.top) * t,
            right = fromRect.right + (toRect.right - fromRect.right) * t,
            bottom = fromRect.bottom + (toRect.bottom - fromRect.bottom) * t
        )
        val cornerPx = (fromCornerPx + (toCornerPx - fromCornerPx) * t).coerceAtLeast(0f)

        val chromeAlpha: Float
        val backdropAlpha: Float
        val contentAlpha: Float
        if (isClosing) {
            val openness = 1f - t
            // Chrome disappears quickly on close (and never flashes back if drag/predictive back already hid it)
            chromeAlpha = (fromChromeAlpha * ((openness - 0.65f) / 0.35f).coerceIn(0f, 1f)).coerceIn(0f, 1f)
            // Backdrop fades monotonically from its exact release opacity down to 0f (no dark flash!)
            backdropAlpha = (fromBackdropAlpha * openness).coerceIn(0f, 1f)
            // Keep card 100% solid when landing directly on top of the hidden source card;
            // smoothly fade out when no source card rect exists (e.g. opened from album slideshow).
            contentAlpha = if (hasOrigin) 1f else openness
        } else {
            chromeAlpha = ((t - 0.55f) / 0.45f).coerceIn(0f, 1f)
            backdropAlpha = (t * MAX_BACKDROP_ALPHA).coerceIn(0f, 1f)
            contentAlpha = if (hasOrigin) 1f else (t / 0.22f).coerceIn(0f, 1f)
        }

        return transformForRect(
            containerW = containerW,
            containerH = containerH,
            rect = curRect,
            cornerPx = cornerPx,
            contentAlpha = contentAlpha,
            chromeAlpha = chromeAlpha,
            backdropAlpha = backdropAlpha
        )
    }

    fun computeDraggedRect(
        containerW: Float,
        containerH: Float,
        dragOffsetX: Float,
        dragOffsetY: Float
    ): Pair<Rect, Float> {
        val dragFraction = (dragOffsetY / 420f).coerceIn(0f, 1f)
        val scale = 1f - 0.22f * dragFraction
        val w = containerW * scale
        val h = containerH * scale
        val left = (containerW - w) * 0.5f + dragOffsetX * 0.65f
        val top = (containerH - h) * 0.5f + dragOffsetY
        return Rect(left, top, left + w, top + h) to dragFraction
    }

    fun computePredictiveBackRect(
        containerW: Float,
        containerH: Float,
        progress: Float,
        swipeEdge: Int
    ): Pair<Rect, Float> {
        val eased = OneUiMotion.gestureResistance(progress.coerceIn(0f, 1f))
        val scale = 1f - 0.16f * eased
        val w = containerW * scale
        val h = containerH * scale
        val edgeSign = if (swipeEdge == BackEventCompat.EDGE_RIGHT) -1f else 1f
        val shiftX = edgeSign * containerW * 0.06f * eased
        val left = (containerW - w) * 0.5f + shiftX
        val top = (containerH - h) * 0.5f
        return Rect(left, top, left + w, top + h) to eased
    }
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

@Composable
fun StoriesTabContent(
    stories: List<GalleryStory>,
    isUnmeteredWifi: Boolean,
    onToggleFavoriteStory: (GalleryStory) -> Unit,
    onOpenLocations: () -> Unit,
    modifier: Modifier = Modifier
) {
    var activeStory by remember { mutableStateOf<GalleryStory?>(null) }
    var activeStoryOrigin by remember { mutableStateOf<StoryCardOrigin?>(null) }
    val cardOrigins = remember { mutableStateMapOf<String, StoryCardOrigin>() }
    val hostView = LocalView.current
    val locBuf = remember { IntArray(2) }

    fun launchStory(story: GalleryStory) {
        activeStoryOrigin = cardOrigins[story.id]
        activeStory = story
    }

    val featured = remember(stories) { stories.filter { it.category == StoryCategory.FEATURED } }
    val trips = remember(stories) { stories.filter { it.category == StoryCategory.TRIP } }
    val otherStories = remember(stories) { stories.filter { it.category == StoryCategory.OTHER } }

    if (stories.isEmpty()) {
        Box(
            modifier = modifier.fillMaxSize(),
            contentAlignment = Alignment.Center
        ) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier.padding(32.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.AutoAwesome,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary.copy(alpha = 0.7f),
                    modifier = Modifier.size(44.dp)
                )
                Text(
                    text = "Stories appear automatically",
                    style = MaterialTheme.typography.titleMedium
                )
                Text(
                    text = "As you capture photos and trips, your best moments are curated here automatically.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
            }
        }
        return
    }

    LazyColumn(
        modifier = modifier.fillMaxSize(),
        contentPadding = PaddingValues(top = 6.dp, bottom = 96.dp),
        verticalArrangement = Arrangement.spacedBy(24.dp)
    ) {
        // 1. Featured Hero Story Carousel (matching Samsung Gallery Stories!)
        if (featured.isNotEmpty()) {
            item(key = "featured_stories") {
                val pagerState = rememberPagerState(pageCount = { featured.size })
                HorizontalPager(
                    state = pagerState,
                    contentPadding = PaddingValues(horizontal = 24.dp),
                    pageSpacing = 14.dp,
                    modifier = Modifier.fillMaxWidth()
                ) { page ->
                    val story = featured[page]
                    val isMorphSourceHidden = activeStory?.id == story.id
                    FeaturedStoryHeroCard(
                        story = story,
                        pageIndex = page + 1,
                        totalPages = featured.size,
                        isUnmeteredWifi = isUnmeteredWifi,
                        isSourceHidden = isMorphSourceHidden,
                        onBoundsChanged = { rect ->
                            cardOrigins[story.id] = StoryCardOrigin(rect, 24.dp)
                        },
                        hostView = hostView,
                        locBuf = locBuf,
                        onClick = { launchStory(story) },
                        onToggleFavorite = { onToggleFavoriteStory(story) }
                    )
                }
            }
        }

        // 2. Trips Section ("Trips 13 >")
        if (trips.isNotEmpty()) {
            item(key = "trips_section") {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable(onClick = onOpenLocations)
                            .padding(horizontal = 20.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Text(
                                text = "Trips",
                                style = MaterialTheme.typography.titleMedium.copy(
                                    fontWeight = FontWeight.SemiBold
                                )
                            )
                            Text(
                                text = trips.size.toString(),
                                style = MaterialTheme.typography.titleSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Icon(
                            imageVector = Icons.Rounded.ChevronRight,
                            contentDescription = "All places",
                            tint = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }

                    LazyRow(
                        contentPadding = PaddingValues(horizontal = 20.dp),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        items(
                            items = trips,
                            key = { it.id }
                        ) { story ->
                            val isMorphSourceHidden = activeStory?.id == story.id
                            CompactStoryCard(
                                story = story,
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
                    }
                }
            }
        }

        // 3. Other Stories Section ("Other stories 27")
        if (otherStories.isNotEmpty()) {
            item(key = "other_stories_section") {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 20.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text = "Other stories",
                            style = MaterialTheme.typography.titleMedium.copy(
                                fontWeight = FontWeight.SemiBold
                            )
                        )
                        Text(
                            text = otherStories.size.toString(),
                            style = MaterialTheme.typography.titleSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }

                    LazyRow(
                        contentPadding = PaddingValues(horizontal = 20.dp),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        items(
                            items = otherStories,
                            key = { it.id }
                        ) { story ->
                            val isMorphSourceHidden = activeStory?.id == story.id
                            CompactStoryCard(
                                story = story,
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
                    }
                }
            }
        }
    }

    // Full-screen Ken Burns Story Slideshow Player with true HyperOS Rect-to-Rect card morph!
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
            onDismiss = {
                activeStory = null
                activeStoryOrigin = null
            }
        )
    }
}

@Composable
private fun FeaturedStoryHeroCard(
    story: GalleryStory,
    pageIndex: Int,
    totalPages: Int,
    isUnmeteredWifi: Boolean,
    isSourceHidden: Boolean = false,
    onBoundsChanged: (Rect) -> Unit = {},
    hostView: android.view.View = LocalView.current,
    locBuf: IntArray = remember { IntArray(2) },
    onClick: () -> Unit,
    onToggleFavorite: () -> Unit
) {
    val heartScale by animateFloatAsState(
        targetValue = if (story.isFavorited) 1.18f else 1.0f,
        animationSpec = spring(dampingRatio = Spring.DampingRatioMediumBouncy),
        label = "storyHeart"
    )

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(0.92f)
            .onGloballyPositioned { coords ->
                measureRectInScreen(coords, hostView, locBuf)?.let(onBoundsChanged)
            }
            .graphicsLayer { alpha = if (isSourceHidden) 0f else 1f }
            .oneUiClickable(pressedScale = 0.96f, hoveredScale = 1.015f, onClick = onClick)
            .clip(RoundedCornerShape(24.dp))
            .background(MaterialTheme.colorScheme.surfaceContainer)
    ) {
        StoryCoverImage(
            item = story.coverItem,
            isUnmeteredWifi = isUnmeteredWifi,
            modifier = Modifier.fillMaxSize()
        )

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    Brush.verticalGradient(
                        colorStops = arrayOf(
                            0.0f to Color.Black.copy(alpha = 0.14f),
                            0.45f to Color.Transparent,
                            0.74f to Color.Black.copy(alpha = 0.52f),
                            1.0f to Color.Black.copy(alpha = 0.88f)
                        )
                    )
                )
        )

        if (story.isNew) {
            Text(
                text = "NEW",
                fontSize = 10.sp,
                fontWeight = FontWeight.Bold,
                color = Color.White,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(14.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .background(Color(0xFFE05226))
                    .padding(horizontal = 8.dp, vertical = 2.dp)
            )
        }

        Column(
            modifier = Modifier
                .align(Alignment.BottomStart)
                .fillMaxWidth()
                .padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                text = story.title,
                fontFamily = FontFamily.Serif,
                fontSize = 23.sp,
                lineHeight = 28.sp,
                fontWeight = FontWeight.Medium,
                color = Color.White,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = story.subtitle,
                style = MaterialTheme.typography.bodyMedium,
                color = Color.White.copy(alpha = 0.85f)
            )

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier.padding(top = 4.dp)
            ) {
                IconButton(
                    onClick = onToggleFavorite,
                    modifier = Modifier.size(34.dp)
                ) {
                    Icon(
                        imageVector = if (story.isFavorited) Icons.Rounded.Favorite else Icons.Outlined.FavoriteBorder,
                        contentDescription = "Favorite story",
                        tint = if (story.isFavorited) Color(0xFFFF5C77) else Color.White,
                        modifier = Modifier
                            .size(22.dp)
                            .graphicsLayer {
                                scaleX = heartScale
                                scaleY = heartScale
                            }
                    )
                }

                StoryPill(text = "$pageIndex / $totalPages")

                story.daySpanLabel?.let { span ->
                    Surface(
                        shape = RoundedCornerShape(16.dp),
                        color = Color.Black.copy(alpha = 0.45f)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.HourglassEmpty,
                                contentDescription = null,
                                tint = Color.White,
                                modifier = Modifier.size(13.dp)
                            )
                            Text(
                                text = span,
                                style = MaterialTheme.typography.labelSmall,
                                color = Color.White
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun CompactStoryCard(
    story: GalleryStory,
    isUnmeteredWifi: Boolean,
    isSourceHidden: Boolean = false,
    onBoundsChanged: (Rect) -> Unit = {},
    hostView: android.view.View = LocalView.current,
    locBuf: IntArray = remember { IntArray(2) },
    onClick: () -> Unit,
    onToggleFavorite: () -> Unit
) {
    Box(
        modifier = Modifier
            .width(164.dp)
            .height(178.dp)
            .onGloballyPositioned { coords ->
                measureRectInScreen(coords, hostView, locBuf)?.let(onBoundsChanged)
            }
            .graphicsLayer { alpha = if (isSourceHidden) 0f else 1f }
            .oneUiClickable(pressedScale = 0.94f, hoveredScale = 1.025f, onClick = onClick)
            .clip(RoundedCornerShape(22.dp))
            .background(MaterialTheme.colorScheme.surfaceContainer)
    ) {
        StoryCoverImage(
            item = story.coverItem,
            isUnmeteredWifi = isUnmeteredWifi,
            modifier = Modifier.fillMaxSize()
        )

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    Brush.verticalGradient(
                        colorStops = arrayOf(
                            0.0f to Color.Black.copy(alpha = 0.2f),
                            0.42f to Color.Transparent,
                            1.0f to Color.Black.copy(alpha = 0.82f)
                        )
                    )
                )
        )

        Row(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            if (story.isNew) {
                Text(
                    text = "NEW",
                    fontSize = 9.5.sp,
                    fontWeight = FontWeight.Bold,
                    color = Color.White,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(Color(0xFFEA580C))
                        .padding(horizontal = 6.dp, vertical = 2.dp)
                )
            }
            Icon(
                imageVector = if (story.isFavorited) Icons.Rounded.Favorite else Icons.Outlined.FavoriteBorder,
                contentDescription = "Favorite",
                tint = if (story.isFavorited) Color(0xFFFF5C77) else Color.White,
                modifier = Modifier
                    .size(20.dp)
                    .clickable(onClick = onToggleFavorite)
            )
        }

        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 14.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(3.dp)
        ) {
            Text(
                text = story.title,
                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                color = Color.White,
                textAlign = TextAlign.Center,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = story.dateRangeLabel,
                style = MaterialTheme.typography.labelSmall,
                color = Color.White.copy(alpha = 0.82f),
                textAlign = TextAlign.Center,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun StoryPill(text: String) {
    Surface(
        shape = RoundedCornerShape(16.dp),
        color = Color.Black.copy(alpha = 0.45f)
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall,
            color = Color.White,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
        )
    }
}

@Composable
private fun StoryCoverImage(
    item: MediaItem,
    isUnmeteredWifi: Boolean,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val imageLoader = LocalGalleryImageLoader.current
    val request = remember(item.id, item.isLocal, item.isVideo, item.localContentUri, item.thumbnailLink, isUnmeteredWifi) {
        if (item.isLocal && !item.localContentUri.isNullOrBlank()) {
            val data: Any = if (item.isVideo) {
                LocalThumbnailRequest(item.localContentUri, isVideo = true)
            } else {
                item.localContentUri
            }
            ImageRequest.Builder(context)
                .data(data)
                .crossfade(200)
                .build()
        } else {
            ImageRequest.Builder(context)
                .data(
                    com.luminagallery.drive.data.repository.DriveThumbnailRequest(
                        fileId = item.id,
                        thumbnailLink = item.thumbnailLink,
                        isUnmeteredWifi = isUnmeteredWifi,
                        isVideo = item.isVideo,
                        sizeBytes = item.sizeBytes,
                        requestedMaxPx = 440
                    )
                )
                .memoryCacheKey(DriveConstants.stableThumbMemoryKey(item.id))
                .diskCacheKey(DriveConstants.stableThumbDiskKey(item.id))
                .crossfade(160)
                .build()
        }
    }

    AsyncImage(
        model = request,
        imageLoader = imageLoader,
        contentDescription = item.name,
        contentScale = ContentScale.Crop,
        modifier = modifier
    )
}

/**
 * Full-screen cinematic Ken Burns animated Story Player:
 *  - Plays all items in the story (no silent 20-item cutoff!)
 *  - Hold anywhere to pause, tap left/right or swipe horizontally to jump slides
 *  - Shows a crisp video badge on video memories
 */
@Composable
fun StorySlideshowDialog(
    story: GalleryStory,
    isUnmeteredWifi: Boolean,
    originBoundsInScreen: Rect? = null,
    originCornerRadius: Dp = 24.dp,
    onToggleFavorite: (() -> Unit)? = null,
    onOpenItem: ((MediaItem) -> Unit)? = null,
    onDismiss: () -> Unit
) {
    val slides = remember(story.id, story.items) { story.items }
    if (slides.isEmpty()) {
        LaunchedEffect(story.id) { onDismiss() }
        return
    }

    var currentIndex by remember(story.id) { mutableIntStateOf(0) }
    var isPaused by remember(story.id) { mutableStateOf(false) }
    var isHoldingPause by remember(story.id) { mutableStateOf(false) }
    var slideProgress by remember(story.id) { mutableFloatStateOf(0f) }

    val safeIndex = currentIndex.coerceIn(0, slides.lastIndex)
    val activeItem = slides[safeIndex]
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val originCornerPx = remember(density, originCornerRadius) { with(density) { originCornerRadius.toPx() } }
    val dragCornerMaxPx = remember(density) { with(density) { 26.dp.toPx() } }

    // 0f = exact source Story card rect, 1f = full screen
    val openMorphAnim = remember(story.id) { Animatable(0f) }
    // 0f -> 1f when flying back from current visual rect (full-screen, predictive-back, or dragged) into source Story card
    val closeMorphAnim = remember(story.id) { Animatable(0f) }
    val dismissDragX = remember(story.id) { Animatable(0f) }
    val dismissDragY = remember(story.id) { Animatable(0f) }
    val predictiveBackProgress = remember(story.id) { Animatable(0f) }
    var predictiveBackEdge by remember(story.id) { mutableIntStateOf(BackEventCompat.EDGE_LEFT) }
    var isPredictiveBackActive by remember(story.id) { mutableStateOf(false) }
    var isDismissing by remember(story.id) { mutableStateOf(false) }
    var closeStartRect by remember(story.id) { mutableStateOf<Rect?>(null) }
    var closeStartCornerPx by remember(story.id) { mutableFloatStateOf(0f) }
    var closeStartBackdropAlpha by remember(story.id) { mutableFloatStateOf(StoryMorphMath.MAX_BACKDROP_ALPHA) }
    var closeStartChromeAlpha by remember(story.id) { mutableFloatStateOf(1f) }
    var containerSize by remember(story.id) { mutableStateOf(IntSize.Zero) }
    var dialogOriginInScreen by remember(story.id) { mutableStateOf(androidx.compose.ui.geometry.Offset.Zero) }
    val hasMeasuredContainer = containerSize.width > 0 && containerSize.height > 0

    val localOriginRect = remember(originBoundsInScreen, dialogOriginInScreen) {
        originBoundsInScreen?.let { r ->
            Rect(
                left = r.left - dialogOriginInScreen.x,
                top = r.top - dialogOriginInScreen.y,
                right = r.right - dialogOriginInScreen.x,
                bottom = r.bottom - dialogOriginInScreen.y
            )
        }
    }

    fun dismissSmooth(fromPredictiveBack: Boolean = false) {
        if (isDismissing) return
        isDismissing = true
        val cw = containerSize.width.toFloat().coerceAtLeast(1f)
        val ch = containerSize.height.toFloat().coerceAtLeast(1f)
        val pbProg = predictiveBackProgress.value
        val (dragRect, dragFrac) = StoryMorphMath.computeDraggedRect(
            containerW = cw,
            containerH = ch,
            dragOffsetX = dismissDragX.value,
            dragOffsetY = dismissDragY.value
        )
        when {
            pbProg > 0.005f -> {
                val (pbRect, eased) = StoryMorphMath.computePredictiveBackRect(cw, ch, pbProg, predictiveBackEdge)
                closeStartRect = pbRect
                closeStartCornerPx = dragCornerMaxPx * eased
                closeStartBackdropAlpha = (StoryMorphMath.MAX_BACKDROP_ALPHA * (1f - eased * 0.85f)).coerceIn(0f, 1f)
                closeStartChromeAlpha = (1f - eased * 2.4f).coerceIn(0f, 1f)
            }
            dragFrac > 0.005f -> {
                closeStartRect = dragRect
                closeStartCornerPx = dragCornerMaxPx * dragFrac
                closeStartBackdropAlpha = (StoryMorphMath.MAX_BACKDROP_ALPHA * (1f - dragFrac * 0.88f)).coerceIn(0f, 1f)
                closeStartChromeAlpha = (1f - dragFrac * 2.2f).coerceIn(0f, 1f)
            }
            else -> {
                closeStartRect = Rect(0f, 0f, cw, ch)
                closeStartCornerPx = 0f
                closeStartBackdropAlpha = StoryMorphMath.MAX_BACKDROP_ALPHA
                closeStartChromeAlpha = 1f
            }
        }
        val closeDurationMs = if (fromPredictiveBack && pbProg > 0.05f) {
            OneUiMotion.PREDICTIVE_MORPH_CLOSE_MS
        } else {
            OneUiMotion.MORPH_CLOSE_MS
        }
        scope.launch {
            closeMorphAnim.snapTo(0f)
            closeMorphAnim.animateTo(
                targetValue = 1f,
                animationSpec = tween(
                    durationMillis = closeDurationMs,
                    easing = OneUiMotion.MorphCloseEasing
                )
            )
            onDismiss()
        }
    }

    LaunchedEffect(story.id, hasMeasuredContainer) {
        if (!hasMeasuredContainer) return@LaunchedEffect
        openMorphAnim.animateTo(
            targetValue = 1f,
            animationSpec = tween(
                durationMillis = OneUiMotion.MORPH_OPEN_MS,
                easing = OneUiMotion.MorphOpenEasing
            )
        )
    }

    LaunchedEffect(currentIndex, isPaused, isHoldingPause, isDismissing, isPredictiveBackActive) {
        if (isPaused || isHoldingPause || isDismissing || isPredictiveBackActive) return@LaunchedEffect
        val steps = 90
        val startStep = (slideProgress * steps).toInt()
        for (step in startStep..steps) {
            slideProgress = step / steps.toFloat()
            delay(45L)
        }
        if (currentIndex < slides.lastIndex) {
            currentIndex++
            slideProgress = 0f
        } else {
            dismissSmooth()
        }
    }

    Dialog(
        onDismissRequest = { dismissSmooth() },
        properties = DialogProperties(
            usePlatformDefaultWidth = false,
            decorFitsSystemWindows = false,
            dismissOnBackPress = true,
            dismissOnClickOutside = false
        )
    ) {
        // Remove Android's static Dialog window dim so our 120Hz Compose scrim smoothly tracks the
        // exact card morph, predictive back, and swipe-down gesture (identical to HyperOsRectMorphFrame)!
        val dialogView = LocalView.current
        SideEffect {
            (dialogView.parent as? DialogWindowProvider)?.window?.setDimAmount(0f)
        }
        // Live Android 14+ predictive back gesture tracking (both left & right edges) + button back:
        // shrinks & rounds the Story card live under the thumb, then flies straight into its Stories card!
        PredictiveBackHandler(enabled = !isDismissing) { progressFlow ->
            isPredictiveBackActive = true
            try {
                progressFlow.collect { backEvent ->
                    predictiveBackEdge = backEvent.swipeEdge
                    predictiveBackProgress.snapTo(backEvent.progress.coerceIn(0f, 1f))
                }
                isPredictiveBackActive = false
                dismissSmooth(fromPredictiveBack = true)
            } catch (_: CancellationException) {
                isPredictiveBackActive = false
                predictiveBackProgress.animateTo(0f, OneUiMotion.fluidSpring())
            }
        }
        val dialogLocBuf = remember { IntArray(2) }

        val cw = containerSize.width.toFloat().coerceAtLeast(1f)
        val ch = containerSize.height.toFloat().coerceAtLeast(1f)
        val fullRect = Rect(0f, 0f, cw, ch)
        val fallbackCardRect = remember(cw, ch) {
            val w = cw * 0.86f
            val h = ch * 0.86f
            Rect((cw - w) * 0.5f, (ch - h) * 0.5f, (cw + w) * 0.5f, (ch + h) * 0.5f)
        }
        val hasOrigin = localOriginRect != null
        val targetCardRect = localOriginRect ?: fallbackCardRect

        val morphTransform = when {
            isDismissing -> {
                val startR = closeStartRect ?: fullRect
                StoryMorphMath.computeRectMorphTransform(
                    containerW = cw,
                    containerH = ch,
                    fromRect = startR,
                    toRect = targetCardRect,
                    fromCornerPx = closeStartCornerPx,
                    toCornerPx = originCornerPx,
                    progress = closeMorphAnim.value,
                    isClosing = true,
                    hasOrigin = hasOrigin,
                    fromBackdropAlpha = closeStartBackdropAlpha,
                    fromChromeAlpha = closeStartChromeAlpha
                )
            }
            openMorphAnim.value < 0.999f -> {
                StoryMorphMath.computeRectMorphTransform(
                    containerW = cw,
                    containerH = ch,
                    fromRect = targetCardRect,
                    toRect = fullRect,
                    fromCornerPx = originCornerPx,
                    toCornerPx = 0f,
                    progress = openMorphAnim.value,
                    isClosing = false,
                    hasOrigin = hasOrigin
                )
            }
            predictiveBackProgress.value > 0.001f -> {
                val (pbRect, eased) = StoryMorphMath.computePredictiveBackRect(
                    containerW = cw,
                    containerH = ch,
                    progress = predictiveBackProgress.value,
                    swipeEdge = predictiveBackEdge
                )
                StoryMorphMath.transformForRect(
                    containerW = cw,
                    containerH = ch,
                    rect = pbRect,
                    cornerPx = dragCornerMaxPx * eased,
                    contentAlpha = 1f,
                    chromeAlpha = (1f - eased * 2.4f).coerceIn(0f, 1f),
                    backdropAlpha = (StoryMorphMath.MAX_BACKDROP_ALPHA * (1f - eased * 0.85f)).coerceIn(0f, 1f)
                )
            }
            else -> {
                val (draggedRect, dragFrac) = StoryMorphMath.computeDraggedRect(
                    containerW = cw,
                    containerH = ch,
                    dragOffsetX = dismissDragX.value,
                    dragOffsetY = dismissDragY.value
                )
                StoryMorphMath.transformForRect(
                    containerW = cw,
                    containerH = ch,
                    rect = draggedRect,
                    cornerPx = dragCornerMaxPx * dragFrac,
                    contentAlpha = 1f,
                    chromeAlpha = (1f - dragFrac * 2.2f).coerceIn(0f, 1f),
                    backdropAlpha = (StoryMorphMath.MAX_BACKDROP_ALPHA * (1f - dragFrac * 0.88f)).coerceIn(0f, 1f)
                )
            }
        }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .onSizeChanged { containerSize = it }
                .onGloballyPositioned {
                    dialogView.getLocationOnScreen(dialogLocBuf)
                    val ox = dialogLocBuf[0].toFloat()
                    val oy = dialogLocBuf[1].toFloat()
                    if (dialogOriginInScreen.x != ox || dialogOriginInScreen.y != oy) {
                        dialogOriginInScreen = androidx.compose.ui.geometry.Offset(ox, oy)
                    }
                }
                .background(Color.Black.copy(alpha = if (hasMeasuredContainer) morphTransform.backdropAlpha else 0f))
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        transformOrigin = TransformOrigin(0f, 0f)
                        scaleX = morphTransform.scale
                        scaleY = morphTransform.scale
                        translationX = morphTransform.translationX
                        translationY = morphTransform.translationY
                        alpha = if (hasMeasuredContainer) morphTransform.contentAlpha else 0f
                        if (morphTransform.needsClip) {
                            clip = true
                            val r = morphTransform.localCornerRadiusPx
                            val cl = morphTransform.clipLeft
                            val ct = morphTransform.clipTop
                            val cr = morphTransform.clipRight
                            val cb = morphTransform.clipBottom
                            shape = object : Shape {
                                override fun createOutline(
                                    size: Size,
                                    layoutDirection: LayoutDirection,
                                    density: Density
                                ): Outline = Outline.Rounded(
                                    RoundRect(
                                        left = cl,
                                        top = ct,
                                        right = cr,
                                        bottom = cb,
                                        cornerRadius = CornerRadius(r, r)
                                    )
                                )
                            }
                        }
                    }
                    .background(Color.Black)
                    .pointerInput(slides.size) {
                        detectTapGestures(
                            onPress = {
                                isHoldingPause = true
                                tryAwaitRelease()
                                isHoldingPause = false
                            },
                            onTap = { tapOffset ->
                                if (isDismissing) return@detectTapGestures
                                if (tapOffset.x < size.width * 0.32f) {
                                    if (currentIndex > 0) {
                                        currentIndex--
                                        slideProgress = 0f
                                    }
                                } else {
                                    if (currentIndex < slides.lastIndex) {
                                        currentIndex++
                                        slideProgress = 0f
                                    } else {
                                        dismissSmooth()
                                    }
                                }
                            }
                        )
                    }
                    .pointerInput(slides.size) {
                        detectVerticalDragGestures(
                            onDragStart = { isHoldingPause = true },
                            onVerticalDrag = { change, dragAmount ->
                                if (isDismissing) return@detectVerticalDragGestures
                                val dx = change.position.x - change.previousPosition.x
                                scope.launch {
                                    dismissDragX.snapTo(dismissDragX.value + dx)
                                    dismissDragY.snapTo((dismissDragY.value + dragAmount).coerceAtLeast(0f))
                                }
                            },
                            onDragCancel = {
                                isHoldingPause = false
                                scope.launch {
                                    launch {
                                        dismissDragX.animateTo(0f, OneUiMotion.fluidSpring())
                                    }
                                    dismissDragY.animateTo(0f, OneUiMotion.fluidSpring())
                                }
                            },
                            onDragEnd = {
                                isHoldingPause = false
                                if (dismissDragY.value > 150f) {
                                    dismissSmooth()
                                } else {
                                    scope.launch {
                                        launch {
                                            dismissDragX.animateTo(0f, OneUiMotion.fluidSpring())
                                        }
                                        dismissDragY.animateTo(0f, OneUiMotion.fluidSpring())
                                    }
                                }
                            }
                        )
                    }
                    .pointerInput(slides.size) {
                        var dragAccum = 0f
                        detectHorizontalDragGestures(
                            onDragStart = {
                                dragAccum = 0f
                                isHoldingPause = true
                            },
                            onHorizontalDrag = { _, dragAmount ->
                                dragAccum += dragAmount
                            },
                            onDragCancel = { isHoldingPause = false },
                            onDragEnd = {
                                isHoldingPause = false
                                if (isDismissing) return@detectHorizontalDragGestures
                                if (abs(dragAccum) > 70f) {
                                    if (dragAccum < 0f) {
                                        if (currentIndex < slides.lastIndex) {
                                            currentIndex++
                                            slideProgress = 0f
                                        } else {
                                            dismissSmooth()
                                        }
                                    } else if (currentIndex > 0) {
                                        currentIndex--
                                        slideProgress = 0f
                                    }
                                }
                            }
                        )
                    }
            ) {
            Crossfade(
                targetState = activeItem,
                animationSpec = tween(durationMillis = 550),
                label = "storySlideCrossfade"
            ) { activeSlide ->
                val slideScale = remember(activeSlide.id) { Animatable(1f) }
                LaunchedEffect(activeSlide.id, isPaused, isHoldingPause) {
                    if (!isPaused && !isHoldingPause) {
                        val remaining = ((1.09f - slideScale.value) / 0.09f).coerceIn(0f, 1f)
                        slideScale.animateTo(
                            targetValue = 1.09f,
                            animationSpec = tween(
                                durationMillis = (remaining * 4200f).toInt().coerceAtLeast(100),
                                easing = LinearEasing
                            )
                        )
                    }
                }
                Box(modifier = Modifier.fillMaxSize()) {
                    StoryCoverImage(
                        item = activeSlide,
                        isUnmeteredWifi = isUnmeteredWifi,
                        modifier = Modifier
                            .fillMaxSize()
                            .graphicsLayer {
                                scaleX = slideScale.value
                                scaleY = slideScale.value
                            }
                    )
                    if (activeSlide.isVideo) {
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color.Black.copy(alpha = 0.62f),
                            modifier = Modifier
                                .align(Alignment.Center)
                                .graphicsLayer { alpha = morphTransform.chromeAlpha }
                                .then(
                                    if (onOpenItem != null) {
                                        Modifier.clickable {
                                            isPaused = true
                                            onDismiss()
                                            onOpenItem(activeSlide)
                                        }
                                    } else Modifier
                                )
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Videocam,
                                    contentDescription = null,
                                    tint = Color.White,
                                    modifier = Modifier.size(20.dp)
                                )
                                Text(
                                    text = if (onOpenItem != null) "Play video" else "Video clip",
                                    color = Color.White,
                                    style = MaterialTheme.typography.labelLarge
                                )
                            }
                        }
                    }
                }
            }

            // Top progress bar(s) + header
            Column(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .graphicsLayer { alpha = morphTransform.chromeAlpha }
                    .background(
                        Brush.verticalGradient(
                            colors = listOf(Color.Black.copy(alpha = 0.72f), Color.Transparent)
                        )
                    )
                    .statusBarsPadding()
                    .padding(horizontal = 14.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                if (slides.size <= 20) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        slides.indices.forEach { idx ->
                            val p = when {
                                idx < safeIndex -> 1f
                                idx == safeIndex -> slideProgress
                                else -> 0f
                            }
                            LinearProgressIndicator(
                                progress = { p },
                                color = Color.White,
                                trackColor = Color.White.copy(alpha = 0.28f),
                                modifier = Modifier
                                    .weight(1f)
                                    .height(2.5.dp)
                                    .clip(CircleShape)
                            )
                        }
                    }
                } else {
                    val overallProgress = ((safeIndex + slideProgress) / slides.size.toFloat()).coerceIn(0f, 1f)
                    LinearProgressIndicator(
                        progress = { overallProgress },
                        color = Color.White,
                        trackColor = Color.White.copy(alpha = 0.28f),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(3.dp)
                            .clip(CircleShape)
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = story.title,
                            style = MaterialTheme.typography.titleMedium,
                            color = Color.White,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = activeItem.fullDateLabel,
                            style = MaterialTheme.typography.labelSmall,
                            color = Color.White.copy(alpha = 0.78f)
                        )
                    }
                    IconButton(onClick = { isPaused = !isPaused }) {
                        com.luminagallery.drive.ui.components.AnimatedPlayPauseIcon(
                            isPlaying = !isPaused,
                            tint = Color.White
                        )
                    }
                    if (onToggleFavorite != null) {
                        IconButton(onClick = onToggleFavorite) {
                            com.luminagallery.drive.ui.components.AnimatedFavoriteIcon(
                                isFavorite = story.isFavorited,
                                activeTint = Color(0xFFFF5C77),
                                animationKey = story.id
                            )
                        }
                    }
                    IconButton(onClick = { dismissSmooth() }) {
                        Icon(
                            imageVector = Icons.Rounded.Close,
                            contentDescription = "Close",
                            tint = Color.White
                        )
                    }
                }
            }

            // Bottom caption
            Row(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .graphicsLayer { alpha = morphTransform.chromeAlpha }
                    .background(
                        Brush.verticalGradient(
                            colors = listOf(Color.Transparent, Color.Black.copy(alpha = 0.76f))
                        )
                    )
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 22.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = "${safeIndex + 1} of ${slides.size} · ${story.dateRangeLabel}",
                    style = MaterialTheme.typography.labelMedium,
                    color = Color.White.copy(alpha = 0.85f)
                )
                if (onOpenItem != null) {
                    Text(
                        text = "Open",
                        style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                        color = Color.White,
                        modifier = Modifier
                            .clip(RoundedCornerShape(50))
                            .background(Color.White.copy(alpha = 0.16f))
                            .clickable {
                                onDismiss()
                                onOpenItem(activeItem)
                            }
                            .padding(horizontal = 12.dp, vertical = 5.dp)
                    )
                }
            }
            }
        }
    }
}
