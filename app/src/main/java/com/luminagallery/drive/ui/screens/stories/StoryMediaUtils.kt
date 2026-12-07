package com.luminagallery.drive.ui.screens.stories

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CalendarToday
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.LocationOn
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ColorMatrix
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import androidx.compose.ui.zIndex
import com.luminagallery.drive.ui.components.OneUiMotion
import kotlinx.coroutines.launch
import coil3.compose.AsyncImage
import coil3.request.CachePolicy
import coil3.request.ImageRequest
import coil3.request.crossfade
import coil3.size.Precision
import coil3.size.Scale
import com.luminagallery.drive.LocalGalleryImageLoader
import com.luminagallery.drive.data.remote.DriveConstants
import com.luminagallery.drive.data.repository.CollageLayoutMath
import com.luminagallery.drive.data.repository.CollageLayoutMode
import com.luminagallery.drive.data.repository.DriveThumbnailRequest
import com.luminagallery.drive.data.repository.LocalThumbnailRequest
import com.luminagallery.drive.data.repository.StoryColorMatrixMath
import com.luminagallery.drive.data.repository.StoryCurator
import com.luminagallery.drive.domain.model.CollageAspectRatio
import com.luminagallery.drive.domain.model.CollageBackdropPreset
import com.luminagallery.drive.domain.model.CollageCaptionFont
import com.luminagallery.drive.domain.model.GalleryStory
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.StoryDayBucket
import com.luminagallery.drive.domain.model.StoryLook
import kotlinx.coroutines.delay
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt

@Composable
internal fun rememberStoryColorFilter(
    look: StoryLook,
    intensity: Float = 1f
): ColorFilter? = remember(look, intensity) {
    if (look == StoryLook.NATURAL || intensity <= 0.01f) {
        null
    } else {
        ColorFilter.colorMatrix(ColorMatrix(StoryColorMatrixMath.buildLookColorMatrixValues(look, intensity)))
    }
}

@Composable
internal fun StoryPhotoImage(
    item: MediaItem,
    isUnmeteredWifi: Boolean,
    modifier: Modifier = Modifier,
    colorFilter: ColorFilter? = null,
    requestedMaxPx: Int = 520,
    contentScale: ContentScale = ContentScale.Crop,
    fallbackItems: List<MediaItem> = emptyList(),
    showPlaceholderBackground: Boolean = true
) {
    val context = LocalContext.current
    val imageLoader = LocalGalleryImageLoader.current
    val candidates = remember(item.id, item.localContentUri, fallbackItems) {
        val raw = buildList(fallbackItems.size + 1) {
            add(item)
            for (fb in fallbackItems) {
                if (fb.id != item.id && StoryCurator.isDisplayableStoryPhoto(fb)) add(fb)
            }
        }.distinctBy { it.id }
        val displayable = raw.filter { StoryCurator.isDisplayableStoryPhoto(it) }
        val loadable = (displayable.ifEmpty { raw }).filter { !it.isLocal || !it.localContentUri.isNullOrBlank() }
        (loadable.ifEmpty { raw }).take(8)
    }

    var fallbackIdx by remember(item.id) { mutableIntStateOf(0) }
    var retryAttempt by remember(item.id) { mutableIntStateOf(0) }
    var loadFailed by remember(item.id) { mutableStateOf(false) }
    var isLoaded by remember(item.id) { mutableStateOf(false) }

    val activeItem = candidates.getOrElse(fallbackIdx.coerceIn(0, candidates.lastIndex)) { item }

    LaunchedEffect(activeItem.id, retryAttempt, fallbackIdx, loadFailed) {
        if (!loadFailed) return@LaunchedEffect
        when {
            retryAttempt == 0 -> {
                delay(240L)
                loadFailed = false
                retryAttempt = 1
            }
            fallbackIdx + 1 < candidates.size -> {
                loadFailed = false
                retryAttempt = 0
                fallbackIdx += 1
            }
            retryAttempt == 1 -> {
                delay(850L)
                loadFailed = false
                retryAttempt = 2
            }
        }
    }

    val request = remember(
        activeItem.id,
        activeItem.isLocal,
        activeItem.isVideo,
        activeItem.localContentUri,
        activeItem.thumbnailLink,
        activeItem.effectiveWidth,
        activeItem.effectiveHeight,
        isUnmeteredWifi,
        requestedMaxPx,
        retryAttempt
    ) {
        val targetPx = requestedMaxPx.coerceAtLeast(180)
        when {
            activeItem.isLocal && !activeItem.localContentUri.isNullOrBlank() -> {
                ImageRequest.Builder(context)
                    .data(
                        LocalThumbnailRequest(
                            contentUri = activeItem.localContentUri,
                            isVideo = activeItem.isVideo,
                            retryAttempt = retryAttempt,
                            expectedWidth = activeItem.effectiveWidth ?: 0,
                            expectedHeight = activeItem.effectiveHeight ?: 0
                        )
                    )
                    .size(targetPx)
                    .scale(Scale.FILL)
                    .precision(Precision.INEXACT)
                    .placeholderMemoryCacheKey(DriveConstants.stableThumbMemoryKey(activeItem.id))
                    .crossfade(if (retryAttempt == 0 && fallbackIdx == 0) 180 else 120)
                    .build()
            }
            !activeItem.isLocal -> {
                ImageRequest.Builder(context)
                    .data(
                        DriveThumbnailRequest(
                            fileId = activeItem.id,
                            thumbnailLink = activeItem.thumbnailLink,
                            isUnmeteredWifi = isUnmeteredWifi,
                            isVideo = activeItem.isVideo,
                            sizeBytes = activeItem.sizeBytes,
                            requestedMaxPx = targetPx,
                            retryAttempt = retryAttempt
                        )
                    )
                    .size(targetPx)
                    .scale(Scale.FILL)
                    .precision(Precision.INEXACT)
                    .apply {
                        if (retryAttempt == 0) {
                            memoryCacheKey(DriveConstants.stableThumbMemoryKey(activeItem.id))
                            diskCacheKey(DriveConstants.stableThumbDiskKey(activeItem.id))
                        } else {
                            placeholderMemoryCacheKey(DriveConstants.stableThumbMemoryKey(activeItem.id))
                            diskCachePolicy(CachePolicy.WRITE_ONLY)
                        }
                    }
                    .crossfade(160)
                    .build()
            }
            else -> null
        }
    }

    val placeholderModifier = if (showPlaceholderBackground && !isLoaded) {
        modifier.background(MaterialTheme.colorScheme.surfaceContainerHigh)
    } else {
        modifier
    }

    AsyncImage(
        model = request,
        imageLoader = imageLoader,
        contentDescription = activeItem.name,
        contentScale = contentScale,
        colorFilter = colorFilter,
        onSuccess = {
            loadFailed = false
            isLoaded = true
        },
        onError = {
            loadFailed = true
        },
        modifier = placeholderModifier
    )
}

internal fun shareSingleUri(context: Context, uri: Uri, mimeType: String) {
    val intent = Intent(Intent.ACTION_SEND).apply {
        type = mimeType
        putExtra(Intent.EXTRA_STREAM, uri)
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    runCatching {
        context.startActivity(Intent.createChooser(intent, "Share"))
    }
}

internal fun resolveCollageLayout(name: String): CollageLayoutMode =
    runCatching { CollageLayoutMode.valueOf(name) }.getOrDefault(CollageLayoutMode.BENTO_EDITORIAL)

internal fun captionFontFamily(font: CollageCaptionFont): FontFamily = when (font) {
    CollageCaptionFont.EDITORIAL_SERIF -> FontFamily.Serif
    CollageCaptionFont.MODERN_SANS -> FontFamily.SansSerif
    CollageCaptionFont.FILM_MONO -> FontFamily.Monospace
}

/**
 * Live WYSIWYG Collage Canvas used both inside Premade Collage Cards (lightweight static mode)
 * and inside the interactive Collage Maker Studio (smooth spring-animated layout morphing +
 * tap-to-swap tiles + film sprockets + Polaroid cards + postcard captions).
 */
@Composable
internal fun CollageLiveCanvas(
    items: List<MediaItem>,
    layout: CollageLayoutMode,
    aspectRatio: CollageAspectRatio,
    backdrop: CollageBackdropPreset,
    spacingRatio: Float,
    cornerRadiusRatio: Float,
    look: StoryLook,
    lookIntensity: Float = 1f,
    captionTitle: String = "",
    captionSubtitle: String = "",
    captionFont: CollageCaptionFont = CollageCaptionFont.EDITORIAL_SERIF,
    isUnmeteredWifi: Boolean = true,
    animateLayout: Boolean = false,
    selectedSwapIndex: Int? = null,
    onTileClick: ((Int) -> Unit)? = null,
    requestedMaxPx: Int = 520,
    modifier: Modifier = Modifier
) {
    val safeItems = remember(items) { items.distinctBy { it.id }.take(9) }
    val colorFilter = rememberStoryColorFilter(look, lookIntensity)
    val startColor by animateColorAsState(
        targetValue = Color(backdrop.startArgb),
        animationSpec = tween(260),
        label = "collageBgStart"
    )
    val endColor by animateColorAsState(
        targetValue = Color(backdrop.endArgb),
        animationSpec = tween(260),
        label = "collageBgEnd"
    )
    val hasCaption = captionTitle.isNotBlank() || captionSubtitle.isNotBlank()

    BoxWithConstraints(
        modifier = modifier
            .aspectRatio(aspectRatio.ratio)
            .background(Brush.linearGradient(colors = listOf(startColor, endColor)))
    ) {
        val density = LocalDensity.current
        val widthPx = with(density) { maxWidth.toPx() }.coerceAtLeast(1f)
        val heightPx = with(density) { maxHeight.toPx() }.coerceAtLeast(1f)
        val spacingPx = (min(widthPx, heightPx) * spacingRatio).coerceIn(0f, min(widthPx, heightPx) * 0.10f)
        val cornerPx = (min(widthPx, heightPx) * cornerRadiusRatio).coerceIn(0f, min(widthPx, heightPx) * 0.14f)
        val captionReservePx = if (hasCaption) (heightPx * 0.12f).coerceIn(22f, heightPx * 0.22f) else 0f

        val cells = remember(safeItems.size, layout, widthPx, heightPx, spacingPx, captionReservePx) {
            CollageLayoutMath.computeCells(
                count = safeItems.size,
                layout = layout,
                canvasWidth = widthPx,
                canvasHeight = heightPx,
                spacing = spacingPx,
                bottomCaptionReserve = captionReservePx
            )
        }

        // Authentic 35mm film sprockets drawn in Compose matching Canvas export
        if (layout == CollageLayoutMode.FILM_STRIP) {
            val isWide = widthPx > (heightPx - captionReservePx) * 1.18f
            val holeColor = if (backdrop.isDark) Color.White.copy(alpha = 0.24f) else Color.Black.copy(alpha = 0.18f)
            Canvas(modifier = Modifier.fillMaxSize()) {
                val usableH = size.height - captionReservePx
                val rail = min(size.width, usableH) * 0.105f
                if (isWide) {
                    val holeW = rail * 0.42f
                    val holeH = rail * 0.46f
                    val count = (size.width / (holeW * 2.2f)).toInt().coerceIn(5, 16)
                    val step = size.width / count
                    for (i in 0 until count) {
                        val cx = step * (i + 0.5f)
                        drawRoundRect(
                            color = holeColor,
                            topLeft = Offset(cx - holeW * 0.5f, rail * 0.26f),
                            size = Size(holeW, holeH),
                            cornerRadius = CornerRadius(holeW * 0.2f, holeW * 0.2f)
                        )
                        drawRoundRect(
                            color = holeColor,
                            topLeft = Offset(cx - holeW * 0.5f, usableH - rail * 0.74f),
                            size = Size(holeW, holeH),
                            cornerRadius = CornerRadius(holeW * 0.2f, holeW * 0.2f)
                        )
                    }
                } else {
                    val holeW = rail * 0.46f
                    val holeH = rail * 0.40f
                    val count = (usableH / (holeH * 2.3f)).toInt().coerceIn(5, 18)
                    val step = usableH / count
                    for (i in 0 until count) {
                        val cy = step * (i + 0.5f)
                        drawRoundRect(
                            color = holeColor,
                            topLeft = Offset(rail * 0.27f, cy - holeH * 0.5f),
                            size = Size(holeW, holeH),
                            cornerRadius = CornerRadius(holeW * 0.2f, holeW * 0.2f)
                        )
                        drawRoundRect(
                            color = holeColor,
                            topLeft = Offset(size.width - rail * 0.73f, cy - holeH * 0.5f),
                            size = Size(holeW, holeH),
                            cornerRadius = CornerRadius(holeW * 0.2f, holeW * 0.2f)
                        )
                    }
                }
            }
        }

        // Photo Cells — keyed by photo.id so Shuffle Order, Tap-to-Swap, and Surprise Me
        // all smoothly glide, resize, and rotate every photo across the canvas with spring physics.
        safeItems.forEachIndexed { idx, photo ->
            val cell = cells.getOrNull(idx) ?: return@forEachIndexed
            key(photo.id) {
                val targetL = cell.left
                val targetT = cell.top
                val targetW = (cell.right - cell.left).coerceAtLeast(4f)
                val targetH = (cell.bottom - cell.top).coerceAtLeast(4f)

                val animL = if (animateLayout) {
                    animateFloatAsState(targetL, spring(dampingRatio = 0.78f, stiffness = 340f), label = "cL").value
                } else targetL
                val animT = if (animateLayout) {
                    animateFloatAsState(targetT, spring(dampingRatio = 0.78f, stiffness = 340f), label = "cT").value
                } else targetT
                val animW = if (animateLayout) {
                    animateFloatAsState(targetW, spring(dampingRatio = 0.78f, stiffness = 340f), label = "cW").value
                } else targetW
                val animH = if (animateLayout) {
                    animateFloatAsState(targetH, spring(dampingRatio = 0.78f, stiffness = 340f), label = "cH").value
                } else targetH
                val animRot = if (animateLayout) {
                    animateFloatAsState(cell.rotationDeg, spring(dampingRatio = 0.74f, stiffness = 320f), label = "cR").value
                } else cell.rotationDeg

                // Subtle physical lift-and-settle pop whenever this photo moves to a new slot
                val hopScale = remember { Animatable(1f) }
                var lastSlotIdx by remember { mutableIntStateOf(idx) }
                LaunchedEffect(idx, animateLayout) {
                    if (animateLayout && lastSlotIdx != idx) {
                        hopScale.snapTo(1f)
                        hopScale.animateTo(1.045f, tween(85))
                        hopScale.animateTo(1f, spring(dampingRatio = 0.62f, stiffness = 420f))
                    }
                    lastSlotIdx = idx
                }

                val isSelectedSwap = selectedSwapIndex == idx
                val swapScale by animateFloatAsState(
                    targetValue = if (isSelectedSwap) 0.94f else 1f,
                    animationSpec = spring(dampingRatio = 0.65f, stiffness = 540f),
                    label = "swapScale"
                )
                val inFlight = animateLayout && (abs(animL - targetL) > 2f || abs(animT - targetT) > 2f)
                val combinedScale = swapScale * hopScale.value

                val cellWDp = with(density) { animW.toDp() }
                val cellHDp = with(density) { animH.toDp() }
                val cornerDp = with(density) { cornerPx.toDp() }
                val accentColor = MaterialTheme.colorScheme.primary

                Box(
                    modifier = Modifier
                        .offset { IntOffset(animL.roundToInt(), animT.roundToInt()) }
                        .size(cellWDp, cellHDp)
                        .zIndex(
                            when {
                                isSelectedSwap -> 20f
                                inFlight -> cell.zIndex + 6f + (idx * 0.05f)
                                else -> cell.zIndex
                            }
                        )
                        .graphicsLayer {
                            rotationZ = animRot
                            scaleX = combinedScale
                            scaleY = combinedScale
                        }
                        .then(
                            if (onTileClick != null) {
                                Modifier.clickable { onTileClick(idx) }
                            } else Modifier
                        )
                ) {
                    if (cell.isPolaroidCard) {
                        val borderDp = with(density) { (min(animW, animH) * 0.055f).coerceIn(2.5f, 10f).toDp() }
                        val bottomChinDp = borderDp * 2.65f
                        val cardShape = RoundedCornerShape((cornerDp * 0.4f).coerceIn(2.dp, 8.dp))
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .shadow(
                                    elevation = if (inFlight) 12.dp else if (animateLayout) 7.dp else 3.dp,
                                    shape = cardShape
                                )
                                .clip(cardShape)
                                .background(Color(0xFFFCFAF5))
                                .then(
                                    if (isSelectedSwap) Modifier.border(2.5.dp, accentColor, cardShape) else Modifier
                                )
                                .padding(start = borderDp, end = borderDp, top = borderDp, bottom = bottomChinDp)
                        ) {
                            StoryPhotoImage(
                                item = photo,
                                isUnmeteredWifi = isUnmeteredWifi,
                                colorFilter = colorFilter,
                                requestedMaxPx = requestedMaxPx,
                                modifier = Modifier.fillMaxSize()
                            )
                        }
                    } else {
                        val shape = RoundedCornerShape(cornerDp)
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .then(
                                    if (inFlight) Modifier.shadow(elevation = 8.dp, shape = shape) else Modifier
                                )
                                .clip(shape)
                                .then(
                                    if (isSelectedSwap) Modifier.border(2.5.dp, accentColor, shape) else Modifier
                                )
                        ) {
                            StoryPhotoImage(
                                item = photo,
                                isUnmeteredWifi = isUnmeteredWifi,
                                colorFilter = colorFilter,
                                requestedMaxPx = requestedMaxPx,
                                modifier = Modifier.fillMaxSize()
                            )
                        }
                    }
                }
            }
        }

        // Postcard / Editorial Caption Band
        if (hasCaption) {
            val captionHeightDp = with(density) { captionReservePx.toDp() }
            val textPrimary = if (backdrop.isDark) Color(0xFFF8F8FC) else Color(0xFF1A1A1E)
            val textSecondary = if (backdrop.isDark) Color(0xFFD6D6E2).copy(alpha = 0.78f) else Color(0xFF3A3A44).copy(alpha = 0.76f)
            val titleSp = (captionHeightDp.value * 0.30f).coerceIn(8.5f, 18f).sp
            val subSp = (captionHeightDp.value * 0.17f).coerceIn(6.5f, 11f).sp

            Column(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .height(captionHeightDp)
                    .padding(horizontal = 10.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                if (captionTitle.isNotBlank()) {
                    Text(
                        text = captionTitle,
                        fontFamily = captionFontFamily(captionFont),
                        fontWeight = FontWeight.Bold,
                        fontSize = titleSp,
                        lineHeight = titleSp * 1.15f,
                        color = textPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        textAlign = TextAlign.Center
                    )
                }
                if (captionSubtitle.isNotBlank()) {
                    Text(
                        text = captionSubtitle.uppercase(),
                        fontFamily = if (captionFont == CollageCaptionFont.FILM_MONO) FontFamily.Monospace else FontFamily.SansSerif,
                        fontWeight = FontWeight.Medium,
                        fontSize = subSp,
                        letterSpacing = 1.2.sp,
                        color = textSecondary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        textAlign = TextAlign.Center
                    )
                }
            }
        }
    }
}

/**
 * Miniature wireframe glyph visualizing each CollageLayoutMode inside the Collage Studio picker.
 */
@Composable
internal fun CollageLayoutMiniIcon(
    layout: CollageLayoutMode,
    tint: Color,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.size(28.dp)) {
        val w = size.width
        val h = size.height
        val sampleCount = when (layout) {
            CollageLayoutMode.SIDE_BY_SIDE, CollageLayoutMode.VERTICAL_STACK, CollageLayoutMode.FILM_STRIP -> 3
            CollageLayoutMode.SPOTLIGHT_SPLIT -> 4
            else -> 4
        }
        val cells = CollageLayoutMath.computeCells(
            count = sampleCount,
            layout = layout,
            canvasWidth = w,
            canvasHeight = h,
            spacing = 2.2f
        )
        cells.forEach { c ->
            drawRoundRect(
                color = tint.copy(alpha = 0.85f),
                topLeft = Offset(c.left, c.top),
                size = Size((c.right - c.left).coerceAtLeast(2f), (c.bottom - c.top).coerceAtLeast(2f)),
                cornerRadius = CornerRadius(2.5f, 2.5f)
            )
        }
    }
}

/**
 * Fast, tactile multi-source photo picker for Collage Maker & Custom Story Maker:
 * browse by Recent Photos, by Photo Day (1-tap "Use day"!), or by Trips!
 */
@Composable
internal fun StoryPhotoPickerDialog(
    title: String,
    allPhotos: List<MediaItem>,
    dayBuckets: List<StoryDayBucket>,
    trips: List<GalleryStory>,
    initialSelected: List<MediaItem>,
    minSelection: Int = 2,
    maxSelection: Int = 9,
    isUnmeteredWifi: Boolean = true,
    onConfirm: (selected: List<MediaItem>, suggestedTitle: String?) -> Unit,
    onDismiss: () -> Unit
) {
    val selectedList = remember {
        mutableStateListOf<MediaItem>().apply {
            addAll(initialSelected.filterNot { it.isVideo }.take(maxSelection))
        }
    }
    var activeTab by remember { mutableIntStateOf(0) } // 0 = Recent, 1 = Days, 2 = Trips
    var suggestedLabel by remember { mutableIntStateOf(-1) }
    val selectedIds = selectedList.mapTo(HashSet()) { it.id }
    val pickerScope = rememberCoroutineScope()
    val sheetReveal = remember { Animatable(0f) }
    var isDismissingPicker by remember { mutableStateOf(false) }

    LaunchedEffect(Unit) {
        sheetReveal.animateTo(1f, tween(270, easing = OneUiMotion.MorphOpenEasing))
    }

    fun dismissPickerSmooth(then: () -> Unit = onDismiss) {
        if (isDismissingPicker) return
        isDismissingPicker = true
        pickerScope.launch {
            sheetReveal.animateTo(0f, tween(190, easing = OneUiMotion.MorphCloseEasing))
            then()
        }
    }

    fun toggleItem(item: MediaItem) {
        val existingIdx = selectedList.indexOfFirst { it.id == item.id }
        if (existingIdx >= 0) {
            selectedList.removeAt(existingIdx)
        } else if (selectedList.size < maxSelection) {
            selectedList.add(item)
        }
    }

    Dialog(
        onDismissRequest = { dismissPickerSmooth() },
        properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false)
    ) {
        val dialogView = LocalView.current
        SideEffect {
            (dialogView.parent as? DialogWindowProvider)?.window?.setDimAmount(0f)
        }
        BackHandler(enabled = !isDismissingPicker) {
            dismissPickerSmooth()
        }
        val reveal = sheetReveal.value.coerceIn(0f, 1f)
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black.copy(alpha = 0.56f * reveal))
        ) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        translationY = (1f - reveal) * 88.dp.toPx()
                        val s = 0.965f + 0.035f * reveal
                        scaleX = s
                        scaleY = s
                        alpha = reveal
                        val topCornerPx = (28.dp.toPx() * (1f - reveal)).coerceAtLeast(0f)
                        if (topCornerPx > 0.5f) {
                            clip = true
                            shape = RoundedCornerShape(topStart = topCornerPx, topEnd = topCornerPx)
                        }
                    }
                    .background(MaterialTheme.colorScheme.background)
                    .statusBarsPadding()
                    .navigationBarsPadding()
            ) {
                // Top bar
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    IconButton(onClick = { dismissPickerSmooth() }) {
                        Icon(Icons.Rounded.Close, contentDescription = "Close")
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = title,
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
                        )
                        Text(
                            text = "${selectedList.size} of $maxSelection selected (min $minSelection)",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Button(
                        enabled = selectedList.size >= minSelection && !isDismissingPicker,
                        onClick = {
                            val picked = selectedList.toList()
                            dismissPickerSmooth { onConfirm(picked, null) }
                        },
                    shape = RoundedCornerShape(50),
                    contentPadding = PaddingValues(horizontal = 18.dp, vertical = 8.dp)
                ) {
                    Text("Done")
                }
            }

            // Source tabs: Recent | By Day | Trips
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 4.dp)
                    .clip(RoundedCornerShape(50))
                    .background(MaterialTheme.colorScheme.surfaceContainerHigh)
                    .padding(4.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                val tabs = listOf(
                    Triple(0, "Recent", Icons.Rounded.PhotoLibrary),
                    Triple(1, "By Day", Icons.Rounded.CalendarToday),
                    Triple(2, "Trips", Icons.Rounded.LocationOn)
                )
                tabs.forEach { (idx, label, icon) ->
                    val active = activeTab == idx
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = if (active) MaterialTheme.colorScheme.primary else Color.Transparent,
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(50))
                            .clickable { activeTab = idx }
                    ) {
                        Row(
                            modifier = Modifier.padding(vertical = 8.dp),
                            horizontalArrangement = Arrangement.Center,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = icon,
                                contentDescription = null,
                                modifier = Modifier.size(15.dp),
                                tint = if (active) MaterialTheme.colorScheme.onPrimary
                                else MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Spacer(Modifier.width(5.dp))
                            Text(
                                text = label,
                                fontSize = 12.5.sp,
                                fontWeight = if (active) FontWeight.SemiBold else FontWeight.Medium,
                                color = if (active) MaterialTheme.colorScheme.onPrimary
                                else MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                }
            }

            // Selected filmstrip preview
            if (selectedList.isNotEmpty()) {
                LazyRow(
                    contentPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    items(selectedList, key = { "sel_${it.id}" }) { item ->
                        Box(
                            modifier = Modifier
                                .size(54.dp)
                                .clip(RoundedCornerShape(12.dp))
                                .clickable { toggleItem(item) }
                        ) {
                            StoryPhotoImage(
                                item = item,
                                isUnmeteredWifi = isUnmeteredWifi,
                                requestedMaxPx = 180,
                                modifier = Modifier.fillMaxSize()
                            )
                            Box(
                                modifier = Modifier
                                    .align(Alignment.TopEnd)
                                    .padding(3.dp)
                                    .size(16.dp)
                                    .clip(CircleShape)
                                    .background(Color.Black.copy(alpha = 0.7f)),
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Close,
                                    contentDescription = "Remove",
                                    tint = Color.White,
                                    modifier = Modifier.size(11.dp)
                                )
                            }
                        }
                    }
                }
            }

            when (activeTab) {
                0 -> {
                    val photoPool = remember(allPhotos) { allPhotos.filterNot { it.isVideo }.take(240) }
                    LazyVerticalGrid(
                        columns = GridCells.Fixed(4),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 8.dp),
                        horizontalArrangement = Arrangement.spacedBy(2.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        items(photoPool, key = { it.id }) { item ->
                            val orderIdx = selectedList.indexOfFirst { it.id == item.id }
                            val isSel = orderIdx >= 0
                            Box(
                                modifier = Modifier
                                    .aspectRatio(1f)
                                    .clip(RoundedCornerShape(6.dp))
                                    .clickable { toggleItem(item) }
                            ) {
                                StoryPhotoImage(
                                    item = item,
                                    isUnmeteredWifi = isUnmeteredWifi,
                                    requestedMaxPx = 260,
                                    modifier = Modifier.fillMaxSize()
                                )
                                if (isSel) {
                                    Box(
                                        modifier = Modifier
                                            .fillMaxSize()
                                            .background(MaterialTheme.colorScheme.primary.copy(alpha = 0.24f))
                                            .border(2.dp, MaterialTheme.colorScheme.primary, RoundedCornerShape(6.dp))
                                    )
                                }
                                Box(
                                    modifier = Modifier
                                        .align(Alignment.TopEnd)
                                        .padding(5.dp)
                                        .size(22.dp)
                                        .clip(CircleShape)
                                        .background(
                                            if (isSel) MaterialTheme.colorScheme.primary
                                            else Color.Black.copy(alpha = 0.35f)
                                        )
                                        .border(1.2.dp, Color.White.copy(alpha = 0.9f), CircleShape),
                                    contentAlignment = Alignment.Center
                                ) {
                                    if (isSel) {
                                        Text(
                                            text = "${orderIdx + 1}",
                                            color = MaterialTheme.colorScheme.onPrimary,
                                            fontSize = 11.sp,
                                            fontWeight = FontWeight.Bold
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                1 -> {
                    LazyColumn(
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        items(dayBuckets, key = { it.id }) { bucket ->
                            Surface(
                                shape = RoundedCornerShape(20.dp),
                                color = MaterialTheme.colorScheme.surfaceContainer,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable {
                                        val picks = bucket.items.filterNot { it.isVideo }.take(min(6, maxSelection))
                                        if (picks.size >= minSelection) {
                                            onConfirm(picks, bucket.title)
                                        }
                                    }
                            ) {
                                Column(
                                    modifier = Modifier.padding(14.dp),
                                    verticalArrangement = Arrangement.spacedBy(10.dp)
                                ) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.SpaceBetween
                                    ) {
                                        Column(modifier = Modifier.weight(1f)) {
                                            Text(
                                                text = bucket.title,
                                                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis
                                            )
                                            Text(
                                                text = bucket.subtitle,
                                                style = MaterialTheme.typography.labelSmall,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant
                                            )
                                        }
                                        Surface(
                                            shape = RoundedCornerShape(50),
                                            color = MaterialTheme.colorScheme.primaryContainer
                                        ) {
                                            Text(
                                                text = "Use day",
                                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                                color = MaterialTheme.colorScheme.onPrimaryContainer,
                                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                                            )
                                        }
                                    }
                                    LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                        items(bucket.items.take(8), key = { "${bucket.id}_${it.id}" }) { photo ->
                                            val isSel = photo.id in selectedIds
                                            Box(
                                                modifier = Modifier
                                                    .size(66.dp)
                                                    .clip(RoundedCornerShape(12.dp))
                                                    .clickable { toggleItem(photo) }
                                            ) {
                                                StoryPhotoImage(
                                                    item = photo,
                                                    isUnmeteredWifi = isUnmeteredWifi,
                                                    requestedMaxPx = 220,
                                                    modifier = Modifier.fillMaxSize()
                                                )
                                                if (isSel) {
                                                    Box(
                                                        modifier = Modifier
                                                            .align(Alignment.TopEnd)
                                                            .padding(4.dp)
                                                            .size(18.dp)
                                                            .clip(CircleShape)
                                                            .background(MaterialTheme.colorScheme.primary),
                                                        contentAlignment = Alignment.Center
                                                    ) {
                                                        Icon(
                                                            Icons.Rounded.Check,
                                                            contentDescription = null,
                                                            tint = MaterialTheme.colorScheme.onPrimary,
                                                            modifier = Modifier.size(12.dp)
                                                        )
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                else -> {
                    if (trips.isEmpty()) {
                        Box(modifier = Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                            Text(
                                text = "Geotagged trips will appear here automatically",
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    } else {
                        LazyColumn(
                            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            items(trips, key = { it.id }) { trip ->
                                val tripPhotos = remember(trip.items) { trip.items.filterNot { it.isVideo } }
                                if (tripPhotos.size >= minSelection) {
                                    Surface(
                                        shape = RoundedCornerShape(20.dp),
                                        color = MaterialTheme.colorScheme.surfaceContainer,
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .clickable {
                                                val picked = tripPhotos.take(min(6, maxSelection))
                                                dismissPickerSmooth { onConfirm(picked, trip.title) }
                                            }
                                    ) {
                                        Row(
                                            modifier = Modifier.padding(12.dp),
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                                        ) {
                                            StoryPhotoImage(
                                                item = trip.coverItem,
                                                isUnmeteredWifi = isUnmeteredWifi,
                                                requestedMaxPx = 240,
                                                modifier = Modifier
                                                    .size(64.dp)
                                                    .clip(RoundedCornerShape(14.dp))
                                            )
                                            Column(modifier = Modifier.weight(1f)) {
                                                Text(
                                                    text = trip.title,
                                                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold)
                                                )
                                                Text(
                                                    text = "${trip.dateRangeLabel} · ${tripPhotos.size} photos",
                                                    style = MaterialTheme.typography.labelSmall,
                                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                                )
                                            }
                                            Surface(
                                                shape = RoundedCornerShape(50),
                                                color = MaterialTheme.colorScheme.primaryContainer
                                            ) {
                                                Text(
                                                    text = "Use trip",
                                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        }
    }
}
