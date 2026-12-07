package com.luminagallery.drive.ui.screens.stories

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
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
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.Casino
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ColorLens
import androidx.compose.material.icons.rounded.Dashboard
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.Palette
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Shuffle
import androidx.compose.material.icons.rounded.TextFields
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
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
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Outline
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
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
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.data.repository.CollageLayoutMath
import com.luminagallery.drive.data.repository.CollageLayoutMode
import com.luminagallery.drive.data.repository.CollageOptions
import com.luminagallery.drive.domain.model.CollageAspectRatio
import com.luminagallery.drive.domain.model.CollageBackdropPreset
import com.luminagallery.drive.domain.model.CollageCaptionFont
import com.luminagallery.drive.domain.model.GalleryStory
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.PremadeCollage
import com.luminagallery.drive.domain.model.StoryDayBucket
import com.luminagallery.drive.domain.model.StoryLook
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlinx.coroutines.launch

import kotlin.random.Random

/**
 * Shuffles [items] while guaranteeing a visibly different order whenever `items.size >= 2`.
 * Prefers a full derangement (no item staying in its previous slot) so every collage tile
 * smoothly glides across the canvas on each tap of "Shuffle order".
 */
internal fun <T> shuffleCollageItemsDifferent(
    items: List<T>,
    random: Random = Random.Default
): List<T> {
    if (items.size < 2) return items
    if (items.size == 2) return listOf(items[1], items[0])
    var bestFallback: List<T>? = null
    repeat(16) {
        val candidate = items.shuffled(random)
        var fixedPoints = 0
        for (i in items.indices) {
            if (candidate[i] == items[i]) fixedPoints++
        }
        if (fixedPoints == 0) return candidate
        if (fixedPoints < items.size && bestFallback == null) {
            bestFallback = candidate
        }
    }
    return bestFallback ?: (items.drop(1) + items.first())
}

internal data class CollageStudioRequest(
    val initialItems: List<MediaItem>,
    val initialLayout: CollageLayoutMode = CollageLayoutMode.BENTO_EDITORIAL,
    val initialAspect: CollageAspectRatio = CollageAspectRatio.PORTRAIT_4_5,
    val initialBackdrop: CollageBackdropPreset = CollageBackdropPreset.OBSIDIAN,
    val initialLook: StoryLook = StoryLook.NATURAL,
    val initialCaptionTitle: String = "",
    val initialCaptionSubtitle: String = "",
    val initialShowCaption: Boolean = true,
    val initialFont: CollageCaptionFont = CollageCaptionFont.EDITORIAL_SERIF,
    val openPickerImmediately: Boolean = false
) {
    companion object {
        fun fromPremade(premade: PremadeCollage): CollageStudioRequest = CollageStudioRequest(
            initialItems = premade.items,
            initialLayout = resolveCollageLayout(premade.layoutName),
            initialAspect = premade.aspectRatio,
            initialBackdrop = premade.backdrop,
            initialLook = premade.look,
            initialCaptionTitle = premade.title,
            initialCaptionSubtitle = premade.stampLabel,
            initialShowCaption = premade.showCaptionStamp,
            initialFont = premade.captionFont
        )
    }
}

private enum class CollageStudioTab(val label: String, val icon: ImageVector) {
    LAYOUT("Layout", Icons.Rounded.Dashboard),
    FRAME("Frame", Icons.Rounded.Palette),
    LOOK("Look", Icons.Rounded.ColorLens),
    CAPTION("Stamp", Icons.Rounded.TextFields)
}

/**
 * Full-screen interactive Lumina Collage Maker & Remix Studio:
 *  - Live animated WYSIWYG canvas supporting 9 editorial layouts (Bento, Polaroid, 35mm Film,
 *    Postcard, Spotlight, Hero, Grid, Row, Strip) and 5 aspect ratios
 *  - Tap any photo frame to swap positions, 1-tap Shuffle / Surprise Remix, and built-in Day/Trip picker
 *  - Solid & gradient paper/aurora backdrops, unified photographic Looks, and postcard caption stamps
 *  - High-resolution 2048px on-device export to Pictures/LuminaGallery or Android Share Sheet
 */
@Composable
internal fun CollageStudioDialog(
    request: CollageStudioRequest,
    allPhotos: List<MediaItem>,
    dayBuckets: List<StoryDayBucket>,
    trips: List<GalleryStory>,
    isUnmeteredWifi: Boolean,
    originBoundsInScreen: Rect? = null,
    originCornerRadius: Dp = 20.dp,
    onCompletedMessage: (String) -> Unit,
    onDismiss: () -> Unit
) {
    val container = LocalAppContainer.current
    val context = LocalContext.current
    val haptic = LocalHapticFeedback.current
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()

    var items by remember(request) {
        mutableStateOf(request.initialItems.filterNot { it.isVideo }.distinctBy { it.id }.take(9))
    }
    var layout by remember(request) { mutableStateOf(request.initialLayout) }
    var aspect by remember(request) { mutableStateOf(request.initialAspect) }
    var backdrop by remember(request) { mutableStateOf(request.initialBackdrop) }
    var look by remember(request) { mutableStateOf(request.initialLook) }
    var lookIntensity by remember(request) { mutableFloatStateOf(0.90f) }
    var spacingRatio by remember(request) { mutableFloatStateOf(0.024f) }
    var cornerRatio by remember(request) { mutableFloatStateOf(0.036f) }
    var showCaption by remember(request) { mutableStateOf(request.initialShowCaption) }
    var captionTitle by remember(request) { mutableStateOf(request.initialCaptionTitle) }
    var captionSubtitle by remember(request) { mutableStateOf(request.initialCaptionSubtitle) }
    var captionFont by remember(request) { mutableStateOf(request.initialFont) }

    var activeTab by remember { mutableStateOf(CollageStudioTab.LAYOUT) }
    var swapIndex by remember { mutableStateOf<Int?>(null) }
    var showPhotoPicker by remember(request) { mutableStateOf(request.openPickerImmediately || items.size < 2) }
    var isExporting by remember { mutableStateOf(false) }

    // HyperOS rect-to-rect card morph open & return animation
    val openMorphAnim = remember(request) { Animatable(0f) }
    val closeMorphAnim = remember(request) { Animatable(0f) }
    var isDismissing by remember(request) { mutableStateOf(false) }
    var containerSize by remember { mutableStateOf(IntSize.Zero) }
    var dialogOriginInScreen by remember { mutableStateOf(Offset.Zero) }
    val originCornerPx = with(density) { originCornerRadius.toPx() }
    val hasMeasuredContainer = containerSize.width > 0 && containerSize.height > 0
    val localOriginRect = remember(originBoundsInScreen, dialogOriginInScreen) {
        originBoundsInScreen?.let { r ->
            if (r.width > 4f && r.height > 4f) {
                Rect(
                    left = r.left - dialogOriginInScreen.x,
                    top = r.top - dialogOriginInScreen.y,
                    right = r.right - dialogOriginInScreen.x,
                    bottom = r.bottom - dialogOriginInScreen.y
                )
            } else null
        }
    }
    LaunchedEffect(request) {
        openMorphAnim.snapTo(0f)
        openMorphAnim.animateTo(
            targetValue = 1f,
            animationSpec = tween(
                durationMillis = OneUiMotion.MORPH_OPEN_MS,
                easing = OneUiMotion.MorphOpenEasing
            )
        )
    }
    fun dismissSmooth() {
        if (isExporting || isDismissing) return
        isDismissing = true
        scope.launch {
            closeMorphAnim.snapTo(0f)
            closeMorphAnim.animateTo(
                targetValue = 1f,
                animationSpec = tween(
                    durationMillis = OneUiMotion.MORPH_CLOSE_MS,
                    easing = OneUiMotion.MorphCloseEasing
                )
            )
            onDismiss()
        }
    }

    val ambientGlowColor by animateColorAsState(
        targetValue = Color(backdrop.endArgb).copy(alpha = 0.45f),
        animationSpec = tween(350),
        label = "studioGlow"
    )

    fun buildExportOptions(): CollageOptions {
        val outputWidth = 2048
        val minDim = minOf(
            outputWidth.toFloat(),
            CollageLayoutMath.resolveCanvasHeight(outputWidth.toFloat(), layout, aspect)
        )
        return CollageOptions(
            layout = layout,
            spacingPx = (minDim * spacingRatio).toInt().coerceIn(0, 120),
            cornerRadiusPx = (minDim * cornerRatio).coerceIn(0f, 160f),
            backgroundColor = Color(backdrop.startArgb).toArgb(),
            backgroundEndColor = Color(backdrop.endArgb).toArgb(),
            aspectRatio = aspect,
            look = look,
            lookIntensity = lookIntensity,
            captionText = if (showCaption) captionTitle.trim() else "",
            captionSubtitle = if (showCaption) captionSubtitle.trim() else "",
            captionFont = captionFont,
            captionIsLightText = backdrop.isDark,
            outputWidthPx = outputWidth
        )
    }

    fun exportCollage(saveToGallery: Boolean) {
        if (isExporting || items.size < 2) return
        isExporting = true
        scope.launch {
            container.collagePdfCreator.createCollage(
                items = items,
                options = buildExportOptions(),
                saveToGallery = saveToGallery
            ).onSuccess { uri ->
                isExporting = false
                if (saveToGallery) {
                    container.localMediaRepository.notifyPermissionChanged()
                    onCompletedMessage("Saved collage to Pictures/LuminaGallery")
                    dismissSmooth()
                } else {
                    shareSingleUri(context, uri, "image/jpeg")
                }
            }.onFailure { err ->
                isExporting = false
                onCompletedMessage(err.localizedMessage ?: "Couldn't export collage")
            }
        }
    }

    fun shuffleOrder() {
        if (items.size < 2) return
        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
        swapIndex = null
        items = shuffleCollageItemsDifferent(items)
    }

    fun surpriseRemix() {
        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
        swapIndex = null
        if (items.size >= 2) {
            items = shuffleCollageItemsDifferent(items)
        }
        val creativeLayouts = listOf(
            CollageLayoutMode.BENTO_EDITORIAL,
            CollageLayoutMode.POLAROID_STACK,
            CollageLayoutMode.FILM_STRIP,
            CollageLayoutMode.POSTCARD_HERO,
            CollageLayoutMode.SPOTLIGHT_SPLIT,
            CollageLayoutMode.HERO_TOP,
            CollageLayoutMode.AUTO_GRID
        )
        layout = creativeLayouts.filter { it != layout }.random()
        backdrop = CollageBackdropPreset.entries.filter { it != backdrop }.random()
        val funLooks = listOf(StoryLook.NATURAL, StoryLook.GOLDEN, StoryLook.FILM_35MM, StoryLook.VIVID, StoryLook.CINEMA, StoryLook.DREAMY)
        look = funLooks.random()
    }

    Dialog(
        onDismissRequest = { dismissSmooth() },
        properties = DialogProperties(
            usePlatformDefaultWidth = false,
            decorFitsSystemWindows = false,
            dismissOnBackPress = !isExporting,
            dismissOnClickOutside = false
        )
    ) {
        val dialogView = LocalView.current
        SideEffect {
            (dialogView.parent as? DialogWindowProvider)?.window?.setDimAmount(0f)
        }
        BackHandler(enabled = !isExporting && !isDismissing) {
            dismissSmooth()
        }
        val dialogLocBuf = remember { IntArray(2) }
        val cw = containerSize.width.toFloat().coerceAtLeast(1f)
        val ch = containerSize.height.toFloat().coerceAtLeast(1f)
        val fullRect = Rect(0f, 0f, cw, ch)
        val fallbackCardRect = remember(cw, ch) {
            val w = cw * 0.88f
            val h = ch * 0.88f
            Rect((cw - w) * 0.5f, (ch - h) * 0.5f, (cw + w) * 0.5f, (ch + h) * 0.5f)
        }
        val hasOrigin = localOriginRect != null
        val targetCardRect = localOriginRect ?: fallbackCardRect
        val morphTransform = if (isDismissing) {
            StoryMorphMath.computeRectMorphTransform(
                containerW = cw,
                containerH = ch,
                fromRect = fullRect,
                toRect = targetCardRect,
                fromCornerPx = 0f,
                toCornerPx = originCornerPx,
                progress = closeMorphAnim.value,
                isClosing = true,
                hasOrigin = hasOrigin
            )
        } else {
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

        Box(
            modifier = Modifier
                .fillMaxSize()
                .onSizeChanged { containerSize = it }
                .onGloballyPositioned {
                    dialogView.getLocationOnScreen(dialogLocBuf)
                    val ox = dialogLocBuf[0].toFloat()
                    val oy = dialogLocBuf[1].toFloat()
                    if (dialogOriginInScreen.x != ox || dialogOriginInScreen.y != oy) {
                        dialogOriginInScreen = Offset(ox, oy)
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
                    .background(Color(0xFF07070A))
            ) {
                // Soft radial ambient darkroom halo reacting to backdrop choice
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(420.dp)
                        .background(
                            Brush.verticalGradient(
                                colors = listOf(ambientGlowColor, Color.Transparent)
                            )
                        )
                )

                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .statusBarsPadding()
                        .navigationBarsPadding()
                ) {
                    // Top Studio Toolbar
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 10.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        IconButton(onClick = { dismissSmooth() }) {
                        Icon(Icons.Rounded.Close, contentDescription = "Close", tint = Color.White)
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Collage Studio",
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                            color = Color.White,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = "${items.size} photos · ${layout.label}",
                            style = MaterialTheme.typography.labelSmall,
                            color = Color.White.copy(alpha = 0.65f)
                        )
                    }

                    IconButton(
                        enabled = !isExporting,
                        onClick = { showPhotoPicker = true }
                    ) {
                        Icon(
                            Icons.Rounded.PhotoLibrary,
                            contentDescription = "Choose photos",
                            tint = Color.White
                        )
                    }

                    IconButton(
                        enabled = !isExporting && items.size >= 2,
                        onClick = { exportCollage(saveToGallery = false) }
                    ) {
                        Icon(
                            Icons.Rounded.Share,
                            contentDescription = "Share collage",
                            tint = Color.White
                        )
                    }

                    Spacer(Modifier.width(4.dp))

                    Surface(
                        shape = RoundedCornerShape(50),
                        color = if (items.size >= 2 && !isExporting) Color(0xFF4E8BFF) else Color.White.copy(alpha = 0.16f),
                        modifier = Modifier
                            .oneUiClickable(enabled = items.size >= 2 && !isExporting) {
                                exportCollage(saveToGallery = true)
                            }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            if (isExporting) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(14.dp),
                                    strokeWidth = 2.dp,
                                    color = Color.White
                                )
                            } else {
                                Icon(
                                    Icons.Rounded.Download,
                                    contentDescription = null,
                                    tint = Color.White,
                                    modifier = Modifier.size(16.dp)
                                )
                            }
                            Text(
                                text = if (isExporting) "Saving" else "Save",
                                color = Color.White,
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold)
                            )
                        }
                    }
                }

                // Live Interactive Collage Canvas Stage
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .padding(horizontal = 20.dp, vertical = 6.dp),
                    contentAlignment = Alignment.Center
                ) {
                    if (items.size < 2) {
                        Surface(
                            shape = RoundedCornerShape(24.dp),
                            color = Color.White.copy(alpha = 0.08f),
                            border = BorderStroke(1.dp, Color.White.copy(alpha = 0.14f)),
                            modifier = Modifier
                                .oneUiClickable { showPhotoPicker = true }
                                .padding(12.dp)
                        ) {
                            Column(
                                modifier = Modifier.padding(horizontal = 28.dp, vertical = 24.dp),
                                horizontalAlignment = Alignment.CenterHorizontally,
                                verticalArrangement = Arrangement.spacedBy(10.dp)
                            ) {
                                Icon(
                                    Icons.Rounded.PhotoLibrary,
                                    contentDescription = null,
                                    tint = Color(0xFF4E8BFF),
                                    modifier = Modifier.size(36.dp)
                                )
                                Text(
                                    text = "Pick 2–9 photos to start",
                                    color = Color.White,
                                    style = MaterialTheme.typography.titleMedium
                                )
                                Text(
                                    text = "Choose from Recent, a full Day, or any Trip",
                                    color = Color.White.copy(alpha = 0.65f),
                                    style = MaterialTheme.typography.bodySmall
                                )
                            }
                        }
                    } else {
                        Box(
                            modifier = Modifier
                                .fillMaxHeight()
                                .widthIn(max = 390.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            CollageLiveCanvas(
                                items = items,
                                layout = layout,
                                aspectRatio = aspect,
                                backdrop = backdrop,
                                spacingRatio = spacingRatio,
                                cornerRadiusRatio = cornerRatio,
                                look = look,
                                lookIntensity = lookIntensity,
                                captionTitle = if (showCaption) captionTitle else "",
                                captionSubtitle = if (showCaption) captionSubtitle else "",
                                captionFont = captionFont,
                                isUnmeteredWifi = isUnmeteredWifi,
                                animateLayout = true,
                                selectedSwapIndex = swapIndex,
                                onTileClick = { clickedIdx ->
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    val prev = swapIndex
                                    if (prev == null) {
                                        swapIndex = clickedIdx
                                    } else if (prev == clickedIdx) {
                                        swapIndex = null
                                    } else if (prev in items.indices && clickedIdx in items.indices) {
                                        val mutable = items.toMutableList()
                                        val tmp = mutable[prev]
                                        mutable[prev] = mutable[clickedIdx]
                                        mutable[clickedIdx] = tmp
                                        items = mutable
                                        swapIndex = null
                                    }
                                },
                                requestedMaxPx = 720,
                                modifier = Modifier
                                    .shadow(22.dp, RoundedCornerShape(16.dp))
                                    .clip(RoundedCornerShape(16.dp))
                            )
                        }

                        // Floating quick action pills above bottom dock (Swap hint / Shuffle / Surprise)
                        Row(
                            modifier = Modifier
                                .align(Alignment.BottomCenter)
                                .padding(bottom = 4.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            AnimatedVisibility(
                                visible = swapIndex != null,
                                enter = fadeIn() + slideInVertically { it / 2 },
                                exit = fadeOut() + slideOutVertically { it / 2 }
                            ) {
                                Surface(
                                    shape = RoundedCornerShape(50),
                                    color = Color(0xFF4E8BFF).copy(alpha = 0.92f)
                                ) {
                                    Text(
                                        text = "Tap another frame to swap",
                                        color = Color.White,
                                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                                    )
                                }
                            }
                            if (swapIndex == null) {
                                StudioFloatingPill(
                                    icon = Icons.Rounded.Shuffle,
                                    label = "Shuffle order",
                                    onClick = ::shuffleOrder
                                )
                                StudioFloatingPill(
                                    icon = Icons.Rounded.Casino,
                                    label = "Surprise me",
                                    accent = Color(0xFFFFA94D),
                                    onClick = ::surpriseRemix
                                )
                            }
                        }
                    }
                }

                // Bottom Frosted Studio Control Panel
                Surface(
                    shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
                    color = Color(0xFF14151B),
                    border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.08f)),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 12.dp, bottom = 10.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        AnimatedContent(
                            targetState = activeTab,
                            transitionSpec = {
                                fadeIn(tween(180)) togetherWith fadeOut(tween(120))
                            },
                            label = "collageTabContent",
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(136.dp)
                        ) { tab ->
                            when (tab) {
                                CollageStudioTab.LAYOUT -> {
                                    Column(
                                        verticalArrangement = Arrangement.spacedBy(12.dp),
                                        modifier = Modifier.fillMaxSize()
                                    ) {
                                        LazyRow(
                                            contentPadding = PaddingValues(horizontal = 16.dp),
                                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                                        ) {
                                            items(CollageLayoutMode.entries, key = { it.name }) { mode ->
                                                val active = layout == mode
                                                Surface(
                                                    shape = RoundedCornerShape(16.dp),
                                                    color = if (active) Color(0xFF4E8BFF).copy(alpha = 0.22f)
                                                    else Color.White.copy(alpha = 0.06f),
                                                    border = BorderStroke(
                                                        width = if (active) 1.5.dp else 0.75.dp,
                                                        color = if (active) Color(0xFF4E8BFF) else Color.White.copy(alpha = 0.10f)
                                                    ),
                                                    modifier = Modifier
                                                        .oneUiClickable {
                                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                            layout = mode
                                                        }
                                                ) {
                                                    Column(
                                                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                                                        horizontalAlignment = Alignment.CenterHorizontally,
                                                        verticalArrangement = Arrangement.spacedBy(5.dp)
                                                    ) {
                                                        CollageLayoutMiniIcon(
                                                            layout = mode,
                                                            tint = if (active) Color(0xFF7FA8FF) else Color.White.copy(alpha = 0.72f)
                                                        )
                                                        Text(
                                                            text = mode.label,
                                                            color = if (active) Color.White else Color.White.copy(alpha = 0.72f),
                                                            fontSize = 11.sp,
                                                            fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal
                                                        )
                                                    }
                                                }
                                            }
                                        }

                                        LazyRow(
                                            contentPadding = PaddingValues(horizontal = 16.dp),
                                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                                        ) {
                                            items(CollageAspectRatio.entries, key = { it.name }) { ratio ->
                                                val active = aspect == ratio
                                                Surface(
                                                    shape = RoundedCornerShape(50),
                                                    color = if (active) Color.White else Color.White.copy(alpha = 0.08f),
                                                    modifier = Modifier.oneUiClickable {
                                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        aspect = ratio
                                                    }
                                                ) {
                                                    Text(
                                                        text = ratio.label,
                                                        color = if (active) Color.Black else Color.White.copy(alpha = 0.82f),
                                                        fontSize = 12.sp,
                                                        fontWeight = FontWeight.SemiBold,
                                                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }

                                CollageStudioTab.FRAME -> {
                                    Column(
                                        verticalArrangement = Arrangement.spacedBy(8.dp),
                                        modifier = Modifier.fillMaxSize()
                                    ) {
                                        LazyRow(
                                            contentPadding = PaddingValues(horizontal = 16.dp),
                                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                                        ) {
                                            items(CollageBackdropPreset.entries, key = { it.name }) { preset ->
                                                val active = backdrop == preset
                                                Column(
                                                    horizontalAlignment = Alignment.CenterHorizontally,
                                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                                    modifier = Modifier.clickable {
                                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        backdrop = preset
                                                    }
                                                ) {
                                                    Box(
                                                        modifier = Modifier
                                                            .size(34.dp)
                                                            .clip(CircleShape)
                                                            .background(
                                                                Brush.linearGradient(
                                                                    listOf(Color(preset.startArgb), Color(preset.endArgb))
                                                                )
                                                            )
                                                            .border(
                                                                width = if (active) 2.5.dp else 1.dp,
                                                                color = if (active) Color(0xFF4E8BFF) else Color.White.copy(alpha = 0.25f),
                                                                shape = CircleShape
                                                            )
                                                    )
                                                    Text(
                                                        text = preset.label,
                                                        fontSize = 10.sp,
                                                        color = if (active) Color.White else Color.White.copy(alpha = 0.62f)
                                                    )
                                                }
                                            }
                                        }

                                        Row(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(horizontal = 18.dp),
                                            horizontalArrangement = Arrangement.spacedBy(16.dp)
                                        ) {
                                            Column(modifier = Modifier.weight(1f)) {
                                                Text(
                                                    text = "Spacing",
                                                    fontSize = 11.sp,
                                                    color = Color.White.copy(alpha = 0.72f)
                                                )
                                                Slider(
                                                    value = spacingRatio,
                                                    onValueChange = { spacingRatio = it },
                                                    valueRange = 0f..0.065f,
                                                    colors = SliderDefaults.colors(
                                                        thumbColor = Color.White,
                                                        activeTrackColor = Color(0xFF4E8BFF),
                                                        inactiveTrackColor = Color.White.copy(alpha = 0.18f)
                                                    ),
                                                    modifier = Modifier.height(30.dp)
                                                )
                                            }
                                            Column(modifier = Modifier.weight(1f)) {
                                                Text(
                                                    text = "Roundness",
                                                    fontSize = 11.sp,
                                                    color = Color.White.copy(alpha = 0.72f)
                                                )
                                                Slider(
                                                    value = cornerRatio,
                                                    onValueChange = { cornerRatio = it },
                                                    valueRange = 0f..0.09f,
                                                    colors = SliderDefaults.colors(
                                                        thumbColor = Color.White,
                                                        activeTrackColor = Color(0xFF4E8BFF),
                                                        inactiveTrackColor = Color.White.copy(alpha = 0.18f)
                                                    ),
                                                    modifier = Modifier.height(30.dp)
                                                )
                                            }
                                        }
                                    }
                                }

                                CollageStudioTab.LOOK -> {
                                    Column(
                                        verticalArrangement = Arrangement.spacedBy(8.dp),
                                        modifier = Modifier.fillMaxSize()
                                    ) {
                                        LazyRow(
                                            contentPadding = PaddingValues(horizontal = 16.dp),
                                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                                        ) {
                                            items(StoryLook.entries, key = { it.name }) { preset ->
                                                val active = look == preset
                                                Surface(
                                                    shape = RoundedCornerShape(16.dp),
                                                    color = if (active) Color(preset.accentArgb).copy(alpha = 0.22f)
                                                    else Color.White.copy(alpha = 0.06f),
                                                    border = BorderStroke(
                                                        width = if (active) 1.5.dp else 0.75.dp,
                                                        color = if (active) Color(preset.accentArgb) else Color.White.copy(alpha = 0.12f)
                                                    ),
                                                    modifier = Modifier.oneUiClickable {
                                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        look = preset
                                                    }
                                                ) {
                                                    Row(
                                                        modifier = Modifier.padding(horizontal = 13.dp, vertical = 10.dp),
                                                        verticalAlignment = Alignment.CenterVertically,
                                                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                                                    ) {
                                                        Box(
                                                            modifier = Modifier
                                                                .size(10.dp)
                                                                .clip(CircleShape)
                                                                .background(Color(preset.accentArgb))
                                                        )
                                                        Column {
                                                            Text(
                                                                text = preset.label,
                                                                color = Color.White,
                                                                fontSize = 12.sp,
                                                                fontWeight = FontWeight.SemiBold
                                                            )
                                                            Text(
                                                                text = preset.tagline,
                                                                color = Color.White.copy(alpha = 0.6f),
                                                                fontSize = 10.sp
                                                            )
                                                        }
                                                    }
                                                }
                                            }
                                        }

                                        if (look != StoryLook.NATURAL) {
                                            Row(
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .padding(horizontal = 18.dp),
                                                verticalAlignment = Alignment.CenterVertically,
                                                horizontalArrangement = Arrangement.spacedBy(10.dp)
                                            ) {
                                                Text(
                                                    text = "Intensity ${(lookIntensity * 100).toInt()}%",
                                                    fontSize = 11.5.sp,
                                                    color = Color.White.copy(alpha = 0.75f),
                                                    modifier = Modifier.width(86.dp)
                                                )
                                                Slider(
                                                    value = lookIntensity,
                                                    onValueChange = { lookIntensity = it },
                                                    valueRange = 0.15f..1f,
                                                    colors = SliderDefaults.colors(
                                                        thumbColor = Color.White,
                                                        activeTrackColor = Color(look.accentArgb),
                                                        inactiveTrackColor = Color.White.copy(alpha = 0.18f)
                                                    ),
                                                    modifier = Modifier.weight(1f)
                                                )
                                            }
                                        }
                                    }
                                }

                                CollageStudioTab.CAPTION -> {
                                    Column(
                                        verticalArrangement = Arrangement.spacedBy(8.dp),
                                        modifier = Modifier
                                            .fillMaxSize()
                                            .padding(horizontal = 16.dp)
                                    ) {
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.SpaceBetween
                                        ) {
                                            Row(
                                                verticalAlignment = Alignment.CenterVertically,
                                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                                            ) {
                                                Text(
                                                    text = "Postcard Stamp",
                                                    color = Color.White,
                                                    style = MaterialTheme.typography.labelLarge
                                                )
                                                Switch(
                                                    checked = showCaption,
                                                    onCheckedChange = { showCaption = it }
                                                )
                                            }
                                            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                                CollageCaptionFont.entries.forEach { font ->
                                                    val active = captionFont == font
                                                    Surface(
                                                        shape = RoundedCornerShape(50),
                                                        color = if (active) Color(0xFF4E8BFF) else Color.White.copy(alpha = 0.09f),
                                                        modifier = Modifier.clickable { captionFont = font }
                                                    ) {
                                                        Text(
                                                            text = font.label,
                                                            color = Color.White,
                                                            fontSize = 11.sp,
                                                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                                                        )
                                                    }
                                                }
                                            }
                                        }

                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                                        ) {
                                            OutlinedTextField(
                                                value = captionTitle,
                                                onValueChange = { captionTitle = it.take(32) },
                                                enabled = showCaption,
                                                placeholder = { Text("Title (e.g. Weekend)", fontSize = 12.sp) },
                                                singleLine = true,
                                                shape = RoundedCornerShape(14.dp),
                                                colors = OutlinedTextFieldDefaults.colors(
                                                    focusedTextColor = Color.White,
                                                    unfocusedTextColor = Color.White,
                                                    focusedBorderColor = Color(0xFF4E8BFF),
                                                    unfocusedBorderColor = Color.White.copy(alpha = 0.22f)
                                                ),
                                                modifier = Modifier.weight(1f)
                                            )
                                            OutlinedTextField(
                                                value = captionSubtitle,
                                                onValueChange = { captionSubtitle = it.take(36) },
                                                enabled = showCaption,
                                                placeholder = { Text("Date · Place", fontSize = 12.sp) },
                                                singleLine = true,
                                                shape = RoundedCornerShape(14.dp),
                                                colors = OutlinedTextFieldDefaults.colors(
                                                    focusedTextColor = Color.White,
                                                    unfocusedTextColor = Color.White,
                                                    focusedBorderColor = Color(0xFF4E8BFF),
                                                    unfocusedBorderColor = Color.White.copy(alpha = 0.22f)
                                                ),
                                                modifier = Modifier.weight(1f)
                                            )
                                        }
                                    }
                                }
                            }
                        }

                        // Bottom Studio Tab Dock
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 14.dp),
                            horizontalArrangement = Arrangement.SpaceEvenly
                        ) {
                            CollageStudioTab.entries.forEach { tab ->
                                val active = activeTab == tab
                                val tint by animateColorAsState(
                                    targetValue = if (active) Color(0xFF4E8BFF) else Color.White.copy(alpha = 0.56f),
                                    animationSpec = tween(180),
                                    label = "studioTabTint"
                                )
                                Column(
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.spacedBy(3.dp),
                                    modifier = Modifier
                                        .weight(1f)
                                        .clip(RoundedCornerShape(14.dp))
                                        .clickable { activeTab = tab }
                                        .padding(vertical = 6.dp)
                                ) {
                                    Icon(
                                        imageVector = tab.icon,
                                        contentDescription = tab.label,
                                        tint = tint,
                                        modifier = Modifier.size(20.dp)
                                    )
                                    Text(
                                        text = tab.label,
                                        fontSize = 11.sp,
                                        fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                                        color = tint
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

    if (showPhotoPicker) {
        StoryPhotoPickerDialog(
            title = "Select collage photos",
            allPhotos = allPhotos,
            dayBuckets = dayBuckets,
            trips = trips,
            initialSelected = items,
            minSelection = 2,
            maxSelection = 9,
            isUnmeteredWifi = isUnmeteredWifi,
            onConfirm = { picked, suggestedTitle ->
                items = picked.distinctBy { it.id }.take(9)
                if (!suggestedTitle.isNullOrBlank()) {
                    captionTitle = suggestedTitle
                    captionSubtitle = "${items.size} MOMENTS"
                }
                swapIndex = null
                showPhotoPicker = false
            },
            onDismiss = {
                showPhotoPicker = false
                if (items.size < 2) dismissSmooth()
            }
        )
    }
}

@Composable
private fun StudioFloatingPill(
    icon: ImageVector,
    label: String,
    accent: Color = Color.White,
    onClick: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(50),
        color = Color(0xFF1A1B22).copy(alpha = 0.88f),
        border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.14f)),
        modifier = Modifier.oneUiClickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = accent,
                modifier = Modifier.size(14.dp)
            )
            Text(
                text = label,
                color = Color.White,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Medium
            )
        }
    }
}
