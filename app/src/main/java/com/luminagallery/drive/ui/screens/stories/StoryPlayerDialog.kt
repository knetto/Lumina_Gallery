package com.luminagallery.drive.ui.screens.stories

import androidx.activity.BackEventCompat
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.BorderStroke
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
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesomeMosaic
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ColorLens
import androidx.compose.material.icons.rounded.LocationOn
import androidx.compose.material.icons.rounded.PhotoFilter
import androidx.compose.material.icons.rounded.Speed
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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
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
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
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
import com.luminagallery.drive.data.repository.StoryCurator
import com.luminagallery.drive.domain.model.GalleryStory
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.StoryLook
import com.luminagallery.drive.ui.components.AnimatedFavoriteIcon
import com.luminagallery.drive.ui.components.AnimatedPlayPauseIcon
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.SYSTEM_EDGE_BACK_GUARD_DP
import com.luminagallery.drive.ui.components.isInSystemEdgeBackZone
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.abs
import kotlin.math.max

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
            chromeAlpha = (fromChromeAlpha * ((openness - 0.65f) / 0.35f).coerceIn(0f, 1f)).coerceIn(0f, 1f)
            backdropAlpha = (fromBackdropAlpha * openness).coerceIn(0f, 1f)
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

private enum class StoryPace(val label: String, val slideDurationMs: Long) {
    CLASSIC("Classic", 3900L),
    UPBEAT("Upbeat", 2300L),
    CHILL("Chill", 5200L)
}

/**
 * Full-screen Cinematic Memory Reel Player:
 *  - Pixel-exact HyperOS rect-to-rect card morph open/close & predictive back
 *  - Dynamic multi-choreography Ken Burns motion (zoom in, zoom out, pan L/R, float drift)
 *  - Animated Editorial Title Card overlay on slide 0
 *  - Live Look / Mood color-grade switcher & playback pacing control (Chill / Classic / Upbeat)
 *  - Direct 1-tap handoff to Collage Studio, Magic Edit Studio, or full-screen Photo Viewer!
 */
@Composable
fun StorySlideshowDialog(
    story: GalleryStory,
    isUnmeteredWifi: Boolean,
    originBoundsInScreen: Rect? = null,
    originCornerRadius: Dp = 24.dp,
    onToggleFavorite: (() -> Unit)? = null,
    onOpenItem: ((MediaItem) -> Unit)? = null,
    onMakeCollage: ((GalleryStory) -> Unit)? = null,
    onStyleItem: ((MediaItem, StoryLook) -> Unit)? = null,
    onDismiss: () -> Unit
) {
    val slides = remember(story.id, story.items) {
        story.items.filter { StoryCurator.isDisplayableStoryPhoto(it) }.ifEmpty { story.items }
    }
    if (slides.isEmpty()) {
        LaunchedEffect(story.id) { onDismiss() }
        return
    }

    var currentIndex by remember(story.id) { mutableIntStateOf(0) }
    var isPaused by remember(story.id) { mutableStateOf(false) }
    var isHoldingPause by remember(story.id) { mutableStateOf(false) }
    var slideProgress by remember(story.id) { mutableFloatStateOf(0f) }
    var activeLook by remember(story.id) { mutableStateOf(story.defaultLook) }
    var showLookPicker by remember(story.id) { mutableStateOf(false) }
    var activePace by remember(story.id) { mutableStateOf(StoryPace.CLASSIC) }
    var showIntroTitle by remember(story.id) { mutableStateOf(true) }

    val safeIndex = currentIndex.coerceIn(0, slides.lastIndex)
    val activeItem = slides[safeIndex]
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val originCornerPx = remember(density, originCornerRadius) { with(density) { originCornerRadius.toPx() } }
    val dragCornerMaxPx = remember(density) { with(density) { 26.dp.toPx() } }

    val openMorphAnim = remember(story.id) { Animatable(0f) }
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
    var dialogOriginInScreen by remember(story.id) { mutableStateOf(Offset.Zero) }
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

    LaunchedEffect(story.id) {
        showIntroTitle = true
        delay(2350L)
        showIntroTitle = false
    }

    LaunchedEffect(currentIndex) {
        if (currentIndex > 0) showIntroTitle = false
    }

    LaunchedEffect(currentIndex, isPaused, isHoldingPause, isDismissing, isPredictiveBackActive, activePace) {
        if (isPaused || isHoldingPause || isDismissing || isPredictiveBackActive) return@LaunchedEffect
        val steps = 90
        val stepDelayMs = (activePace.slideDurationMs / steps).coerceAtLeast(20L)
        val startStep = (slideProgress * steps).toInt()
        for (step in startStep..steps) {
            slideProgress = step / steps.toFloat()
            delay(stepDelayMs)
        }
        if (currentIndex < slides.lastIndex) {
            currentIndex++
            slideProgress = 0f
        } else {
            dismissSmooth()
        }
    }

    val liveColorFilter = rememberStoryColorFilter(activeLook, 0.88f)
    val accentColor = Color(if (activeLook == StoryLook.NATURAL) story.accentColorArgb else activeLook.accentArgb)

    Dialog(
        onDismissRequest = { dismissSmooth() },
        properties = DialogProperties(
            usePlatformDefaultWidth = false,
            decorFitsSystemWindows = false,
            dismissOnBackPress = true,
            dismissOnClickOutside = false
        )
    ) {
        val dialogView = LocalView.current
        SideEffect {
            (dialogView.parent as? DialogWindowProvider)?.window?.setDimAmount(0f)
        }
        BackHandler(enabled = !isDismissing) {
            dismissSmooth()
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
                                if (showLookPicker) {
                                    showLookPicker = false
                                    return@detectTapGestures
                                }
                                if (tapOffset.x < size.width * 0.30f) {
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
                                    launch { dismissDragX.animateTo(0f, OneUiMotion.fluidSpring()) }
                                    dismissDragY.animateTo(0f, OneUiMotion.fluidSpring())
                                }
                            },
                            onDragEnd = {
                                isHoldingPause = false
                                if (dismissDragY.value > 150f) {
                                    dismissSmooth()
                                } else {
                                    scope.launch {
                                        launch { dismissDragX.animateTo(0f, OneUiMotion.fluidSpring()) }
                                        dismissDragY.animateTo(0f, OneUiMotion.fluidSpring())
                                    }
                                }
                            }
                        )
                    }
                    .pointerInput(slides.size) {
                        val edgeGuardPx = SYSTEM_EDGE_BACK_GUARD_DP.dp.toPx()
                        var dragAccum = 0f
                        var ignoreEdgeDrag = false
                        detectHorizontalDragGestures(
                            onDragStart = { startOffset ->
                                dragAccum = 0f
                                ignoreEdgeDrag = isInSystemEdgeBackZone(
                                    touchX = startOffset.x,
                                    viewportWidthPx = size.width.toFloat(),
                                    edgeWidthPx = edgeGuardPx
                                )
                                if (!ignoreEdgeDrag) {
                                    isHoldingPause = true
                                }
                            },
                            onHorizontalDrag = { _, dragAmount ->
                                if (!ignoreEdgeDrag) dragAccum += dragAmount
                            },
                            onDragCancel = {
                                ignoreEdgeDrag = false
                                isHoldingPause = false
                            },
                            onDragEnd = {
                                val wasIgnored = ignoreEdgeDrag
                                ignoreEdgeDrag = false
                                isHoldingPause = false
                                if (wasIgnored || isDismissing) return@detectHorizontalDragGestures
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
                // Multi-choreography Ken Burns Crossfade
                Crossfade(
                    targetState = safeIndex to activeItem,
                    animationSpec = tween(durationMillis = 620),
                    label = "storySlideCrossfade"
                ) { (idx, activeSlide) ->
                    val motionProgress = remember(activeSlide.id, idx) { Animatable(0f) }
                    LaunchedEffect(activeSlide.id, idx, isPaused, isHoldingPause, activePace) {
                        if (!isPaused && !isHoldingPause) {
                            val remaining = (1f - motionProgress.value).coerceIn(0f, 1f)
                            motionProgress.animateTo(
                                targetValue = 1f,
                                animationSpec = tween(
                                    durationMillis = (remaining * activePace.slideDurationMs * 1.12f)
                                        .toInt()
                                        .coerceAtLeast(150),
                                    easing = LinearEasing
                                )
                            )
                        }
                    }

                    val p = motionProgress.value
                    val (kbScale, kbTxFrac, kbTyFrac) = when (idx % 5) {
                        0 -> Triple(1.01f + 0.11f * p, -0.015f * p, -0.01f * p)          // Zoom-in + drift
                        1 -> Triple(1.12f - 0.10f * p, 0.018f * (1f - p), 0.01f * p)     // Zoom-out reveal
                        2 -> Triple(1.10f, -0.032f + 0.064f * p, 0f)                     // Smooth pan right
                        3 -> Triple(1.10f, 0.032f - 0.064f * p, 0f)                      // Smooth pan left
                        else -> Triple(1.02f + 0.09f * p, 0f, 0.022f - 0.044f * p)       // Vertical rise
                    }

                    Box(modifier = Modifier.fillMaxSize()) {
                        StoryPhotoImage(
                            item = activeSlide,
                            isUnmeteredWifi = isUnmeteredWifi,
                            colorFilter = liveColorFilter,
                            requestedMaxPx = 1080,
                            fallbackItems = remember(slides, activeSlide.id) {
                                slides.filterNot { it.id == activeSlide.id }.take(4)
                            },
                            modifier = Modifier
                                .fillMaxSize()
                                .graphicsLayer {
                                    scaleX = kbScale
                                    scaleY = kbScale
                                    translationX = size.width * kbTxFrac
                                    translationY = size.height * kbTyFrac
                                }
                        )

                        // Subtle cinematic mood vignette
                        if (activeLook != StoryLook.NATURAL) {
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .background(
                                        Brush.radialGradient(
                                            colors = listOf(Color.Transparent, Color.Black.copy(alpha = 0.34f))
                                        )
                                    )
                            )
                        }

                        if (activeSlide.isVideo) {
                            Surface(
                                shape = RoundedCornerShape(50),
                                color = Color.Black.copy(alpha = 0.64f),
                                border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.25f)),
                                modifier = Modifier
                                    .align(Alignment.Center)
                                    .graphicsLayer { alpha = morphTransform.chromeAlpha }
                                    .then(
                                        if (onOpenItem != null) {
                                            Modifier.oneUiClickable {
                                                isPaused = true
                                                onDismiss()
                                                onOpenItem(activeSlide)
                                            }
                                        } else Modifier
                                    )
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 18.dp, vertical = 11.dp),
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

                // Opening Editorial Title Card Overlay on Slide 0
                AnimatedVisibility(
                    visible = showIntroTitle && safeIndex == 0 && morphTransform.chromeAlpha > 0.6f,
                    enter = fadeIn(tween(420)) + slideInVertically(tween(480, easing = OneUiMotion.FluidEasing)) { it / 5 },
                    exit = fadeOut(tween(520)) + slideOutVertically(tween(480)) { -it / 8 },
                    modifier = Modifier
                        .align(Alignment.Center)
                        .padding(horizontal = 28.dp)
                ) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        story.badgeLabel?.let { badge ->
                            Surface(
                                shape = RoundedCornerShape(50),
                                color = Color.Black.copy(alpha = 0.45f),
                                border = BorderStroke(0.75.dp, accentColor.copy(alpha = 0.7f))
                            ) {
                                Text(
                                    text = badge,
                                    color = accentColor,
                                    fontSize = 10.5.sp,
                                    fontWeight = FontWeight.Bold,
                                    letterSpacing = 1.6.sp,
                                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 5.dp)
                                )
                            }
                        }
                        Text(
                            text = story.title,
                            fontFamily = FontFamily.Serif,
                            fontSize = 32.sp,
                            lineHeight = 38.sp,
                            fontWeight = FontWeight.Medium,
                            color = Color.White,
                            textAlign = TextAlign.Center
                        )
                        Text(
                            text = story.dateRangeLabel,
                            style = MaterialTheme.typography.bodyMedium,
                            color = Color.White.copy(alpha = 0.88f),
                            textAlign = TextAlign.Center
                        )
                    }
                }

                // Top progress bar(s) + Header
                Column(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .fillMaxWidth()
                        .graphicsLayer { alpha = morphTransform.chromeAlpha }
                        .background(
                            Brush.verticalGradient(
                                colors = listOf(Color.Black.copy(alpha = 0.76f), Color.Transparent)
                            )
                        )
                        .statusBarsPadding()
                        .padding(horizontal = 14.dp, vertical = 12.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    if (slides.size <= 24) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(3.5.dp)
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
                                        .height(2.6.dp)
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
                                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = Color.White,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                Text(
                                    text = activeItem.fullDateLabel,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = Color.White.copy(alpha = 0.78f)
                                )
                                story.locationLabel?.let { loc ->
                                    Icon(
                                        imageVector = Icons.Rounded.LocationOn,
                                        contentDescription = null,
                                        tint = accentColor,
                                        modifier = Modifier.size(12.dp)
                                    )
                                    Text(
                                        text = loc,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = Color.White.copy(alpha = 0.84f),
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        }
                        IconButton(onClick = { isPaused = !isPaused }) {
                            AnimatedPlayPauseIcon(
                                isPlaying = !isPaused,
                                tint = Color.White
                            )
                        }
                        if (onToggleFavorite != null) {
                            IconButton(onClick = onToggleFavorite) {
                                AnimatedFavoriteIcon(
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

                // Bottom Interactive Controls + Live Look Switcher
                Column(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .graphicsLayer { alpha = morphTransform.chromeAlpha }
                        .background(
                            Brush.verticalGradient(
                                colors = listOf(Color.Transparent, Color.Black.copy(alpha = 0.84f))
                            )
                        )
                        .navigationBarsPadding()
                        .padding(bottom = 18.dp, top = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    AnimatedVisibility(
                        visible = showLookPicker,
                        enter = fadeIn(tween(180)) + slideInVertically { it / 2 },
                        exit = fadeOut(tween(140)) + slideOutVertically { it / 2 }
                    ) {
                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 16.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            items(StoryLook.entries, key = { it.name }) { preset ->
                                val active = activeLook == preset
                                Surface(
                                    shape = RoundedCornerShape(50),
                                    color = if (active) Color(preset.accentArgb) else Color.Black.copy(alpha = 0.56f),
                                    border = BorderStroke(
                                        0.75.dp,
                                        if (active) Color.White else Color.White.copy(alpha = 0.22f)
                                    ),
                                    modifier = Modifier.oneUiClickable { activeLook = preset }
                                ) {
                                    Text(
                                        text = preset.label,
                                        color = if (active) Color.Black else Color.White,
                                        fontSize = 11.5.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                                    )
                                }
                            }
                        }
                    }

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = "${safeIndex + 1} / ${slides.size}",
                            style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                            color = Color.White.copy(alpha = 0.86f)
                        )

                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            // Live Look Toggle
                            StoryPlayerGlassChip(
                                icon = Icons.Rounded.ColorLens,
                                label = if (activeLook == StoryLook.NATURAL) "Look" else activeLook.label,
                                active = showLookPicker || activeLook != StoryLook.NATURAL,
                                accentColor = accentColor,
                                onClick = { showLookPicker = !showLookPicker }
                            )

                            // Playback Speed Toggle
                            StoryPlayerGlassChip(
                                icon = Icons.Rounded.Speed,
                                label = activePace.label,
                                active = activePace != StoryPace.CLASSIC,
                                accentColor = accentColor,
                                onClick = {
                                    val entries = StoryPace.entries
                                    activePace = entries[(activePace.ordinal + 1) % entries.size]
                                }
                            )

                            // Make Collage from this Story
                            if (onMakeCollage != null && slides.count { !it.isVideo } >= 2) {
                                StoryPlayerGlassChip(
                                    icon = Icons.Rounded.AutoAwesomeMosaic,
                                    label = "Collage",
                                    active = false,
                                    accentColor = accentColor,
                                    onClick = {
                                        isPaused = true
                                        onDismiss()
                                        onMakeCollage(story)
                                    }
                                )
                            }

                            // Style current photo in Magic Edit Studio
                            if (onStyleItem != null && !activeItem.isVideo) {
                                Surface(
                                    shape = CircleShape,
                                    color = Color.White.copy(alpha = 0.16f),
                                    border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.22f)),
                                    modifier = Modifier
                                        .size(34.dp)
                                        .oneUiClickable {
                                            isPaused = true
                                            onDismiss()
                                            onStyleItem(activeItem, activeLook)
                                        }
                                ) {
                                    Box(contentAlignment = Alignment.Center) {
                                        Icon(
                                            imageVector = Icons.Rounded.PhotoFilter,
                                            contentDescription = "Style photo",
                                            tint = Color.White,
                                            modifier = Modifier.size(17.dp)
                                        )
                                    }
                                }
                            }

                            if (onOpenItem != null) {
                                Surface(
                                    shape = RoundedCornerShape(50),
                                    color = Color.White.copy(alpha = 0.20f),
                                    modifier = Modifier.oneUiClickable {
                                        onDismiss()
                                        onOpenItem(activeItem)
                                    }
                                ) {
                                    Text(
                                        text = "Open",
                                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                        color = Color.White,
                                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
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

@Composable
private fun StoryPlayerGlassChip(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    active: Boolean,
    accentColor: Color,
    onClick: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(50),
        color = if (active) accentColor.copy(alpha = 0.28f) else Color.White.copy(alpha = 0.14f),
        border = BorderStroke(
            0.75.dp,
            if (active) accentColor.copy(alpha = 0.85f) else Color.White.copy(alpha = 0.22f)
        ),
        modifier = Modifier.oneUiClickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = if (active) accentColor else Color.White,
                modifier = Modifier.size(14.dp)
            )
            Text(
                text = label,
                color = Color.White,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1
            )
        }
    }
}
