package com.luminagallery.drive.ui.screens.viewer

import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.media.MediaScannerConnection
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.LinearOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.awaitTouchSlopOrCancellation
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.drag
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Redo
import androidx.compose.material.icons.automirrored.rounded.Undo
import androidx.compose.material.icons.rounded.Brush
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.GridOn
import androidx.compose.material.icons.rounded.Photo
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Paint
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.data.repository.ai.AiCreativeBitmapRenderer
import com.luminagallery.drive.data.repository.ai.LiftedSubjectCutout
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.StickerBorderStyle
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

internal data class SubjectLiftRequest(
    val item: MediaItem,
    val tapNormX: Float?,
    val tapNormY: Float?,
    val requestId: Long = System.nanoTime()
)

/**
 * Pure-Kotlin geometry & interaction math for the in-place Lift Subject / Cutout Studio overlay
 * (100% deterministic & JVM unit-testable).
 */
internal object SubjectLiftOverlayGeometry {

    fun computeAlignedImageRect(
        imageRect: Rect,
        sourceAspectRatio: Float,
        viewportWidthPx: Float,
        viewportHeightPx: Float
    ): Rect {
        if (!sourceAspectRatio.isFinite() || sourceAspectRatio <= 0.05f ||
            viewportWidthPx <= 1f || viewportHeightPx <= 1f
        ) {
            return imageRect
        }
        val currentAspect = if (imageRect.height > 1f) imageRect.width / imageRect.height else 0f
        if (currentAspect > 0.05f &&
            kotlin.math.abs(currentAspect - sourceAspectRatio) / sourceAspectRatio <= 0.03f
        ) {
            return imageRect
        }
        val areaAspect = viewportWidthPx / viewportHeightPx
        val fittedW: Float
        val fittedH: Float
        if (sourceAspectRatio > areaAspect) {
            fittedW = viewportWidthPx
            fittedH = viewportWidthPx / sourceAspectRatio
        } else {
            fittedH = viewportHeightPx
            fittedW = viewportHeightPx * sourceAspectRatio
        }
        val left = (viewportWidthPx - fittedW) * 0.5f
        val top = (viewportHeightPx - fittedH) * 0.5f
        return Rect(left, top, left + fittedW, top + fittedH)
    }

    fun computeLiftScale(cropBox: PersonMemoryEngine.FaceBox): Float {
        val maxSpan = maxOf(cropBox.width, cropBox.height).coerceIn(0.05f, 1f)
        val t = ((maxSpan - 0.22f) / 0.65f).coerceIn(0f, 1f)
        return 1.095f - t * (1.095f - 1.032f)
    }

    fun computeActionBarOffset(
        cutoutRect: Rect,
        pillWidthPx: Float,
        pillHeightPx: Float,
        viewportWidthPx: Float,
        viewportHeightPx: Float,
        topSafePx: Float,
        bottomSafePx: Float,
        gapPx: Float,
        sideMarginPx: Float
    ): Offset {
        val maxX = (viewportWidthPx - pillWidthPx - sideMarginPx).coerceAtLeast(sideMarginPx)
        val targetX = (cutoutRect.center.x - pillWidthPx * 0.5f).coerceIn(sideMarginPx, maxX)

        val aboveY = cutoutRect.top - pillHeightPx - gapPx
        val belowY = cutoutRect.bottom + gapPx
        val maxSafeY = (bottomSafePx - pillHeightPx).coerceAtLeast(topSafePx)
        val targetY = when {
            aboveY >= topSafePx -> aboveY
            belowY <= maxSafeY -> belowY
            else -> (maxSafeY - gapPx * 0.35f).coerceIn(topSafePx, maxSafeY)
        }
        return Offset(targetX, targetY)
    }

    internal enum class LiftLongPressAction {
        COMBINE_INTO_ACTIVE,
        REFINE_IN_MODE,
        LIFT_NEW_SUBJECT,
        IGNORE
    }

    fun resolveLongPressAction(
        hasActiveCutout: Boolean,
        canRefineActiveCutout: Boolean,
        isRefineMode: Boolean,
        isBusy: Boolean,
        isTapOnAlreadySelectedPixel: Boolean
    ): LiftLongPressAction {
        if (isBusy) return LiftLongPressAction.IGNORE
        if (isRefineMode) {
            return if (hasActiveCutout && canRefineActiveCutout) {
                LiftLongPressAction.REFINE_IN_MODE
            } else {
                LiftLongPressAction.IGNORE
            }
        }
        if (hasActiveCutout && canRefineActiveCutout) {
            return if (isTapOnAlreadySelectedPixel) {
                LiftLongPressAction.IGNORE
            } else {
                LiftLongPressAction.COMBINE_INTO_ACTIVE
            }
        }
        return LiftLongPressAction.LIFT_NEW_SUBJECT
    }

    /**
     * Prevents accidental loss of manual/smart refinements when tapping empty background:
     * tapping the backdrop dismisses only when the user hasn't edited the cutout and isn't
     * currently in Refine mode.
     */
    fun shouldDismissOnBackdropTap(hasEdits: Boolean, isRefineActive: Boolean): Boolean =
        !hasEdits && !isRefineActive

    /** Normalized brush radius (`S / M / L / XL`) relative to the shorter photo dimension. */
    fun brushRadiusNormForSizeIndex(sizeIndex: Int): Float = when (sizeIndex.coerceIn(0, 3)) {
        0 -> 0.018f
        1 -> 0.032f
        2 -> 0.052f
        else -> 0.080f
    }

    /** Maps a continuous slider fraction `[0f..1f]` to a normalized brush radius. */
    fun brushRadiusNormForFraction(fraction: Float): Float {
        val t = fraction.coerceIn(0f, 1f)
        return 0.014f + t * (0.085f - 0.014f)
    }

    /** Translates a photo-local rect into full-screen overlay coordinates. */
    fun translateRectByOffset(rect: Rect, offset: Offset): Rect =
        rect.translate(offset.x, offset.y)
}

/**
 * In-place **Cutout & Sticker Studio** overlay:
 *  - Keeps the lifted object floating in place with iridescent shine sweep & 3D silhouette shadow,
 *    with a quick-toggle darkroom checkerboard & hold-to-compare Original capsule.
 *  - Uses a clean **Darkroom Top Bar** (`Close`, contextual `Undo | Redo`, `[Grid | Original]`,
 *    and WCAG high-contrast `Save`) paired with an edge-to-edge **Anchored Bottom Studio Sheet**
 *    flush to the gesture safe area.
 *  - Main Studio surfaces live visual sticker style thumbnails alongside primary `Copy`, `Share`,
 *    and `Refine` actions; focused Refine mode swaps cleanly to `+ Add / − Erase`, `Brush / AI Tap`,
 *    a continuous brush size slider with live canvas preview, and `Done`.
 */
@Composable
internal fun ViewerSubjectLiftOverlay(
    request: SubjectLiftRequest,
    imageRect: Rect,
    viewportWidthPx: Float,
    viewportHeightPx: Float,
    photoViewportOrigin: Offset = Offset.Zero,
    onLiftAtNewPoint: (normX: Float, normY: Float) -> Unit,
    onCompletedMessage: (String) -> Unit,
    onDismiss: () -> Unit
) {
    val context = LocalContext.current
    val container = LocalAppContainer.current
    val haptic = LocalHapticFeedback.current
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()
    val accentColor = MaterialTheme.colorScheme.primary
    val onAccentColor = MaterialTheme.colorScheme.onPrimary

    var cutout by remember(request.requestId) { mutableStateOf<LiftedSubjectCutout?>(null) }
    var undoStack by remember(request.requestId) { mutableStateOf<List<LiftedSubjectCutout>>(emptyList()) }
    var redoStack by remember(request.requestId) { mutableStateOf<List<LiftedSubjectCutout>>(emptyList()) }

    var isRefineMode by remember(request.requestId) { mutableStateOf(false) }
    var useStickerOutline by remember(request.requestId) { mutableStateOf(false) }
    var stickerStyle by remember(request.requestId) { mutableStateOf(StickerBorderStyle.CLASSIC_WHITE) }
    var showCheckerboardBg by remember(request.requestId) { mutableStateOf(false) }

    var refineIsAdd by remember(request.requestId) { mutableStateOf(true) }
    var refineIsBrush by remember(request.requestId) { mutableStateOf(true) }
    var brushSizeFraction by remember(request.requestId) { mutableFloatStateOf(0.28f) }
    var isAdjustingBrushSize by remember(request.requestId) { mutableStateOf(false) }
    var activeBrushStrokeScreen by remember(request.requestId) { mutableStateOf<List<Offset>>(emptyList()) }
    var activeBrushCursorScreen by remember(request.requestId) { mutableStateOf<Offset?>(null) }

    var isComparingOriginal by remember(request.requestId) { mutableStateOf(false) }
    var isRefiningTap by remember(request.requestId) { mutableStateOf(false) }
    var refineTapIsAdd by remember(request.requestId) { mutableStateOf(true) }
    var refineTapScreen by remember(request.requestId) { mutableStateOf<Offset?>(null) }
    var isDismissing by remember(request.requestId) { mutableStateOf(false) }
    var isActionBusy by remember(request.requestId) { mutableStateOf(false) }
    var isDraggingCutout by remember(request.requestId) { mutableStateOf(false) }

    val bgScrimAnim = remember { Animatable(0f) }
    val liftScaleAnim = remember(request.requestId) { Animatable(1f) }
    val liftElevationAnim = remember(request.requestId) { Animatable(0f) }
    val shineSweepAnim = remember(request.requestId) { Animatable(0f) }
    val actionBarAnim = remember(request.requestId) { Animatable(0f) }
    val stickerBlendAnim = remember(request.requestId) { Animatable(0f) }
    val dragOffsetX = remember(request.requestId) { Animatable(0f) }
    val dragOffsetY = remember(request.requestId) { Animatable(0f) }

    val infiniteTransition = rememberInfiniteTransition(label = "samsungLiftShimmer")
    val scanRipplePhase by infiniteTransition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 760, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "scanRipple"
    )
    val idleRimPhase by infiniteTransition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 2600, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "idleRimShimmer"
    )

    fun dismissAnimated() {
        if (isDismissing) return
        isDismissing = true
        scope.launch {
            val active = cutout
            if (active != null) {
                launch { actionBarAnim.animateTo(0f, tween(140, easing = FastOutSlowInEasing)) }
                launch { dragOffsetX.animateTo(0f, tween(180, easing = FastOutSlowInEasing)) }
                launch { dragOffsetY.animateTo(0f, tween(180, easing = FastOutSlowInEasing)) }
                launch { liftScaleAnim.animateTo(1f, tween(210, easing = FastOutSlowInEasing)) }
                launch { liftElevationAnim.animateTo(0f, tween(210, easing = FastOutSlowInEasing)) }
                bgScrimAnim.animateTo(0f, tween(220, easing = FastOutSlowInEasing))
            } else {
                bgScrimAnim.animateTo(0f, tween(120, easing = FastOutSlowInEasing))
            }
            onDismiss()
        }
    }

    BackHandler(enabled = true) {
        if (isRefineMode) {
            isRefineMode = false
        } else {
            dismissAnimated()
        }
    }

    LaunchedEffect(useStickerOutline, request.requestId) {
        stickerBlendAnim.animateTo(
            targetValue = if (useStickerOutline) 1f else 0f,
            animationSpec = tween(durationMillis = 200, easing = FastOutSlowInEasing)
        )
    }

    LaunchedEffect(request.requestId) {
        if (bgScrimAnim.value < 0.10f) {
            launch { bgScrimAnim.animateTo(0.10f, tween(160)) }
        }
        val result = container.smartRecognitionManager.liftSubjectAtPoint(
            item = request.item,
            tapNormX = request.tapNormX,
            tapNormY = request.tapNormY
        )
        if (isDismissing) return@LaunchedEffect
        if (result == null) {
            onCompletedMessage("Couldn't find an object there — hold directly on a subject")
            bgScrimAnim.animateTo(0f, tween(130))
            onDismiss()
            return@LaunchedEffect
        }

        cutout = result
        haptic.performHapticFeedback(HapticFeedbackType.LongPress)

        val targetScale = SubjectLiftOverlayGeometry.computeLiftScale(result.cropBox)
        launch {
            bgScrimAnim.animateTo(0.56f, tween(300, easing = FastOutSlowInEasing))
        }
        launch {
            shineSweepAnim.snapTo(0f)
            shineSweepAnim.animateTo(1f, tween(680, easing = LinearOutSlowInEasing))
        }
        launch {
            liftElevationAnim.animateTo(1f, tween(340, easing = FastOutSlowInEasing))
        }
        launch {
            liftScaleAnim.animateTo(
                targetValue = targetScale,
                animationSpec = spring(
                    dampingRatio = 0.58f,
                    stiffness = 280f
                )
            )
        }
        launch {
            delay(110L)
            if (!isDismissing) {
                actionBarAnim.animateTo(
                    targetValue = 1f,
                    animationSpec = spring(
                        dampingRatio = 0.82f,
                        stiffness = 420f
                    )
                )
            }
        }
    }

    val activeCutout = cutout
    var styledStickerCache by remember(activeCutout) {
        mutableStateOf<Map<StickerBorderStyle, Bitmap>>(emptyMap())
    }
    var previewCleanBitmap by remember(activeCutout) { mutableStateOf<Bitmap?>(null) }
    var styleThumbnails by remember(activeCutout) {
        mutableStateOf<Map<StickerBorderStyle, Bitmap>>(emptyMap())
    }
    LaunchedEffect(activeCutout) {
        val cur = activeCutout ?: return@LaunchedEffect
        val rendered = withContext(Dispatchers.Default) {
            val clean = cur.cleanBitmap
            if (clean.isRecycled || clean.width <= 0 || clean.height <= 0) return@withContext null
            val maxSide = max(clean.width, clean.height).coerceAtLeast(1)
            val thumbMax = 96
            val scale = thumbMax.toFloat() / maxSide.toFloat()
            val tw = (clean.width * scale).roundToInt().coerceIn(8, thumbMax)
            val th = (clean.height * scale).roundToInt().coerceIn(8, thumbMax)
            val smallClean = if (maxSide > thumbMax) {
                Bitmap.createScaledBitmap(clean, tw, th, true)
            } else {
                clean.copy(Bitmap.Config.ARGB_8888, false)
            }
            val scaledRadius = (cur.baseOutlineRadiusPx.toFloat() * scale).roundToInt().coerceAtLeast(3)
            val map = buildMap<StickerBorderStyle, Bitmap> {
                for (style in StickerBorderStyle.entries) {
                    val bmp = AiCreativeBitmapRenderer.renderStyledStickerBitmap(
                        cleanBitmap = smallClean,
                        baseOutlineRadiusPx = scaledRadius,
                        style = style
                    )
                    if (bmp != null) put(style, bmp)
                }
            }
            smallClean to map
        }
        if (rendered != null) {
            previewCleanBitmap = rendered.first
            styleThumbnails = rendered.second
        }
    }
    LaunchedEffect(activeCutout, useStickerOutline, stickerStyle) {
        val cur = activeCutout ?: return@LaunchedEffect
        if (!useStickerOutline || stickerStyle == StickerBorderStyle.CLASSIC_WHITE) return@LaunchedEffect
        if (styledStickerCache.containsKey(stickerStyle)) return@LaunchedEffect
        val rendered = withContext(Dispatchers.Default) {
            AiCreativeBitmapRenderer.renderStyledStickerBitmap(
                cleanBitmap = cur.cleanBitmap,
                baseOutlineRadiusPx = cur.baseOutlineRadiusPx,
                style = stickerStyle
            )
        }
        if (rendered != null) {
            styledStickerCache = styledStickerCache + (stickerStyle to rendered)
        }
    }
    val activeStickerBitmap = remember(activeCutout, stickerStyle, styledStickerCache) {
        if (activeCutout == null) null
        else if (stickerStyle == StickerBorderStyle.CLASSIC_WHITE) activeCutout.stickerBitmap
        else styledStickerCache[stickerStyle] ?: activeCutout.stickerBitmap
    }
    val cleanImg = remember(activeCutout) { activeCutout?.cleanBitmap?.asImageBitmap() }
    val stickerImg = remember(activeStickerBitmap) { activeStickerBitmap?.asImageBitmap() }
    val alphaMaskImg = remember(activeCutout) { activeCutout?.alphaMaskBitmap?.asImageBitmap() }
    val edgeGlowImg = remember(activeCutout) { activeCutout?.edgeGlowBitmap?.asImageBitmap() }
    val previewCleanImg = remember(previewCleanBitmap) {
        previewCleanBitmap?.takeIf { !it.isRecycled }?.asImageBitmap()
    }
    val styleThumbnailImgs = remember(styleThumbnails) {
        styleThumbnails.mapNotNull { (style, bmp) ->
            if (!bmp.isRecycled) style to bmp.asImageBitmap() else null
        }.toMap()
    }

    val effectiveImageRect = remember(activeCutout, imageRect, viewportWidthPx, viewportHeightPx, photoViewportOrigin) {
        val srcAspect = activeCutout?.sourceAspectRatio ?: 0f
        val localAligned = SubjectLiftOverlayGeometry.computeAlignedImageRect(
            imageRect = imageRect,
            sourceAspectRatio = srcAspect,
            viewportWidthPx = viewportWidthPx,
            viewportHeightPx = viewportHeightPx
        )
        SubjectLiftOverlayGeometry.translateRectByOffset(localAligned, photoViewportOrigin)
    }

    val baseCutoutRect = remember(activeCutout, effectiveImageRect) {
        activeCutout?.let { FaceOverlayGeometry.mapNormalizedBoxToScreen(it.cropBox, effectiveImageRect) }
    }
    val canRefine = activeCutout != null &&
        activeCutout.fullFrameAlpha != null &&
        activeCutout.fullFrameAlphaSize >= 64 &&
        container.smartRecognitionManager.isSubjectCutoutAvailable

    val brushRadiusNorm = SubjectLiftOverlayGeometry.brushRadiusNormForFraction(brushSizeFraction)
    val brushRadiusScreenPx = remember(brushRadiusNorm, effectiveImageRect) {
        val shortSide = min(effectiveImageRect.width, effectiveImageRect.height).coerceAtLeast(100f)
        (brushRadiusNorm * shortSide).coerceAtLeast(8f)
    }

    fun isScreenPointOnCutout(screenPos: Offset): Boolean {
        val curCutout = activeCutout ?: return false
        val curRect = baseCutoutRect ?: return false
        val shiftedX = screenPos.x - dragOffsetX.value
        val shiftedY = screenPos.y - dragOffsetY.value
        if (shiftedX !in curRect.left..curRect.right ||
            shiftedY !in curRect.top..curRect.bottom ||
            curRect.width <= 1f || curRect.height <= 1f
        ) {
            return false
        }
        val bmp = if (useStickerOutline) {
            activeStickerBitmap ?: curCutout.stickerBitmap
        } else {
            curCutout.cleanBitmap
        }
        if (bmp.isRecycled || bmp.width <= 0 || bmp.height <= 0) return false
        val px = (((shiftedX - curRect.left) / curRect.width) * (bmp.width - 1))
            .roundToInt().coerceIn(0, bmp.width - 1)
        val py = (((shiftedY - curRect.top) / curRect.height) * (bmp.height - 1))
            .roundToInt().coerceIn(0, bmp.height - 1)
        val alpha = (bmp.getPixel(px, py) ushr 24) and 0xFF
        return alpha >= 48
    }

    fun pushCutoutState(next: LiftedSubjectCutout, previous: LiftedSubjectCutout) {
        undoStack = (undoStack + previous).takeLast(10)
        redoStack = emptyList()
        cutout = next
        val nextScale = SubjectLiftOverlayGeometry.computeLiftScale(next.cropBox)
        scope.launch {
            liftScaleAnim.animateTo(
                targetValue = nextScale,
                animationSpec = spring(dampingRatio = 0.65f, stiffness = 320f)
            )
        }
    }

    fun triggerRefineAtScreenPoint(screenPos: Offset, addMode: Boolean, fromHoldCombine: Boolean) {
        if (isDismissing || isRefiningTap) return
        val curCutout = activeCutout ?: return
        val norm = FaceOverlayGeometry.mapScreenTapToNormalized(screenPos, effectiveImageRect)
            ?: return
        isRefiningTap = true
        refineTapIsAdd = addMode
        refineTapScreen = screenPos
        haptic.performHapticFeedback(
            if (fromHoldCombine) HapticFeedbackType.LongPress else HapticFeedbackType.TextHandleMove
        )
        scope.launch {
            val refined = container.smartRecognitionManager.refineLiftedSubjectAtPoint(
                item = request.item,
                baseCutout = curCutout,
                tapNormX = norm.x,
                tapNormY = norm.y,
                isAdd = addMode
            )
            isRefiningTap = false
            refineTapScreen = null
            if (refined != null && !isDismissing) {
                pushCutoutState(refined, curCutout)
                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                launch {
                    shineSweepAnim.snapTo(0f)
                    shineSweepAnim.animateTo(1f, tween(520, easing = LinearOutSlowInEasing))
                }
            } else if (!isDismissing) {
                onCompletedMessage(
                    when {
                        fromHoldCombine -> "Couldn't combine there — hold directly on another subject"
                        addMode -> "Couldn't add there — tap directly on a subject"
                        else -> "Couldn't erase that area — tap directly on a part to remove"
                    }
                )
            }
        }
    }

    fun commitManualBrushStroke(strokeNorm: List<Pair<Float, Float>>, addMode: Boolean) {
        if (isDismissing || isRefiningTap || strokeNorm.isEmpty()) return
        val curCutout = activeCutout ?: return
        isRefiningTap = true
        refineTapIsAdd = addMode
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        scope.launch {
            val refined = container.smartRecognitionManager.applyManualBrushRefinement(
                item = request.item,
                baseCutout = curCutout,
                strokePointsNorm = strokeNorm,
                brushRadiusNorm = brushRadiusNorm,
                isAdd = addMode
            )
            isRefiningTap = false
            if (refined != null && !isDismissing) {
                pushCutoutState(refined, curCutout)
            } else if (!isDismissing) {
                onCompletedMessage("Could not apply brush stroke there")
            }
        }
    }

    fun performUndo() {
        val prev = undoStack.lastOrNull() ?: return
        val cur = activeCutout ?: return
        undoStack = undoStack.dropLast(1)
        redoStack = (redoStack + cur).takeLast(10)
        cutout = prev
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        val restoredScale = SubjectLiftOverlayGeometry.computeLiftScale(prev.cropBox)
        scope.launch {
            liftScaleAnim.animateTo(
                targetValue = restoredScale,
                animationSpec = spring(dampingRatio = 0.72f, stiffness = 360f)
            )
        }
    }

    fun performRedo() {
        val next = redoStack.lastOrNull() ?: return
        val cur = activeCutout ?: return
        redoStack = redoStack.dropLast(1)
        undoStack = (undoStack + cur).takeLast(10)
        cutout = next
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        val restoredScale = SubjectLiftOverlayGeometry.computeLiftScale(next.cropBox)
        scope.launch {
            liftScaleAnim.animateTo(
                targetValue = restoredScale,
                animationSpec = spring(dampingRatio = 0.72f, stiffness = 360f)
            )
        }
    }

    val statusTopPx = WindowInsets.statusBars.getTop(density).toFloat()
    val liftYMaxPx = with(density) { 4.dp.toPx() }
    val shadowY1Px = with(density) { 7.dp.toPx() }
    val shadowY2Px = with(density) { 15.dp.toPx() }
    val rippleMinPx = with(density) { 16.dp.toPx() }
    val rippleMaxPx = with(density) { 94.dp.toPx() }
    val checkerTilePx = with(density) { 12.dp.toPx() }

    val anchorScreen = remember(request.tapNormX, request.tapNormY, effectiveImageRect) {
        if (request.tapNormX != null && request.tapNormY != null) {
            Offset(
                x = effectiveImageRect.left + request.tapNormX.coerceIn(0f, 1f) * effectiveImageRect.width,
                y = effectiveImageRect.top + request.tapNormY.coerceIn(0f, 1f) * effectiveImageRect.height
            )
        } else {
            effectiveImageRect.center
        }
    }

    val isManualBrushActive = isRefineMode && refineIsBrush && canRefine && !isComparingOriginal

    Box(
        modifier = Modifier
            .fillMaxSize()
            .then(
                if (isManualBrushActive) {
                    Modifier.pointerInput(
                        request.requestId,
                        effectiveImageRect,
                        activeCutout,
                        refineIsAdd,
                        refineIsBrush,
                        brushRadiusNorm,
                        isDismissing,
                        isRefiningTap
                    ) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            if (isDismissing || isRefiningTap) return@awaitEachGesture
                            val startPos = down.position
                            val startNorm = FaceOverlayGeometry.mapScreenTapToNormalized(startPos, effectiveImageRect)
                                ?: return@awaitEachGesture
                            down.consume()

                            val screenPts = ArrayList<Offset>(32).apply { add(startPos) }
                            val normPts = ArrayList<Pair<Float, Float>>(32).apply {
                                add(startNorm.x to startNorm.y)
                            }
                            activeBrushStrokeScreen = screenPts.toList()
                            activeBrushCursorScreen = startPos

                            while (true) {
                                val event = awaitPointerEvent()
                                val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                if (!change.pressed) {
                                    change.consume()
                                    break
                                }
                                change.consume()
                                val pos = change.position
                                activeBrushCursorScreen = pos
                                val last = screenPts.lastOrNull()
                                if (last == null || (pos - last).getDistance() >= 4f) {
                                    screenPts.add(pos)
                                    activeBrushStrokeScreen = screenPts.toList()
                                    val mapped = FaceOverlayGeometry.mapScreenTapToNormalized(pos, effectiveImageRect)
                                    if (mapped != null) {
                                        normPts.add(mapped.x to mapped.y)
                                    }
                                }
                            }
                            activeBrushStrokeScreen = emptyList()
                            activeBrushCursorScreen = null
                            if (normPts.isNotEmpty()) {
                                commitManualBrushStroke(normPts, addMode = refineIsAdd)
                            }
                        }
                    }
                } else {
                    Modifier.pointerInput(
                        request.requestId,
                        effectiveImageRect,
                        activeCutout,
                        baseCutoutRect,
                        canRefine,
                        isDismissing,
                        isRefineMode,
                        refineIsAdd,
                        refineIsBrush,
                        isRefiningTap,
                        useStickerOutline,
                        activeStickerBitmap,
                        undoStack.size
                    ) {
                        detectTapGestures(
                            onTap = { tapOffset ->
                                if (isDismissing || isComparingOriginal) return@detectTapGestures
                                if (isRefineMode && !refineIsBrush) {
                                    triggerRefineAtScreenPoint(
                                        screenPos = tapOffset,
                                        addMode = refineIsAdd,
                                        fromHoldCombine = false
                                    )
                                    return@detectTapGestures
                                }
                                if (isScreenPointOnCutout(tapOffset)) return@detectTapGestures
                                if (SubjectLiftOverlayGeometry.shouldDismissOnBackdropTap(
                                        hasEdits = undoStack.isNotEmpty(),
                                        isRefineActive = isRefineMode
                                    )
                                ) {
                                    dismissAnimated()
                                }
                            },
                            onLongPress = { pressOffset ->
                                if (isComparingOriginal) return@detectTapGestures
                                val action = SubjectLiftOverlayGeometry.resolveLongPressAction(
                                    hasActiveCutout = activeCutout != null,
                                    canRefineActiveCutout = canRefine,
                                    isRefineMode = isRefineMode,
                                    isBusy = isDismissing || isRefiningTap || isActionBusy,
                                    isTapOnAlreadySelectedPixel = isScreenPointOnCutout(pressOffset)
                                )
                                when (action) {
                                    SubjectLiftOverlayGeometry.LiftLongPressAction.COMBINE_INTO_ACTIVE -> {
                                        triggerRefineAtScreenPoint(
                                            screenPos = pressOffset,
                                            addMode = true,
                                            fromHoldCombine = true
                                        )
                                    }
                                    SubjectLiftOverlayGeometry.LiftLongPressAction.REFINE_IN_MODE -> {
                                        triggerRefineAtScreenPoint(
                                            screenPos = pressOffset,
                                            addMode = refineIsAdd,
                                            fromHoldCombine = false
                                        )
                                    }
                                    SubjectLiftOverlayGeometry.LiftLongPressAction.LIFT_NEW_SUBJECT -> {
                                        val norm = FaceOverlayGeometry.mapScreenTapToNormalized(pressOffset, effectiveImageRect)
                                        if (norm != null) {
                                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                            onLiftAtNewPoint(norm.x, norm.y)
                                        }
                                    }
                                    SubjectLiftOverlayGeometry.LiftLongPressAction.IGNORE -> Unit
                                }
                            }
                        )
                    }
                }
            )
    ) {
        // 1. Live in-place canvas: dimmed photo or darkroom checkerboard + luminous scan ripple + lifted cutout
        Canvas(modifier = Modifier.fillMaxSize()) {
            if (isComparingOriginal) {
                return@Canvas
            }

            val scrim = bgScrimAnim.value
            if (showCheckerboardBg && activeCutout != null) {
                val bgAlpha = (scrim / 0.56f).coerceIn(0f, 1f)
                val darkTile = Color(0xFF16181E).copy(alpha = bgAlpha)
                val lightTile = Color(0xFF21242E).copy(alpha = bgAlpha)
                drawRect(color = darkTile)
                val cols = ceil(size.width / checkerTilePx).toInt()
                val rows = ceil(size.height / checkerTilePx).toInt()
                for (r in 0 until rows) {
                    val y = r * checkerTilePx
                    val startCol = if (r % 2 == 0) 0 else 1
                    var c = startCol
                    while (c < cols) {
                        drawRect(
                            color = lightTile,
                            topLeft = Offset(c * checkerTilePx, y),
                            size = Size(checkerTilePx, checkerTilePx)
                        )
                        c += 2
                    }
                }
            } else if (scrim > 0.002f) {
                drawRect(color = Color.Black.copy(alpha = scrim))
            }

            val hasLiveBitmaps = activeCutout != null &&
                !activeCutout.cleanBitmap.isRecycled &&
                !activeCutout.stickerBitmap.isRecycled &&
                !activeCutout.alphaMaskBitmap.isRecycled &&
                !activeCutout.edgeGlowBitmap.isRecycled
            if (!hasLiveBitmaps || baseCutoutRect == null || cleanImg == null || alphaMaskImg == null || edgeGlowImg == null) {
                val p = scanRipplePhase
                val outerR = rippleMinPx + (rippleMaxPx - rippleMinPx) * p
                val ringAlpha = (1f - p).coerceIn(0f, 1f)
                val coreR = rippleMinPx * 2.1f + (rippleMinPx * 0.45f) * sin(p * PI).toFloat()

                drawCircle(
                    brush = Brush.radialGradient(
                        colorStops = arrayOf(
                            0.0f to Color.White.copy(alpha = 0.42f),
                            0.45f to Color(0xFF9AD8FF).copy(alpha = 0.22f),
                            1.0f to Color.Transparent
                        ),
                        center = anchorScreen,
                        radius = coreR
                    ),
                    radius = coreR,
                    center = anchorScreen
                )
                drawCircle(
                    color = Color.White.copy(alpha = ringAlpha * 0.85f),
                    radius = outerR,
                    center = anchorScreen,
                    style = Stroke(width = (2.4.dp.toPx() * (1f - p * 0.45f)).coerceAtLeast(1f))
                )
                val trailP = ((p + 0.5f) % 1f)
                val trailR = rippleMinPx + (rippleMaxPx - rippleMinPx) * trailP
                drawCircle(
                    color = Color(0xFFB5E3FF).copy(alpha = (1f - trailP) * 0.55f),
                    radius = trailR,
                    center = anchorScreen,
                    style = Stroke(width = 1.6.dp.toPx())
                )
                return@Canvas
            }

            // Phase 2: Pixel-aligned lifted cutout with 3D silhouette shadow + shine sweep
            val elev = liftElevationAnim.value
            val dragBoost = if (isDraggingCutout) 1.03f else 1f
            val s = liftScaleAnim.value * dragBoost
            val cx = baseCutoutRect.center.x + dragOffsetX.value
            val cy = baseCutoutRect.center.y + dragOffsetY.value - liftYMaxPx * elev
            val drawW = baseCutoutRect.width * s
            val drawH = baseCutoutRect.height * s
            val drawRect = Rect(
                left = cx - drawW * 0.5f,
                top = cy - drawH * 0.5f,
                right = cx + drawW * 0.5f,
                bottom = cy + drawH * 0.5f
            )
            if (drawRect.width < 4f || drawRect.height < 4f) return@Canvas

            val dstOff = IntOffset(drawRect.left.roundToInt(), drawRect.top.roundToInt())
            val dstSize = IntSize(
                drawRect.width.roundToInt().coerceAtLeast(1),
                drawRect.height.roundToInt().coerceAtLeast(1)
            )

            // 2A. Realistic multi-layer 3D silhouette drop shadow
            if (elev > 0.01f) {
                val ambW = (drawW * 1.032f).roundToInt().coerceAtLeast(1)
                val ambH = (drawH * 1.032f).roundToInt().coerceAtLeast(1)
                val ambOff = IntOffset(
                    (cx - ambW * 0.5f).roundToInt(),
                    (cy + shadowY2Px * elev - ambH * 0.5f).roundToInt()
                )
                drawImage(
                    image = alphaMaskImg,
                    dstOffset = ambOff,
                    dstSize = IntSize(ambW, ambH),
                    alpha = 0.20f * elev,
                    colorFilter = ColorFilter.tint(Color.Black, BlendMode.SrcIn),
                    filterQuality = FilterQuality.Medium
                )
                val nearW = (drawW * 1.012f).roundToInt().coerceAtLeast(1)
                val nearH = (drawH * 1.012f).roundToInt().coerceAtLeast(1)
                val nearOff = IntOffset(
                    (cx - nearW * 0.5f).roundToInt(),
                    (cy + shadowY1Px * elev - nearH * 0.5f).roundToInt()
                )
                drawImage(
                    image = alphaMaskImg,
                    dstOffset = nearOff,
                    dstSize = IntSize(nearW, nearH),
                    alpha = 0.34f * elev,
                    colorFilter = ColorFilter.tint(Color.Black, BlendMode.SrcIn),
                    filterQuality = FilterQuality.Medium
                )
            }

            // 2B. Crisp high-res cutout bitmap + smooth crossfade into die-cut sticker
            val stickerBlend = stickerBlendAnim.value
            if (stickerBlend < 0.995f) {
                drawImage(
                    image = cleanImg,
                    dstOffset = dstOff,
                    dstSize = dstSize,
                    alpha = 1f,
                    filterQuality = FilterQuality.High
                )
            }
            if (stickerBlend > 0.005f && stickerImg != null) {
                drawImage(
                    image = stickerImg,
                    dstOffset = dstOff,
                    dstSize = dstSize,
                    alpha = stickerBlend,
                    filterQuality = FilterQuality.High
                )
            }

            // 2C. Liquid-light shine sweep + iridescent rim glow
            val shine = shineSweepAnim.value
            val layerPaint = Paint()

            if (shine in 0.001f..0.999f) {
                val env = sin(shine * PI).toFloat().coerceIn(0f, 1f)
                val sweepPos = shine * 2.25f - 0.625f
                val beamStart = Offset(
                    drawRect.left + (sweepPos - 0.42f) * drawRect.width,
                    drawRect.top + (sweepPos - 0.42f) * drawRect.height
                )
                val beamEnd = Offset(
                    drawRect.left + (sweepPos + 0.42f) * drawRect.width,
                    drawRect.top + (sweepPos + 0.42f) * drawRect.height
                )
                val shineBrush = Brush.linearGradient(
                    colorStops = arrayOf(
                        0.00f to Color.Transparent,
                        0.28f to Color(0xFFA8DEFF).copy(alpha = 0.26f * env),
                        0.50f to Color.White.copy(alpha = 0.64f * env),
                        0.72f to Color(0xFFD9C7FF).copy(alpha = 0.26f * env),
                        1.00f to Color.Transparent
                    ),
                    start = beamStart,
                    end = beamEnd
                )
                drawIntoCanvas { canvas ->
                    canvas.saveLayer(drawRect, layerPaint)
                    drawImage(
                        image = alphaMaskImg,
                        dstOffset = dstOff,
                        dstSize = dstSize,
                        filterQuality = FilterQuality.High
                    )
                    drawRect(
                        brush = shineBrush,
                        topLeft = drawRect.topLeft,
                        size = drawRect.size,
                        blendMode = BlendMode.SrcIn
                    )
                    canvas.restore()
                }
            }

            val rimMultiplier = (1f - stickerBlend * 0.78f) * elev
            if (rimMultiplier > 0.02f) {
                val surge = if (shine < 1f) sin(shine * PI).toFloat().coerceIn(0f, 1f) else 0f
                val phase = if (shine < 1f) shine else idleRimPhase
                val rimSweep = phase * 2.2f - 0.6f
                val rStart = Offset(
                    drawRect.left + (rimSweep - 0.55f) * drawRect.width,
                    drawRect.top + (rimSweep - 0.55f) * drawRect.height
                )
                val rEnd = Offset(
                    drawRect.left + (rimSweep + 0.55f) * drawRect.width,
                    drawRect.top + (rimSweep + 0.55f) * drawRect.height
                )
                val rimAlpha = ((0.64f + 0.34f * surge) * rimMultiplier).coerceIn(0f, 1f)
                val rimBrush = Brush.linearGradient(
                    colorStops = arrayOf(
                        0.00f to Color(0xFF7EC8FF).copy(alpha = rimAlpha * 0.42f),
                        0.32f to Color(0xFFBBE6FF).copy(alpha = rimAlpha * 0.88f),
                        0.50f to Color.White.copy(alpha = rimAlpha),
                        0.68f to Color(0xFFD9C9FF).copy(alpha = rimAlpha * 0.84f),
                        1.00f to Color(0xFF7EC8FF).copy(alpha = rimAlpha * 0.42f)
                    ),
                    start = rStart,
                    end = rEnd
                )
                drawIntoCanvas { canvas ->
                    canvas.saveLayer(drawRect, layerPaint)
                    drawImage(
                        image = edgeGlowImg,
                        dstOffset = dstOff,
                        dstSize = dstSize,
                        filterQuality = FilterQuality.High
                    )
                    drawRect(
                        brush = rimBrush,
                        topLeft = drawRect.topLeft,
                        size = drawRect.size,
                        blendMode = BlendMode.SrcIn
                    )
                    canvas.restore()
                }
            }

            // Live manual brush trail, precision dual-stroke cursor & slider size preview
            val brushAccent = if (refineIsAdd) Color(0xFF4ADE80) else Color(0xFFFF7B72)
            if (isAdjustingBrushSize && isRefineMode && refineIsBrush && !isComparingOriginal) {
                val previewCenter = baseCutoutRect.center
                drawCircle(
                    color = brushAccent.copy(alpha = 0.24f),
                    radius = brushRadiusScreenPx,
                    center = previewCenter
                )
                drawCircle(
                    color = Color.Black.copy(alpha = 0.55f),
                    radius = brushRadiusScreenPx,
                    center = previewCenter,
                    style = Stroke(width = 3.2.dp.toPx())
                )
                drawCircle(
                    color = Color.White.copy(alpha = 0.94f),
                    radius = brushRadiusScreenPx,
                    center = previewCenter,
                    style = Stroke(width = 1.8.dp.toPx())
                )
            }
            if (activeBrushStrokeScreen.isNotEmpty()) {
                if (activeBrushStrokeScreen.size == 1) {
                    drawCircle(
                        color = brushAccent.copy(alpha = 0.42f),
                        radius = brushRadiusScreenPx,
                        center = activeBrushStrokeScreen[0]
                    )
                } else {
                    val strokePath = Path().apply {
                        moveTo(activeBrushStrokeScreen[0].x, activeBrushStrokeScreen[0].y)
                        for (i in 1 until activeBrushStrokeScreen.size) {
                            lineTo(activeBrushStrokeScreen[i].x, activeBrushStrokeScreen[i].y)
                        }
                    }
                    drawPath(
                        path = strokePath,
                        color = brushAccent.copy(alpha = 0.42f),
                        style = Stroke(
                            width = brushRadiusScreenPx * 2f,
                            cap = StrokeCap.Round,
                            join = StrokeJoin.Round
                        )
                    )
                }
                val cursor = activeBrushCursorScreen
                if (cursor != null) {
                    drawCircle(
                        color = Color.Black.copy(alpha = 0.55f),
                        radius = brushRadiusScreenPx,
                        center = cursor,
                        style = Stroke(width = 3.2.dp.toPx())
                    )
                    drawCircle(
                        color = Color.White.copy(alpha = 0.95f),
                        radius = brushRadiusScreenPx,
                        center = cursor,
                        style = Stroke(width = 1.8.dp.toPx())
                    )
                    val arm = 5.dp.toPx()
                    drawLine(
                        color = Color.White.copy(alpha = 0.85f),
                        start = Offset(cursor.x - arm, cursor.y),
                        end = Offset(cursor.x + arm, cursor.y),
                        strokeWidth = 1.2.dp.toPx(),
                        cap = StrokeCap.Round
                    )
                    drawLine(
                        color = Color.White.copy(alpha = 0.85f),
                        start = Offset(cursor.x, cursor.y - arm),
                        end = Offset(cursor.x, cursor.y + arm),
                        strokeWidth = 1.2.dp.toPx(),
                        cap = StrokeCap.Round
                    )
                }
            }

            // Interactive Smart Tap / Hold-to-Combine tap ripple feedback
            val rTap = refineTapScreen
            if (isRefiningTap && rTap != null) {
                val p = scanRipplePhase
                val accent = if (refineTapIsAdd) Color(0xFF6CE5B1) else Color(0xFFFF8A80)
                val ringR = rippleMinPx * 0.7f + (rippleMaxPx * 0.65f) * p
                drawCircle(
                    color = accent.copy(alpha = (1f - p) * 0.85f),
                    radius = ringR,
                    center = rTap,
                    style = Stroke(width = 2.4.dp.toPx())
                )
                drawCircle(
                    color = accent.copy(alpha = 0.28f),
                    radius = rippleMinPx * 0.85f,
                    center = rTap
                )
            }
        }

        // 2. Interactive draggable hit box over opaque pixels (only outside Refine mode)
        if (activeCutout != null && baseCutoutRect != null && !isDismissing && !isRefineMode && !isRefiningTap && !isComparingOriginal) {
            val hitW = baseCutoutRect.width.roundToInt().coerceAtLeast(1)
            val hitH = baseCutoutRect.height.roundToInt().coerceAtLeast(1)
            Box(
                modifier = Modifier
                    .offset {
                        IntOffset(
                            (baseCutoutRect.left + dragOffsetX.value).roundToInt(),
                            (baseCutoutRect.top + dragOffsetY.value).roundToInt()
                        )
                    }
                    .size(
                        width = with(density) { hitW.toDp() },
                        height = with(density) { hitH.toDp() }
                    )
                    .pointerInput(request.requestId, activeCutout, baseCutoutRect, useStickerOutline, activeStickerBitmap) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            val screenDown = Offset(
                                baseCutoutRect.left + dragOffsetX.value + down.position.x,
                                baseCutoutRect.top + dragOffsetY.value + down.position.y
                            )
                            if (!isScreenPointOnCutout(screenDown)) return@awaitEachGesture

                            var started = false
                            val dragChange = awaitTouchSlopOrCancellation(down.id) { change, over ->
                                change.consume()
                                started = true
                                isDraggingCutout = true
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                scope.launch {
                                    dragOffsetX.snapTo(dragOffsetX.value + over.x)
                                    dragOffsetY.snapTo(dragOffsetY.value + over.y)
                                }
                            }
                            if (dragChange != null) {
                                drag(dragChange.id) { change ->
                                    val delta = change.position - change.previousPosition
                                    if (delta != Offset.Zero) {
                                        change.consume()
                                        scope.launch {
                                            dragOffsetX.snapTo(dragOffsetX.value + delta.x)
                                            dragOffsetY.snapTo(dragOffsetY.value + delta.y)
                                        }
                                    }
                                }
                            }
                            if (started) {
                                isDraggingCutout = false
                                scope.launch {
                                    launch {
                                        dragOffsetX.animateTo(
                                            0f,
                                            spring(dampingRatio = Spring.DampingRatioMediumBouncy, stiffness = 360f)
                                        )
                                    }
                                    dragOffsetY.animateTo(
                                        0f,
                                        spring(dampingRatio = Spring.DampingRatioMediumBouncy, stiffness = 360f)
                                    )
                                }
                            }
                        }
                    }
            )
        }

        // Floating "ORIGINAL" pill badge when user holds Compare
        AnimatedVisibility(
            visible = isComparingOriginal,
            enter = fadeIn(tween(100)),
            exit = fadeOut(tween(150)),
            modifier = Modifier
                .align(Alignment.TopCenter)
                .statusBarsPadding()
                .padding(top = 62.dp)
        ) {
            Surface(
                shape = RoundedCornerShape(50),
                color = Color.Black.copy(alpha = 0.72f),
                modifier = Modifier.border(0.8.dp, Color.White.copy(alpha = 0.24f), RoundedCornerShape(50))
            ) {
                Text(
                    text = "ORIGINAL",
                    color = Color.White,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 1.sp,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
                )
            }
        }

        // 3. PhotoEditor-Style Darkroom Top Bar + Anchored Bottom Studio Footer Deck
        if (activeCutout != null && actionBarAnim.value > 0.01f) {
            val barProgress = actionBarAnim.value
            val activeExportBitmap = if (useStickerOutline) {
                activeStickerBitmap ?: activeCutout.stickerBitmap
            } else {
                activeCutout.cleanBitmap
            }

            fun triggerCopy() {
                if (isActionBusy || isDismissing) return
                isActionBusy = true
                scope.launch {
                    val copied = copyCutoutPngToClipboard(context, activeExportBitmap)
                    isActionBusy = false
                    if (copied) {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        onCompletedMessage("Copied cutout to clipboard")
                        dismissAnimated()
                    } else {
                        onCompletedMessage("Could not copy cutout")
                    }
                }
            }

            fun triggerShare() {
                if (isActionBusy || isDismissing) return
                isActionBusy = true
                scope.launch {
                    val ok = shareCutoutPng(context, activeExportBitmap)
                    isActionBusy = false
                    if (!ok) {
                        onCompletedMessage("Could not share PNG cutout")
                    }
                }
            }

            fun triggerSave() {
                if (isActionBusy || isDismissing) return
                isActionBusy = true
                scope.launch {
                    val saved = saveCutoutPngToGallery(
                        context = context,
                        bitmap = activeExportBitmap,
                        baseName = request.item.name.substringBeforeLast('.')
                    )
                    isActionBusy = false
                    if (saved) {
                        container.localMediaRepository.notifyPermissionChanged()
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        onCompletedMessage("Saved transparent PNG to Pictures/LuminaGallery")
                        dismissAnimated()
                    } else {
                        onCompletedMessage("Could not save PNG cutout")
                    }
                }
            }

            // 3A. Minimalist Darkroom Top Bar (Close | Undo/Redo or Spinner | [Grid | Original] + Save)
            Row(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth()
                    .statusBarsPadding()
                    .padding(horizontal = 14.dp, vertical = 10.dp)
                    .graphicsLayer { alpha = barProgress.coerceIn(0f, 1f) }
                    .pointerInput(Unit) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            down.consume()
                            while (true) {
                                val event = awaitPointerEvent()
                                event.changes.forEach { it.consume() }
                                if (event.changes.none { it.pressed }) break
                            }
                        }
                    },
                verticalAlignment = Alignment.CenterVertically
            ) {
                // Left: Frosted Close button
                Box(
                    modifier = Modifier
                        .size(40.dp)
                        .clip(CircleShape)
                        .background(Color(0xD815171F))
                        .border(0.75.dp, Color.White.copy(alpha = 0.16f), CircleShape)
                        .oneUiClickable(enabled = !isActionBusy && !isDismissing, pressedScale = 0.86f) {
                            dismissAnimated()
                        },
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Close,
                        contentDescription = "Close cutout studio",
                        tint = Color.White,
                        modifier = Modifier.size(19.dp)
                    )
                }

                // Center: Contextual busy spinner OR Undo/Redo capsule
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .padding(horizontal = 8.dp),
                    contentAlignment = Alignment.Center
                ) {
                    when {
                        isRefiningTap -> {
                            Surface(
                                shape = RoundedCornerShape(50),
                                color = Color(0xE015171F),
                                modifier = Modifier.border(0.75.dp, accentColor.copy(alpha = 0.45f), RoundedCornerShape(50))
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(7.dp)
                                ) {
                                    CircularProgressIndicator(
                                        strokeWidth = 2.dp,
                                        color = accentColor,
                                        modifier = Modifier.size(14.dp)
                                    )
                                    Text(
                                        text = if (isRefineMode) {
                                            if (refineIsAdd) "Adding…" else "Removing…"
                                        } else {
                                            "Combining…"
                                        },
                                        color = Color.White,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.Medium,
                                        maxLines = 1
                                    )
                                }
                            }
                        }

                        undoStack.isNotEmpty() || redoStack.isNotEmpty() -> {
                            Surface(
                                shape = RoundedCornerShape(50),
                                color = Color(0xD815171F),
                                modifier = Modifier.border(0.75.dp, Color.White.copy(alpha = 0.16f), RoundedCornerShape(50))
                            ) {
                                Row(
                                    modifier = Modifier
                                        .height(38.dp)
                                        .padding(horizontal = 3.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Box(
                                        modifier = Modifier
                                            .size(34.dp)
                                            .clip(CircleShape)
                                            .oneUiClickable(
                                                enabled = !isActionBusy && !isDismissing && undoStack.isNotEmpty(),
                                                pressedScale = 0.86f,
                                                onClick = ::performUndo
                                            ),
                                        contentAlignment = Alignment.Center
                                    ) {
                                        Icon(
                                            imageVector = Icons.AutoMirrored.Rounded.Undo,
                                            contentDescription = "Undo",
                                            tint = Color.White.copy(alpha = if (undoStack.isNotEmpty()) 0.94f else 0.28f),
                                            modifier = Modifier.size(17.dp)
                                        )
                                    }
                                    Box(
                                        modifier = Modifier
                                            .width(1.dp)
                                            .height(16.dp)
                                            .background(Color.White.copy(alpha = 0.14f))
                                    )
                                    Box(
                                        modifier = Modifier
                                            .size(34.dp)
                                            .clip(CircleShape)
                                            .oneUiClickable(
                                                enabled = !isActionBusy && !isDismissing && redoStack.isNotEmpty(),
                                                pressedScale = 0.86f,
                                                onClick = ::performRedo
                                            ),
                                        contentAlignment = Alignment.Center
                                    ) {
                                        Icon(
                                            imageVector = Icons.AutoMirrored.Rounded.Redo,
                                            contentDescription = "Redo",
                                            tint = Color.White.copy(alpha = if (redoStack.isNotEmpty()) 0.94f else 0.28f),
                                            modifier = Modifier.size(17.dp)
                                        )
                                    }
                                }
                            }
                        }
                    }
                }

                // Right: Canvas View Capsule [Grid | Original] + High-Contrast Save pill
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    val compareBg by animateColorAsState(
                        targetValue = if (isComparingOriginal) accentColor else Color.Transparent,
                        animationSpec = tween(160),
                        label = "cutoutCompareBg"
                    )
                    val gridBg by animateColorAsState(
                        targetValue = if (showCheckerboardBg) accentColor else Color.Transparent,
                        animationSpec = tween(160),
                        label = "cutoutGridBg"
                    )
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color(0xD815171F),
                        modifier = Modifier.border(0.75.dp, Color.White.copy(alpha = 0.16f), RoundedCornerShape(50))
                    ) {
                        Row(
                            modifier = Modifier
                                .height(38.dp)
                                .padding(horizontal = 3.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(34.dp)
                                    .clip(CircleShape)
                                    .background(gridBg)
                                    .oneUiClickable(
                                        enabled = !isActionBusy && !isDismissing,
                                        pressedScale = 0.86f
                                    ) {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        showCheckerboardBg = !showCheckerboardBg
                                    },
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = if (showCheckerboardBg) Icons.Rounded.Photo else Icons.Rounded.GridOn,
                                    contentDescription = if (showCheckerboardBg) "Show photo backdrop" else "Show checkerboard grid",
                                    tint = if (showCheckerboardBg) onAccentColor else Color.White.copy(alpha = 0.90f),
                                    modifier = Modifier.size(16.dp)
                                )
                            }
                            Box(
                                modifier = Modifier
                                    .width(1.dp)
                                    .height(16.dp)
                                    .background(Color.White.copy(alpha = 0.14f))
                            )
                            Box(
                                modifier = Modifier
                                    .size(34.dp)
                                    .clip(CircleShape)
                                    .background(compareBg)
                                    .pointerInput(Unit) {
                                        detectTapGestures(
                                            onPress = {
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                isComparingOriginal = true
                                                tryAwaitRelease()
                                                isComparingOriginal = false
                                            }
                                        )
                                    },
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Compare,
                                    contentDescription = "Hold to compare original",
                                    tint = if (isComparingOriginal) onAccentColor else Color.White.copy(alpha = 0.90f),
                                    modifier = Modifier.size(16.dp)
                                )
                            }
                        }
                    }

                    Surface(
                        shape = RoundedCornerShape(50),
                        color = accentColor,
                        modifier = Modifier
                            .height(40.dp)
                            .clip(RoundedCornerShape(50))
                            .oneUiClickable(enabled = !isActionBusy && !isDismissing && !isRefiningTap, pressedScale = 0.92f) {
                                triggerSave()
                            }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 16.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            if (isActionBusy) {
                                CircularProgressIndicator(
                                    strokeWidth = 2.dp,
                                    color = onAccentColor,
                                    modifier = Modifier.size(13.dp)
                                )
                            }
                            Text(
                                text = "Save",
                                color = onAccentColor,
                                fontSize = 13.5.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1
                            )
                        }
                    }
                }
            }

            // 3B. Anchored Edge-to-Edge Bottom Studio Sheet
            Column(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .graphicsLayer {
                        alpha = barProgress.coerceIn(0f, 1f)
                        translationY = (1f - barProgress) * with(density) { 48.dp.toPx() }
                    }
                    .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
                    .background(Color(0xF2101116))
                    .border(
                        width = 0.8.dp,
                        color = Color.White.copy(alpha = 0.10f),
                        shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp)
                    )
                    .pointerInput(Unit) {
                        // Consume all touches & drags on sheet so events never leak onto the canvas behind
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            down.consume()
                            while (true) {
                                val event = awaitPointerEvent()
                                event.changes.forEach { it.consume() }
                                if (event.changes.none { it.pressed }) break
                            }
                        }
                    }
                    .navigationBarsPadding()
                    .padding(top = 14.dp, bottom = 12.dp)
            ) {
                AnimatedContent(
                    targetState = isRefineMode,
                    transitionSpec = {
                        (slideInVertically(tween(240, easing = OneUiMotion.FluidEasing)) { 24 } +
                            fadeIn(tween(180, easing = OneUiMotion.FluidEasing)))
                            .togetherWith(
                                slideOutVertically(tween(160, easing = OneUiMotion.FluidEasing)) { 16 } +
                                    fadeOut(tween(120))
                            )
                    },
                    label = "cutoutStudioSheetContent"
                ) { refining ->
                    if (!refining) {
                        Column(
                            modifier = Modifier.fillMaxWidth(),
                            verticalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            // Row 1: Live Visual Sticker Style Carousel
                            LazyRow(
                                contentPadding = PaddingValues(horizontal = 16.dp),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                item(key = "clean") {
                                    StickerStylePreviewCard(
                                        label = "Clean",
                                        selected = !useStickerOutline,
                                        thumbnail = previewCleanImg,
                                        fallbackBorderColor = null,
                                        accentColor = accentColor,
                                        enabled = !isActionBusy && !isDismissing,
                                        onClick = {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            useStickerOutline = false
                                        }
                                    )
                                }
                                items(StickerBorderStyle.entries, key = { it.name }) { style ->
                                    val selected = useStickerOutline && stickerStyle == style
                                    val thumb = styleThumbnailImgs[style] ?: previewCleanImg
                                    StickerStylePreviewCard(
                                        label = style.label,
                                        selected = selected,
                                        thumbnail = thumb,
                                        fallbackBorderColor = if (styleThumbnailImgs[style] == null) {
                                            Color(0xFF000000L or style.borderRgb.toLong())
                                        } else {
                                            null
                                        },
                                        accentColor = accentColor,
                                        enabled = !isActionBusy && !isDismissing,
                                        onClick = {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            useStickerOutline = true
                                            stickerStyle = style
                                        }
                                    )
                                }
                            }

                            // Row 2: Ergonomic 48dp Thumb Action Row (Copy | Share | Refine)
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 16.dp),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                StudioPrimaryActionPill(
                                    icon = Icons.Rounded.ContentCopy,
                                    label = "Copy",
                                    accentColor = accentColor,
                                    isPrimary = true,
                                    enabled = !isActionBusy && !isDismissing,
                                    modifier = Modifier.weight(1.15f),
                                    onClick = ::triggerCopy
                                )
                                StudioPrimaryActionPill(
                                    icon = Icons.Rounded.Share,
                                    label = "Share",
                                    accentColor = accentColor,
                                    isPrimary = false,
                                    enabled = !isActionBusy && !isDismissing,
                                    modifier = Modifier.weight(1f),
                                    onClick = ::triggerShare
                                )
                                if (canRefine) {
                                    StudioPrimaryActionPill(
                                        icon = Icons.Rounded.Brush,
                                        label = "Refine",
                                        accentColor = accentColor,
                                        isPrimary = false,
                                        enabled = !isActionBusy && !isDismissing,
                                        modifier = Modifier.weight(1f),
                                        onClick = {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            isRefineMode = true
                                        }
                                    )
                                }
                            }
                        }
                    } else {
                        val addAccent = Color(0xFF4ADE80)
                        val eraseAccent = Color(0xFFFF7B72)
                        val activeModeAccent = if (refineIsAdd) addAccent else eraseAccent
                        Column(
                            modifier = Modifier.fillMaxWidth(),
                            verticalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            // Row 1: 2-Axis Tool Selector (+ Add / - Erase | Brush / AI Tap)
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 16.dp),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                DualAxisSegmentToggle(
                                    leftLabel = "+ Add",
                                    rightLabel = "− Erase",
                                    isLeftSelected = refineIsAdd,
                                    leftAccent = addAccent,
                                    rightAccent = eraseAccent,
                                    enabled = !isRefiningTap && !isDismissing,
                                    modifier = Modifier.weight(1.15f),
                                    onSelectLeft = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        refineIsAdd = true
                                    },
                                    onSelectRight = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        refineIsAdd = false
                                    }
                                )
                                DualAxisSegmentToggle(
                                    leftLabel = "Brush",
                                    rightLabel = "AI Tap",
                                    isLeftSelected = refineIsBrush,
                                    leftAccent = accentColor,
                                    rightAccent = accentColor,
                                    enabled = !isRefiningTap && !isDismissing,
                                    modifier = Modifier.weight(1f),
                                    onSelectLeft = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        refineIsBrush = true
                                    },
                                    onSelectRight = {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        refineIsBrush = false
                                    }
                                )
                            }

                            // Row 2: Continuous Brush Size Slider (or AI Tap hint) + Done commit pill
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(48.dp)
                                    .padding(horizontal = 16.dp),
                                horizontalArrangement = Arrangement.spacedBy(12.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                if (refineIsBrush) {
                                    RefineBrushSizeSlider(
                                        fraction = brushSizeFraction,
                                        accentColor = activeModeAccent,
                                        enabled = !isRefiningTap && !isDismissing,
                                        modifier = Modifier.weight(1f),
                                        onFractionChange = { brushSizeFraction = it },
                                        onAdjustingChanged = { adjusting ->
                                            if (adjusting && !isAdjustingBrushSize) {
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            }
                                            isAdjustingBrushSize = adjusting
                                        }
                                    )
                                } else {
                                    Surface(
                                        shape = RoundedCornerShape(14.dp),
                                        color = Color(0xFF181A22),
                                        modifier = Modifier
                                            .weight(1f)
                                            .height(42.dp)
                                            .border(0.75.dp, Color.White.copy(alpha = 0.08f), RoundedCornerShape(14.dp))
                                    ) {
                                        Box(
                                            modifier = Modifier
                                                .fillMaxSize()
                                                .padding(horizontal = 12.dp),
                                            contentAlignment = Alignment.CenterStart
                                        ) {
                                            Text(
                                                text = if (refineIsAdd) {
                                                    "Tap photo to restore part with AI"
                                                } else {
                                                    "Tap photo to remove part with AI"
                                                },
                                                color = Color.White.copy(alpha = 0.72f),
                                                fontSize = 12.sp,
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis
                                            )
                                        }
                                    }
                                }

                                Surface(
                                    shape = RoundedCornerShape(50),
                                    color = accentColor,
                                    modifier = Modifier
                                        .height(42.dp)
                                        .clip(RoundedCornerShape(50))
                                        .oneUiClickable(enabled = !isRefiningTap && !isDismissing, pressedScale = 0.92f) {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            isAdjustingBrushSize = false
                                            isRefineMode = false
                                        }
                                ) {
                                    Row(
                                        modifier = Modifier.padding(horizontal = 16.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(5.dp)
                                    ) {
                                        Icon(
                                            imageVector = Icons.Rounded.Check,
                                            contentDescription = "Done refining",
                                            tint = onAccentColor,
                                            modifier = Modifier.size(16.dp)
                                        )
                                        Text(
                                            text = "Done",
                                            color = onAccentColor,
                                            fontSize = 13.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            maxLines = 1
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

@Composable
private fun StickerStylePreviewCard(
    label: String,
    selected: Boolean,
    thumbnail: ImageBitmap?,
    fallbackBorderColor: Color?,
    accentColor: Color,
    enabled: Boolean,
    onClick: () -> Unit
) {
    val scale by animateFloatAsState(
        targetValue = if (selected) 1.04f else 1f,
        animationSpec = spring(dampingRatio = 0.72f, stiffness = 460f),
        label = "stickerStyleScale"
    )
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(6.dp),
        modifier = Modifier
            .width(64.dp)
            .graphicsLayer {
                scaleX = scale
                scaleY = scale
            }
            .clip(RoundedCornerShape(14.dp))
            .oneUiClickable(enabled = enabled, pressedScale = 0.90f, onClick = onClick)
    ) {
        Box(
            modifier = Modifier
                .size(56.dp)
                .clip(RoundedCornerShape(14.dp))
                .background(if (selected) accentColor.copy(alpha = 0.14f) else Color(0xFF1A1C24))
                .border(
                    width = if (selected) 1.8.dp else 0.75.dp,
                    color = if (selected) accentColor else Color.White.copy(alpha = 0.14f),
                    shape = RoundedCornerShape(14.dp)
                ),
            contentAlignment = Alignment.Center
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val tilePx = 7.dp.toPx()
                val cols = ceil(size.width / tilePx).toInt()
                val rows = ceil(size.height / tilePx).toInt()
                val light = Color.White.copy(alpha = 0.055f)
                for (r in 0 until rows) {
                    var c = if (r % 2 == 0) 0 else 1
                    while (c < cols) {
                        drawRect(
                            color = light,
                            topLeft = Offset(c * tilePx, r * tilePx),
                            size = Size(tilePx, tilePx)
                        )
                        c += 2
                    }
                }
            }
            if (thumbnail != null) {
                Image(
                    bitmap = thumbnail,
                    contentDescription = label,
                    contentScale = ContentScale.Fit,
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(5.dp)
                )
            }
            if (fallbackBorderColor != null) {
                Box(
                    modifier = Modifier
                        .matchParentSize()
                        .padding(5.dp)
                        .border(1.4.dp, fallbackBorderColor.copy(alpha = 0.85f), RoundedCornerShape(10.dp))
                )
            }
        }
        Text(
            text = label,
            color = if (selected) Color.White else Color.White.copy(alpha = 0.68f),
            fontSize = 11.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
private fun StudioPrimaryActionPill(
    icon: ImageVector,
    label: String,
    accentColor: Color,
    isPrimary: Boolean,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    val bgColor = when {
        !enabled -> Color(0xFF181A22).copy(alpha = 0.6f)
        isPrimary -> accentColor.copy(alpha = 0.20f)
        else -> Color(0xFF1B1D26)
    }
    val borderColor = if (isPrimary && enabled) {
        accentColor.copy(alpha = 0.48f)
    } else {
        Color.White.copy(alpha = 0.10f)
    }
    val contentTint = when {
        !enabled -> Color.White.copy(alpha = 0.35f)
        isPrimary -> accentColor
        else -> Color.White.copy(alpha = 0.92f)
    }
    Surface(
        shape = RoundedCornerShape(16.dp),
        color = bgColor,
        modifier = modifier
            .height(48.dp)
            .border(0.85.dp, borderColor, RoundedCornerShape(16.dp))
            .clip(RoundedCornerShape(16.dp))
            .oneUiClickable(enabled = enabled, pressedScale = 0.93f, onClick = onClick)
    ) {
        Row(
            modifier = Modifier.fillMaxSize(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(7.dp, Alignment.CenterHorizontally)
        ) {
            Icon(
                imageVector = icon,
                contentDescription = label,
                tint = contentTint,
                modifier = Modifier.size(18.dp)
            )
            Text(
                text = label,
                color = if (enabled) Color.White else Color.White.copy(alpha = 0.38f),
                fontSize = 13.sp,
                fontWeight = if (isPrimary) FontWeight.SemiBold else FontWeight.Medium,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun DualAxisSegmentToggle(
    leftLabel: String,
    rightLabel: String,
    isLeftSelected: Boolean,
    leftAccent: Color,
    rightAccent: Color,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    onSelectLeft: () -> Unit,
    onSelectRight: () -> Unit
) {
    val leftBg by animateColorAsState(
        targetValue = if (isLeftSelected) leftAccent.copy(alpha = 0.22f) else Color.Transparent,
        animationSpec = tween(160),
        label = "dualLeftBg"
    )
    val rightBg by animateColorAsState(
        targetValue = if (!isLeftSelected) rightAccent.copy(alpha = 0.22f) else Color.Transparent,
        animationSpec = tween(160),
        label = "dualRightBg"
    )
    Row(
        modifier = modifier
            .height(42.dp)
            .clip(RoundedCornerShape(14.dp))
            .background(Color(0xFF181A22))
            .border(0.75.dp, Color.White.copy(alpha = 0.10f), RoundedCornerShape(14.dp))
            .padding(3.dp),
        horizontalArrangement = Arrangement.spacedBy(3.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxHeight()
                .clip(RoundedCornerShape(11.dp))
                .background(leftBg)
                .then(
                    if (isLeftSelected) {
                        Modifier.border(0.8.dp, leftAccent.copy(alpha = 0.55f), RoundedCornerShape(11.dp))
                    } else Modifier
                )
                .oneUiClickable(enabled = enabled, pressedScale = 0.94f, onClick = onSelectLeft),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = leftLabel,
                color = if (isLeftSelected) Color.White else Color.White.copy(alpha = 0.60f),
                fontSize = 12.5.sp,
                fontWeight = if (isLeftSelected) FontWeight.SemiBold else FontWeight.Medium,
                maxLines = 1
            )
        }
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxHeight()
                .clip(RoundedCornerShape(11.dp))
                .background(rightBg)
                .then(
                    if (!isLeftSelected) {
                        Modifier.border(0.8.dp, rightAccent.copy(alpha = 0.55f), RoundedCornerShape(11.dp))
                    } else Modifier
                )
                .oneUiClickable(enabled = enabled, pressedScale = 0.94f, onClick = onSelectRight),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = rightLabel,
                color = if (!isLeftSelected) Color.White else Color.White.copy(alpha = 0.60f),
                fontSize = 12.5.sp,
                fontWeight = if (!isLeftSelected) FontWeight.SemiBold else FontWeight.Medium,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun RefineBrushSizeSlider(
    fraction: Float,
    accentColor: Color,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    onFractionChange: (Float) -> Unit,
    onAdjustingChanged: (Boolean) -> Unit
) {
    var trackWidthPx by remember { mutableFloatStateOf(1f) }
    val clamped = fraction.coerceIn(0f, 1f)
    Row(
        modifier = modifier
            .height(48.dp)
            .clip(RoundedCornerShape(14.dp))
            .background(Color(0xFF181A22))
            .border(0.75.dp, Color.White.copy(alpha = 0.10f), RoundedCornerShape(14.dp))
            .padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Box(
            modifier = Modifier
                .size(5.dp)
                .clip(CircleShape)
                .background(Color.White.copy(alpha = 0.55f))
        )
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxHeight()
                .onSizeChanged { trackWidthPx = it.width.toFloat().coerceAtLeast(1f) }
                .pointerInput(enabled) {
                    if (!enabled) return@pointerInput
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        down.consume()
                        onAdjustingChanged(true)
                        onFractionChange((down.position.x / trackWidthPx).coerceIn(0f, 1f))
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            if (!change.pressed) {
                                change.consume()
                                break
                            }
                            change.consume()
                            onFractionChange((change.position.x / trackWidthPx).coerceIn(0f, 1f))
                        }
                        onAdjustingChanged(false)
                    }
                },
            contentAlignment = Alignment.CenterStart
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(4.dp)
                    .clip(RoundedCornerShape(50))
                    .background(Color.White.copy(alpha = 0.16f))
            )
            Box(
                modifier = Modifier
                    .fillMaxWidth(clamped.coerceAtLeast(0.02f))
                    .height(4.dp)
                    .clip(RoundedCornerShape(50))
                    .background(accentColor)
            )
            val thumbSizeDp = 18.dp
            val thumbOffsetPx = with(LocalDensity.current) {
                ((trackWidthPx - thumbSizeDp.toPx()).coerceAtLeast(1f) * clamped).roundToInt()
            }
            Box(
                modifier = Modifier
                    .offset { IntOffset(thumbOffsetPx, 0) }
                    .size(thumbSizeDp)
                    .clip(CircleShape)
                    .background(Color.White)
                    .border(2.dp, accentColor, CircleShape)
            )
        }
        Box(
            modifier = Modifier
                .size(14.dp)
                .clip(CircleShape)
                .background(Color.White.copy(alpha = 0.72f))
        )
    }
}

private suspend fun copyCutoutPngToClipboard(context: Context, bitmap: Bitmap): Boolean = withContext(Dispatchers.IO) {
    runCatching {
        val dir = File(context.cacheDir, "shared_media").apply { mkdirs() }
        dir.listFiles { f -> f.name.startsWith("lumina_clip_") }
            ?.sortedByDescending { it.lastModified() }
            ?.drop(3)
            ?.forEach { runCatching { it.delete() } }

        val file = File(dir, "lumina_clip_${System.currentTimeMillis()}.png")
        FileOutputStream(file).use { out ->
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
        }
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        val clip = ClipData.newUri(context.contentResolver, "Lumina cutout", uri)
        withContext(Dispatchers.Main) {
            val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                ?: return@withContext false
            clipboard.setPrimaryClip(clip)
            true
        }
    }.getOrDefault(false)
}

private suspend fun shareCutoutPng(context: Context, bitmap: Bitmap): Boolean = withContext(Dispatchers.IO) {
    runCatching {
        val dir = File(context.cacheDir, "shared_media").apply { mkdirs() }
        val file = File(dir, "lumina_sticker_${System.currentTimeMillis()}.png")
        FileOutputStream(file).use { out ->
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
        }
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "image/png"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(intent, "Share cutout").apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        withContext(Dispatchers.Main) {
            context.startActivity(chooser)
        }
        true
    }.getOrDefault(false)
}

private suspend fun saveCutoutPngToGallery(
    context: Context,
    bitmap: Bitmap,
    baseName: String
): Boolean = withContext(Dispatchers.IO) {
    runCatching {
        val safeBase = baseName.replace(Regex("[^A-Za-z0-9_-]"), "_").take(32).ifBlank { "cutout" }
        val filename = "${safeBase}_sticker_${System.currentTimeMillis()}.png"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, filename)
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/LuminaGallery")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return@runCatching false
            resolver.openOutputStream(uri)?.use { out ->
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            } ?: return@runCatching false
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            true
        } else {
            @Suppress("DEPRECATION")
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
                "LuminaGallery"
            ).apply { mkdirs() }
            val outFile = File(dir, filename)
            FileOutputStream(outFile).use { out ->
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            }
            MediaScannerConnection.scanFile(context, arrayOf(outFile.absolutePath), arrayOf("image/png"), null)
            true
        }
    }.getOrDefault(false)
}
