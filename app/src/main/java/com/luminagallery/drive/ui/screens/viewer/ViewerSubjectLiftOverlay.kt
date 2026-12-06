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
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.LinearOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material3.Icon
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.Paint
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.data.repository.ai.LiftedSubjectCutout
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.PI
import kotlin.math.roundToInt
import kotlin.math.sin

internal data class SubjectLiftRequest(
    val item: MediaItem,
    val tapNormX: Float?,
    val tapNormY: Float?,
    val requestId: Long = System.nanoTime()
)

/**
 * Pure-Kotlin geometry math for the Samsung One UI-style in-place Lift Subject overlay
 * (100% deterministic & JVM unit-testable).
 */
internal object SubjectLiftOverlayGeometry {

    /**
     * Resolves the authoritative on-screen `ContentScale.Fit` image rect for a lifted cutout.
     *
     * When a cloud/Drive portrait photo's full-resolution JPEG is still streaming while the user
     * holds a subject, metadata (`effectiveWidth / effectiveHeight`) can temporarily disagree with
     * the actual EXIF-oriented bitmap decoded by [LiftedSubjectCutout]. Computing the fitted rect
     * directly from [sourceAspectRatio] inside `[viewportWidthPx x viewportHeightPx]` guarantees
     * the cutout NEVER squashes vertically or shifts off its true pixel position!
     */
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

    /**
     * Computes a refined lift pop scale tailored to the subject's screen proportion:
     * smaller objects (mug, pet, shoe) lift higher (`~1.095x`), while large close-up portraits
     * lift gently (`~1.032x`) so edges never clip awkwardly out of frame.
     */
    fun computeLiftScale(cropBox: PersonMemoryEngine.FaceBox): Float {
        val maxSpan = maxOf(cropBox.width, cropBox.height).coerceIn(0.05f, 1f)
        val t = ((maxSpan - 0.22f) / 0.65f).coerceIn(0f, 1f)
        return 1.095f - t * (1.095f - 1.032f)
    }

    /**
     * Places the floating Samsung action capsule cleanly above the lifted subject when room allows,
     * falling back below the subject or into the safe lower anchor so it never clips off-screen or
     * overlaps system status/navigation bars.
     */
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
}

/**
 * Samsung One UI Gallery-inspired in-place **Lift Subject** overlay:
 *  - Keeps the live photo fully visible in place (softly dimming the background behind the lifted
 *    object instead of jumping to a dark checkerboard modal).
 *  - Shows an immediate luminous touch ripple right under the user's finger while EdgeSAM 3x
 *    segments the exact object being held.
 *  - Plays a signature iridescent diagonal light shine across the cutout + glowing liquid-light
 *    perimeter sweep while elastically lifting the object off the photo with a realistic 3D
 *    silhouette drop shadow.
 *  - Offers a minimal Samsung floating pill (`Copy` · `Share` · `Save` · `Sticker`), playful
 *    drag-to-float on the lifted cutout, and instant re-lifting if the user holds a different
 *    object anywhere else in the photo!
 */
@Composable
internal fun ViewerSubjectLiftOverlay(
    request: SubjectLiftRequest,
    imageRect: Rect,
    viewportWidthPx: Float,
    viewportHeightPx: Float,
    onLiftAtNewPoint: (normX: Float, normY: Float) -> Unit,
    onCompletedMessage: (String) -> Unit,
    onDismiss: () -> Unit
) {
    val context = LocalContext.current
    val container = LocalAppContainer.current
    val haptic = LocalHapticFeedback.current
    val density = LocalDensity.current
    val scope = rememberCoroutineScope()

    var cutout by remember(request.requestId) { mutableStateOf<LiftedSubjectCutout?>(null) }
    var useStickerOutline by remember(request.requestId) { mutableStateOf(false) }
    var isDismissing by remember(request.requestId) { mutableStateOf(false) }
    var isActionBusy by remember(request.requestId) { mutableStateOf(false) }
    var isDraggingCutout by remember(request.requestId) { mutableStateOf(false) }
    var measuredPillSize by remember { mutableStateOf(IntSize.Zero) }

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
                launch { actionBarAnim.animateTo(0f, tween(120, easing = FastOutSlowInEasing)) }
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
        dismissAnimated()
    }

    LaunchedEffect(useStickerOutline, request.requestId) {
        stickerBlendAnim.animateTo(
            targetValue = if (useStickerOutline) 1f else 0f,
            animationSpec = tween(durationMillis = 200, easing = FastOutSlowInEasing)
        )
    }

    LaunchedEffect(request.requestId) {
        // Gentle hint of dim only if first scan; if switching objects keep smooth scrim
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
            bgScrimAnim.animateTo(0.52f, tween(300, easing = FastOutSlowInEasing))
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
            delay(130L)
            if (!isDismissing) {
                actionBarAnim.animateTo(
                    targetValue = 1f,
                    animationSpec = spring(
                        dampingRatio = 0.78f,
                        stiffness = 420f
                    )
                )
            }
        }
    }

    val activeCutout = cutout
    val cleanImg = remember(activeCutout) { activeCutout?.cleanBitmap?.asImageBitmap() }
    val stickerImg = remember(activeCutout) { activeCutout?.stickerBitmap?.asImageBitmap() }
    val alphaMaskImg = remember(activeCutout) { activeCutout?.alphaMaskBitmap?.asImageBitmap() }
    val edgeGlowImg = remember(activeCutout) { activeCutout?.edgeGlowBitmap?.asImageBitmap() }

    val effectiveImageRect = remember(activeCutout, imageRect, viewportWidthPx, viewportHeightPx) {
        val srcAspect = activeCutout?.sourceAspectRatio ?: 0f
        SubjectLiftOverlayGeometry.computeAlignedImageRect(
            imageRect = imageRect,
            sourceAspectRatio = srcAspect,
            viewportWidthPx = viewportWidthPx,
            viewportHeightPx = viewportHeightPx
        )
    }

    val baseCutoutRect = remember(activeCutout, effectiveImageRect) {
        activeCutout?.let { FaceOverlayGeometry.mapNormalizedBoxToScreen(it.cropBox, effectiveImageRect) }
    }

    val statusTopPx = WindowInsets.statusBars.getTop(density).toFloat()
    val topSafePx = statusTopPx + with(density) { 14.dp.toPx() }
    val bottomSafePx = (viewportHeightPx - with(density) { 14.dp.toPx() }).coerceAtLeast(topSafePx + 64f)
    val gapPx = with(density) { 16.dp.toPx() }
    val sideMarginPx = with(density) { 14.dp.toPx() }
    val liftYMaxPx = with(density) { 4.dp.toPx() }
    val shadowY1Px = with(density) { 7.dp.toPx() }
    val shadowY2Px = with(density) { 15.dp.toPx() }
    val rippleMinPx = with(density) { 16.dp.toPx() }
    val rippleMaxPx = with(density) { 94.dp.toPx() }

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

    Box(
        modifier = Modifier
            .fillMaxSize()
            .pointerInput(request.requestId, effectiveImageRect, activeCutout, baseCutoutRect, isDismissing) {
                detectTapGestures(
                    onTap = { tapOffset ->
                        if (isDismissing) return@detectTapGestures
                        val curCutout = activeCutout
                        val curRect = baseCutoutRect
                        if (curCutout != null && curRect != null &&
                            tapOffset.x in curRect.left..curRect.right &&
                            tapOffset.y in curRect.top..curRect.bottom &&
                            curRect.width > 1f && curRect.height > 1f
                        ) {
                            val bmp = if (useStickerOutline) curCutout.stickerBitmap else curCutout.cleanBitmap
                            if (!bmp.isRecycled && bmp.width > 0 && bmp.height > 0) {
                                val px = (((tapOffset.x - curRect.left) / curRect.width) * (bmp.width - 1))
                                    .roundToInt().coerceIn(0, bmp.width - 1)
                                val py = (((tapOffset.y - curRect.top) / curRect.height) * (bmp.height - 1))
                                    .roundToInt().coerceIn(0, bmp.height - 1)
                                val alpha = (bmp.getPixel(px, py) ushr 24) and 0xFF
                                if (alpha >= 48) return@detectTapGestures
                            }
                        }
                        dismissAnimated()
                    },
                    onLongPress = { pressOffset ->
                        if (!isDismissing) {
                            val norm = FaceOverlayGeometry.mapScreenTapToNormalized(pressOffset, effectiveImageRect)
                            if (norm != null) {
                                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                onLiftAtNewPoint(norm.x, norm.y)
                            }
                        }
                    }
                )
            }
    ) {
        // 1. Live in-place canvas: dimmed background + touch shine ripple OR lifted glowing cutout
        Canvas(modifier = Modifier.fillMaxSize()) {
            // Softly dim the original photo behind the lifted object (photo stays fully visible!)
            val scrim = bgScrimAnim.value
            if (scrim > 0.002f) {
                drawRect(color = Color.Black.copy(alpha = scrim))
            }

            val hasLiveBitmaps = activeCutout != null &&
                !activeCutout.cleanBitmap.isRecycled &&
                !activeCutout.stickerBitmap.isRecycled &&
                !activeCutout.alphaMaskBitmap.isRecycled &&
                !activeCutout.edgeGlowBitmap.isRecycled
            if (!hasLiveBitmaps || baseCutoutRect == null || cleanImg == null || alphaMaskImg == null || edgeGlowImg == null) {
                // Phase 1: Samsung luminous finger shine ripple while EdgeSAM analyzes the held object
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

            // Phase 2: Pixel-aligned lifted cutout with 3D silhouette shadow + Samsung shine sweep!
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

            // 2A. Realistic multi-layer 3D silhouette drop shadow (exact object shape, zero boxy shadow!)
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

            // 2B. Crisp high-res cutout bitmap + buttery smooth crossfade into die-cut vinyl sticker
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

            // 2C. Signature Samsung liquid-light shine sweep across the cutout + iridescent rim glow!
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

            // Crisp iridescent glowing contour (bright white surge during shine, gentle pearl shimmer after)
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
        }

        // 2. Interactive draggable hit box over the lifted subject (playful Samsung drag-to-float!)
        if (activeCutout != null && baseCutoutRect != null && !isDismissing) {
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
                    .pointerInput(request.requestId) {
                        detectDragGestures(
                            onDragStart = {
                                isDraggingCutout = true
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            },
                            onDragEnd = {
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
                            },
                            onDragCancel = {
                                isDraggingCutout = false
                                scope.launch {
                                    launch { dragOffsetX.animateTo(0f, spring(stiffness = 380f)) }
                                    dragOffsetY.animateTo(0f, spring(stiffness = 380f))
                                }
                            },
                            onDrag = { change, dragAmount ->
                                change.consume()
                                scope.launch {
                                    dragOffsetX.snapTo(dragOffsetX.value + dragAmount.x)
                                    dragOffsetY.snapTo(dragOffsetY.value + dragAmount.y)
                                }
                            }
                        )
                    }
            )
        }

        // 3. Minimal Samsung One UI Floating Action Pill (Copy · Share · Save · Sticker)
        if (activeCutout != null && baseCutoutRect != null && actionBarAnim.value > 0.01f) {
            val estPillW = if (measuredPillSize.width > 0) measuredPillSize.width.toFloat() else with(density) { 268.dp.toPx() }
            val estPillH = if (measuredPillSize.height > 0) measuredPillSize.height.toFloat() else with(density) { 64.dp.toPx() }
            val liftedVisualRect = Rect(
                left = baseCutoutRect.left + dragOffsetX.value,
                top = baseCutoutRect.top + dragOffsetY.value - liftYMaxPx * liftElevationAnim.value,
                right = baseCutoutRect.right + dragOffsetX.value,
                bottom = baseCutoutRect.bottom + dragOffsetY.value - liftYMaxPx * liftElevationAnim.value
            )
            val pillAnchor = SubjectLiftOverlayGeometry.computeActionBarOffset(
                cutoutRect = liftedVisualRect,
                pillWidthPx = estPillW,
                pillHeightPx = estPillH,
                viewportWidthPx = viewportWidthPx,
                viewportHeightPx = viewportHeightPx,
                topSafePx = topSafePx,
                bottomSafePx = bottomSafePx,
                gapPx = gapPx,
                sideMarginPx = sideMarginPx
            )
            val barProgress = actionBarAnim.value
            val activeExportBitmap = if (useStickerOutline) activeCutout.stickerBitmap else activeCutout.cleanBitmap

            Surface(
                shape = RoundedCornerShape(26.dp),
                color = Color(0xEB181B22),
                shadowElevation = 14.dp,
                modifier = Modifier
                    .offset {
                        IntOffset(
                            pillAnchor.x.roundToInt(),
                            (pillAnchor.y + (1f - barProgress) * with(density) { 10.dp.toPx() }).roundToInt()
                        )
                    }
                    .onSizeChanged { measuredPillSize = it }
                    .graphicsLayer {
                        alpha = barProgress.coerceIn(0f, 1f)
                        val sc = 0.88f + 0.12f * barProgress
                        scaleX = sc
                        scaleY = sc
                    }
                    .border(
                        width = 0.85.dp,
                        color = Color.White.copy(alpha = 0.18f),
                        shape = RoundedCornerShape(26.dp)
                    )
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
                    horizontalArrangement = Arrangement.spacedBy(2.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    SamsungLiftPillButton(
                        icon = Icons.Rounded.ContentCopy,
                        label = "Copy",
                        enabled = !isActionBusy && !isDismissing,
                        onClick = {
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
                    )
                    SamsungLiftPillButton(
                        icon = Icons.Rounded.Share,
                        label = "Share",
                        enabled = !isActionBusy && !isDismissing,
                        onClick = {
                            isActionBusy = true
                            scope.launch {
                                val ok = shareCutoutPng(context, activeExportBitmap)
                                isActionBusy = false
                                if (!ok) {
                                    onCompletedMessage("Could not share PNG cutout")
                                }
                            }
                        }
                    )
                    SamsungLiftPillButton(
                        icon = Icons.Rounded.Download,
                        label = "Save",
                        enabled = !isActionBusy && !isDismissing,
                        onClick = {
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
                    )
                    SamsungLiftPillButton(
                        icon = Icons.Rounded.AutoAwesome,
                        label = "Sticker",
                        selected = useStickerOutline,
                        enabled = !isActionBusy && !isDismissing,
                        onClick = {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            useStickerOutline = !useStickerOutline
                        }
                    )
                }
            }
        }
    }
}

@Composable
private fun SamsungLiftPillButton(
    icon: ImageVector,
    label: String,
    selected: Boolean = false,
    enabled: Boolean = true,
    onClick: () -> Unit
) {
    val bgColor = if (selected) Color.White.copy(alpha = 0.16f) else Color.Transparent
    val contentTint = when {
        !enabled -> Color.White.copy(alpha = 0.38f)
        selected -> Color(0xFF9AD8FF)
        else -> Color.White
    }
    Surface(
        shape = RoundedCornerShape(20.dp),
        color = bgColor,
        modifier = Modifier
            .clip(RoundedCornerShape(20.dp))
            .clickable(enabled = enabled, onClick = onClick)
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 13.dp, vertical = 7.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(3.dp)
        ) {
            Icon(
                imageVector = icon,
                contentDescription = label,
                tint = contentTint,
                modifier = Modifier.size(19.dp)
            )
            Text(
                text = label,
                color = contentTint.copy(alpha = if (selected) 1f else 0.90f),
                fontSize = 11.sp,
                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                maxLines = 1
            )
        }
    }
}

private suspend fun copyCutoutPngToClipboard(context: Context, bitmap: Bitmap): Boolean = withContext(Dispatchers.IO) {
    runCatching {
        val dir = File(context.cacheDir, "shared_media").apply { mkdirs() }
        // Clean up older temporary clipboard cutouts so cache stays lean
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
