package com.luminagallery.drive.ui.screens.editor

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Flip
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Rotate90DegreesCcw
import androidx.compose.material.icons.rounded.Rotate90DegreesCw
import androidx.compose.material.icons.rounded.ScreenRotation
import androidx.compose.material.icons.rounded.SwapVert
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.geometry.isSpecified
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.min
import kotlin.math.roundToInt

/** Room around the frame, so the handles can be grabbed and pulled outwards. */
internal val CROP_MARGIN = 26.dp

internal enum class CropTouch { NONE, HANDLE, PICTURE }

/** The part of the picture that fills the screen, and the room left around it in pixels. */
internal data class PictureView(val part: CropRectNorm, val margin: Float) {
    fun rect(viewW: Float, viewH: Float, imageRatio: Float): Rect = cropViewRect(part, viewW, viewH, imageRatio, margin)

    fun towards(to: PictureView, t: Float): PictureView {
        fun mix(a: Float, b: Float) = a + (b - a) * t
        return PictureView(
            CropRectNorm(
                mix(part.left, to.part.left), mix(part.top, to.part.top), mix(part.right, to.part.right), mix(part.bottom, to.part.bottom)
            ), mix(margin, to.margin)
        )
    }
}

@Stable
private class GlidingView(first: PictureView) {
    private val progress = Animatable(1f)
    private var from by mutableStateOf(first)
    private var to by mutableStateOf(first)
    val now: PictureView get() = if (progress.value == 1f) to else from.towards(to, progress.value)

    suspend fun glideTo(target: PictureView) {
        if (target == to && progress.value == 1f) return
        from = now
        to = target
        progress.snapTo(0f)
        progress.animateTo(1f, editorSpring())
    }

    fun jumpTo(target: PictureView) {
        from = target
        to = target
    }
}

/**
 * Glides to every new view, with two exceptions: the picture stays under a finger that is moving
 * it, and nothing moves while a handle is pulled. [key] changes when the picture itself does.
 */
@Composable
internal fun rememberPictureView(target: PictureView, touch: CropTouch, key: Any?): PictureView {
    val view = remember(key) { GlidingView(target) }
    if (touch == CropTouch.PICTURE) {
        SideEffect { view.jumpTo(target) }
        return target
    }
    LaunchedEffect(view, target, touch) {
        if (touch == CropTouch.NONE) view.glideTo(target)
    }
    return view.now
}

/**
 * Crop frame with eight handles, shared by photos and videos. Like on an iPhone the frame stays in
 * the middle: pull a handle to change its shape, or drag and pinch the picture underneath.
 */
@Composable
internal fun CropOverlay(
    picture: Rect,
    crop: CropRectNorm,
    imageWidth: Int,
    imageHeight: Int,
    aspect: CropAspect,
    landscape: Boolean,
    aligning: Boolean,
    onStart: () -> Unit,
    onTouch: (CropTouch) -> Unit,
    onCrop: (CropRectNorm) -> Unit
) {
    var touching by remember { mutableStateOf(CropTouch.NONE) }
    val active = touching != CropTouch.NONE
    val grid by animateFloatAsState(if (active || aligning) 0.6f else 0f, tween(160), label = "cropGrid")
    val shade by animateFloatAsState(if (active || aligning) 0.5f else 0.8f, tween(220), label = "cropShade")
    val imageRatio = imageWidth.toFloat() / imageHeight.coerceAtLeast(1)
    val rect by rememberUpdatedState(picture)
    val latest by rememberUpdatedState(crop)
    val locked by rememberUpdatedState(aspect.effectiveRatio(imageRatio, landscape)?.let { it / imageRatio })
    val start by rememberUpdatedState(onStart)
    val touch by rememberUpdatedState(onTouch)
    val commit by rememberUpdatedState(onCrop)

    Box(Modifier.fillMaxSize().semantics { contentDescription = "Crop frame" }) {
        Canvas(
            Modifier.fillMaxSize().pointerInput(Unit) {
                val reach = 28.dp.toPx()
                fun set(next: CropTouch) {
                    touching = next
                    touch(next)
                }
                awaitEachGesture {
                    val down = awaitFirstDown()
                    var now = latest
                    var handle = cropHandleAt(down.position, now.inside(rect), reach)
                    val before = now
                    var pulled = Offset.Zero
                    var travelled = 0f
                    var started = false
                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val fingers = event.changes.count { it.pressed }
                            if (fingers == 0) break
                            val pan = event.calculatePan()
                            travelled += pan.getDistance()
                            if (fingers >= 2) handle = null
                            if (!started) {
                                if (fingers < 2 && travelled < viewConfiguration.touchSlop / 2f) continue
                                started = true
                                start()
                            }
                            set(if (handle != null) CropTouch.HANDLE else CropTouch.PICTURE)
                            val grabbed = handle
                            if (grabbed != null) {
                                // From where it began, so a finger that went too far finds its handle again.
                                pulled += pan
                                now = applyCropDrag(before, grabbed, pulled.x / rect.width, pulled.y / rect.height, locked, minSize = MIN_CROP)
                            } else {
                                val zoom = event.calculateZoom()
                                val centre = event.calculateCentroid()
                                val frame = now.inside(rect)
                                if (fingers >= 2 && zoom != 1f && centre.isSpecified && frame.width > 1f) {
                                    now = zoomCrop(
                                        now, zoom, (centre.x - frame.left) / frame.width, (centre.y - frame.top) / frame.height
                                    )
                                }
                                now = applyCropDrag(now, CropHandle.MOVE, -pan.x / rect.width, -pan.y / rect.height, null)
                            }
                            event.changes.forEach { it.consume() }
                            commit(now)
                        }
                    } finally {
                        set(CropTouch.NONE)
                    }
                }
            }
        ) {
            val f = crop.inside(picture)
            val scrim = Color.Black.copy(alpha = shade)
            drawRect(scrim, Offset.Zero, Size(size.width, f.top.coerceAtLeast(0f)))
            drawRect(scrim, Offset(0f, f.bottom), Size(size.width, (size.height - f.bottom).coerceAtLeast(0f)))
            drawRect(scrim, Offset(0f, f.top), Size(f.left.coerceAtLeast(0f), f.height))
            drawRect(scrim, Offset(f.right, f.top), Size((size.width - f.right).coerceAtLeast(0f), f.height))

            drawRect(Color.White.copy(alpha = 0.9f), f.topLeft, f.size, style = Stroke(width = 1.4.dp.toPx()))
            val parts = if (aligning) 9 else 3
            for (step in 1 until parts) {
                val x = f.left + f.width * step / parts
                val y = f.top + f.height * step / parts
                drawLine(Color.White.copy(alpha = grid), Offset(x, f.top), Offset(x, f.bottom), 0.75.dp.toPx())
                drawLine(Color.White.copy(alpha = grid), Offset(f.left, y), Offset(f.right, y), 0.75.dp.toPx())
            }

            val stroke = 4.dp.toPx()
            fun bar(from: Offset, to: Offset) = drawLine(Color.White, from, to, stroke, StrokeCap.Round)
            val corner = min(22.dp.toPx(), min(f.width, f.height) / 3f)
            for ((x, dx) in listOf(f.left to corner, f.right to -corner)) {
                for ((y, dy) in listOf(f.top to corner, f.bottom to -corner)) {
                    bar(Offset(x, y), Offset(x + dx, y))
                    bar(Offset(x, y), Offset(x, y + dy))
                }
            }
            val edge = min(14.dp.toPx(), min(f.width, f.height) / 8f)
            for (y in listOf(f.top, f.bottom)) bar(Offset(f.center.x - edge, y), Offset(f.center.x + edge, y))
            for (x in listOf(f.left, f.right)) bar(Offset(x, f.center.y - edge), Offset(x, f.center.y + edge))
        }

        if (active) {
            val outW = ((crop.right - crop.left) * imageWidth).roundToInt().coerceAtLeast(1)
            val outH = ((crop.bottom - crop.top) * imageHeight).roundToInt().coerceAtLeast(1)
            Box(
                Modifier.align(Alignment.TopCenter).padding(top = 4.dp)
                    .background(Color.Black.copy(alpha = 0.72f), CircleShape).padding(horizontal = 10.dp, vertical = 4.dp)
            ) { Text("$outW × $outH", color = EditorAccent, fontSize = 11.sp, fontWeight = FontWeight.Bold) }
        }
    }
}

internal enum class AngleKind(val label: String, val limit: Float) {
    STRAIGHTEN("Straighten", 45f), VERTICAL("Vertical", 30f), HORIZONTAL("Horizontal", 30f)
}

/** Everything about the shape of a photo or video, with a name under every button. */
@Composable
internal fun CropPanel(
    angle: (AngleKind) -> Float,
    kinds: List<AngleKind>,
    onAngle: (AngleKind, Float) -> Unit,
    aspect: CropAspect,
    landscape: Boolean,
    onAspect: (CropAspect, Boolean) -> Unit,
    edited: Boolean,
    mirrored: Boolean,
    checkpoint: () -> Unit,
    onDialing: (Boolean) -> Unit,
    onAuto: (() -> Unit)?,
    onLeft: () -> Unit,
    onRight: () -> Unit,
    onMirror: () -> Unit,
    onFlip: (() -> Unit)?,
    onReset: () -> Unit
) {
    var kind by remember { mutableStateOf(AngleKind.STRAIGHTEN) }
    var turning by remember { mutableStateOf(false) }
    val calm by animateFloatAsState(if (turning) 0.15f else 1f, label = "cropCalm")

    AngleRuler(
        kind.label, angle(kind), kind.limit, checkpoint = checkpoint,
        onDragging = { turning = it; onDialing(it) }
    ) { onAngle(kind, it) }
    Column(Modifier.fillMaxWidth().graphicsLayer { alpha = calm }, verticalArrangement = Arrangement.spacedBy(8.dp)) {
        if (kinds.size > 1) {
            SegmentedPill(
                kinds, kind, { it.label }, Modifier.fillMaxWidth().padding(horizontal = 18.dp),
                edited = { kotlin.math.abs(angle(it)) >= 0.05f }
            ) { kind = it }
        }
        Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp)) {
            val slot = Modifier.weight(1f)
            if (onAuto != null) ActionTile("Auto", Icons.Rounded.AutoAwesome, slot, description = "Straighten automatically", onClick = onAuto)
            ActionTile("Left", Icons.Rounded.Rotate90DegreesCcw, slot, description = "Rotate left", onClick = onLeft)
            ActionTile("Right", Icons.Rounded.Rotate90DegreesCw, slot, description = "Rotate right", onClick = onRight)
            ActionTile("Mirror", Icons.Rounded.Flip, slot, active = mirrored, onClick = onMirror)
            if (onFlip != null) ActionTile("Flip", Icons.Rounded.SwapVert, slot, description = "Flip upside down", onClick = onFlip)
            ActionTile("Reset", Icons.Rounded.Refresh, slot, enabled = edited, description = "Reset crop", onClick = onReset)
        }
        RatioStrip(aspect, landscape, onAspect)
    }
}

/** Ratios as little frames, because a shape says more than two numbers. */
@Composable
private fun RatioStrip(aspect: CropAspect, landscape: Boolean, onAspect: (CropAspect, Boolean) -> Unit) {
    Row(
        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 14.dp).selectableGroup(),
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        val turns = aspect != CropAspect.FREE && aspect != CropAspect.SQUARE
        val spin by animateFloatAsState(if (landscape) 90f else 0f, editorSpring(), label = "ratioSpin")
        Column(
            Modifier.width(58.dp).height(58.dp).clip(RoundedCornerShape(14.dp))
                .selectable(false, enabled = turns, role = Role.Button) { onAspect(aspect, !landscape) }
                .semantics { contentDescription = if (landscape) "Switch to upright" else "Switch to sideways" },
            horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center
        ) {
            val ink = if (turns) Color.White else Color(0xFF59616C)
            Icon(Icons.Rounded.ScreenRotation, null, tint = ink, modifier = Modifier.size(22.dp).rotate(spin))
            Text(if (landscape) "Wide" else "Tall", color = ink, fontSize = 11.sp, lineHeight = 15.sp)
        }
        CropAspect.entries.forEach { item ->
            val on = item == aspect
            val ink by animateColorAsState(if (on) EditorAccent else Color(0xFFC4CAD2), label = "ratioInk")
            val fill by animateColorAsState(if (on) EditorAccent.copy(alpha = 0.16f) else EditorCardBg, label = "ratioFill")
            val shape = RoundedCornerShape(14.dp)
            Column(
                Modifier.width(58.dp).height(58.dp).clip(shape)
                    .selectable(on, role = Role.RadioButton) { onAspect(item, landscape) }
                    .background(fill).border(1.dp, if (on) EditorAccent.copy(alpha = 0.5f) else EditorHairline, shape),
                horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(3.dp, Alignment.CenterVertically)
            ) {
                Canvas(Modifier.size(24.dp)) {
                    val base = item.ratio?.takeIf { it > 0f } ?: 0.8f
                    val ratio = if (landscape) 1f / base else base
                    val w = if (ratio >= 1f) size.width else size.width * ratio
                    val h = if (ratio >= 1f) size.height / ratio else size.height
                    drawRoundRect(
                        ink, Offset((size.width - w) / 2f, (size.height - h) / 2f), Size(w, h), CornerRadius(3.dp.toPx()),
                        style = Stroke(
                            1.8.dp.toPx(),
                            pathEffect = if (item == CropAspect.FREE) PathEffect.dashPathEffect(floatArrayOf(3.dp.toPx(), 2.5.dp.toPx())) else null
                        )
                    )
                }
                Text(
                    item.displayLabel(landscape), color = ink, maxLines = 1, lineHeight = 13.sp,
                    fontSize = (10.5f / maxOf(1f, LocalDensity.current.fontScale / 1.1f)).sp,
                    fontWeight = if (on) FontWeight.Bold else FontWeight.Medium
                )
            }
        }
    }
}
