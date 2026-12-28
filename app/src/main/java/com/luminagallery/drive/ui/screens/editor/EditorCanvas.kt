package com.luminagallery.drive.ui.screens.editor

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.geometry.isSpecified
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

internal const val MAX_CANVAS_ZOOM = 8f

/** Keeps the photo's edges from being dragged into view when it is larger than the screen. */
internal fun clampCanvasPan(offset: Offset, scale: Float, viewport: Size, content: Size): Offset {
    val maxX = ((content.width * scale - viewport.width) / 2f).coerceAtLeast(0f)
    val maxY = ((content.height * scale - viewport.height) / 2f).coerceAtLeast(0f)
    return Offset(offset.x.coerceIn(-maxX, maxX), offset.y.coerceIn(-maxY, maxY))
}

/** Pan for a new zoom level that leaves the point under the fingers exactly where it was. */
internal fun panForZoomAt(focus: Offset, viewport: Size, offset: Offset, from: Float, to: Float): Offset {
    val fromCenter = focus - Offset(viewport.width / 2f, viewport.height / 2f)
    return fromCenter - (fromCenter - offset) * (to / from)
}

/** Zoom and pan of the photo. Shared by every editor tab, so zoom survives switching tools. */
@Stable
internal class CanvasView {
    var scale by mutableFloatStateOf(1f)
        private set
    var offset by mutableStateOf(Offset.Zero)
        private set
    var viewport by mutableStateOf(Size.Zero)
    var content by mutableStateOf(Size.Zero)
    private var settling: Job? = null

    val zoomed: Boolean get() = scale > 1.02f

    fun transform(focus: Offset, pan: Offset, zoom: Float) {
        // Two fingers landing in the same frame have no shared centre yet.
        if (!focus.isSpecified || viewport.width <= 0f) return
        settling?.cancel()
        // Slightly past the limits, so the edge feels elastic. settle() springs it back.
        val next = (scale * zoom).coerceIn(0.82f, MAX_CANVAS_ZOOM * 1.15f)
        val moved = panForZoomAt(focus, viewport, offset, scale, next) + pan
        scale = next
        offset = if (next <= 1f) moved * 0.35f else clampCanvasPan(moved, next, viewport, content)
    }

    fun settle(scope: CoroutineScope) {
        if (scale < 1.02f) animateTo(scope, 1f, Offset.Zero)
        else if (scale > MAX_CANVAS_ZOOM) animateTo(scope, MAX_CANVAS_ZOOM, offset * (MAX_CANVAS_ZOOM / scale))
    }

    fun toggleZoom(scope: CoroutineScope, focus: Offset) {
        if (zoomed) animateTo(scope, 1f, Offset.Zero)
        else animateTo(scope, 2.6f, panForZoomAt(focus, viewport, offset, scale, 2.6f))
    }

    fun animateTo(scope: CoroutineScope, target: Float, pan: Offset) {
        settling?.cancel()
        val fromScale = scale
        val fromPan = offset
        val toPan = if (target <= 1f) Offset.Zero else clampCanvasPan(pan, target, viewport, content)
        if (fromScale == target && fromPan == toPan) return
        settling = scope.launch {
            Animatable(0f).animateTo(1f, spring(dampingRatio = 0.86f, stiffness = Spring.StiffnessMediumLow)) {
                scale = fromScale + (target - fromScale) * value
                offset = fromPan + (toPan - fromPan) * value
            }
        }
    }

    fun reset() {
        settling?.cancel()
        scale = 1f
        offset = Offset.Zero
    }
}

/**
 * Two fingers always zoom and pan, in every tool. They are read before the tool sees them, so
 * starting a pinch cancels a half-made brush stroke instead of painting with it.
 *
 * While [browsing] (no tool owns single touches) one finger pans a zoomed photo, a double tap
 * zooms, and holding shows the original until release.
 */
internal fun Modifier.canvasGestures(
    view: CanvasView,
    enabled: Boolean,
    browsing: Boolean,
    scope: CoroutineScope,
    onHold: (Boolean) -> Unit
): Modifier = pointerInput(view, enabled, browsing) {
    if (!enabled) return@pointerInput
    var lastTapAt = 0L
    var lastTap = Offset.Zero
    awaitEachGesture {
        val down = awaitFirstDown(requireUnconsumed = false, pass = PointerEventPass.Initial)
        val slop = viewConfiguration.touchSlop
        var travelled = Offset.Zero
        var moved = false
        var pinching = false
        var holding = false
        var last = down.uptimeMillis
        try {
            while (true) {
                val waitForHold = browsing && !moved && !pinching && !holding
                val event = if (waitForHold) {
                    val left = viewConfiguration.longPressTimeoutMillis - (last - down.uptimeMillis)
                    if (left <= 0) null else withTimeoutOrNull(left) { awaitPointerEvent(PointerEventPass.Initial) }
                } else awaitPointerEvent(PointerEventPass.Initial)
                if (event == null) {
                    holding = true
                    onHold(true)
                    continue
                }
                last = event.changes.maxOf { it.uptimeMillis }
                val pressed = event.changes.count { it.pressed }
                if (pressed >= 2 && !holding) {
                    pinching = true
                    view.transform(event.calculateCentroid(), event.calculatePan(), event.calculateZoom())
                    event.changes.forEach { it.consume() }
                } else if (pinching) {
                    // The finger that stays down after a pinch must not start drawing.
                    event.changes.forEach { it.consume() }
                } else if (browsing && !holding && pressed == 1) {
                    val pan = event.calculatePan()
                    travelled += pan
                    if (travelled.getDistance() > slop) moved = true
                    if (moved && view.zoomed) {
                        view.transform(event.calculateCentroid(), pan, 1f)
                        event.changes.forEach { it.consume() }
                    }
                }
                if (pressed == 0) break
            }
        } finally {
            if (holding) onHold(false)
        }
        if (pinching) view.settle(scope)
        else if (browsing && !moved && !holding) {
            val near = (down.position - lastTap).getDistance() < slop * 6
            if (near && down.uptimeMillis - lastTapAt < viewConfiguration.doubleTapTimeoutMillis) {
                view.toggleZoom(scope, down.position)
                lastTapAt = 0L
            } else {
                lastTapAt = last
                lastTap = down.position
            }
        }
    }
}
