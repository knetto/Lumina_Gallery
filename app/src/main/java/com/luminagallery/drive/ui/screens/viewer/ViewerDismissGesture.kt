package com.luminagallery.drive.ui.screens.viewer

import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animate
import androidx.compose.animation.core.spring
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.util.VelocityTracker
import androidx.compose.ui.input.pointer.util.addPointerInputChange
import androidx.compose.ui.unit.dp
import com.luminagallery.drive.ui.components.SYSTEM_EDGE_BACK_GUARD_DP
import com.luminagallery.drive.ui.components.isInSystemEdgeBackZone
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlin.math.abs

@Stable
internal class ViewerDismissDrag {
    var offsetX by mutableFloatStateOf(0f)
        private set

    var offsetPx by mutableFloatStateOf(0f)
        private set

    private var returnAnimation: Job? = null

    fun progress(viewportHeightPx: Float): Float =
        (offsetPx / (viewportHeightPx * 0.36f).coerceAtLeast(1f)).coerceIn(0f, 1f)

    fun scale(viewportHeightPx: Float): Float = 1f - 0.24f * progress(viewportHeightPx)

    fun backdropAlpha(viewportHeightPx: Float): Float = 1f - 0.8f * progress(viewportHeightPx)

    /** Smooth Apple Photos / HyperOS rounded corner radius (in px) as the photo pulls off full screen. */
    fun cornerRadiusPx(viewportHeightPx: Float, density: Float): Float =
        20f * density * progress(viewportHeightPx)

    fun transform(rect: Rect, viewportCenter: Offset): Rect {
        val scale = scale(viewportCenter.y * 2f)
        val shift = Offset(offsetX, offsetPx)
        return Rect(
            topLeft = viewportCenter + (rect.topLeft - viewportCenter) * scale + shift,
            bottomRight = viewportCenter + (rect.bottomRight - viewportCenter) * scale + shift
        )
    }

    fun start() {
        returnAnimation?.cancel()
    }

    fun dragBy(deltaX: Float, deltaY: Float) {
        val nextY = (offsetPx + deltaY).coerceAtLeast(0f)
        offsetPx = nextY
        offsetX = if (nextY > 0.5f) offsetX + deltaX * 0.86f else 0f
    }

    fun settle(scope: CoroutineScope, velocityX: Float = 0f, velocityY: Float = 0f) {
        if (offsetPx == 0f && offsetX == 0f) return
        returnAnimation?.cancel()
        returnAnimation = scope.launch {
            val springSpec = spring<Float>(
                dampingRatio = Spring.DampingRatioNoBouncy,
                stiffness = Spring.StiffnessMediumLow
            )
            launch {
                animate(
                    initialValue = offsetPx,
                    targetValue = 0f,
                    initialVelocity = velocityY.coerceIn(-2_000f, 0f),
                    animationSpec = springSpec
                ) { value, _ ->
                    offsetPx = value.coerceAtLeast(0f)
                }
            }
            launch {
                animate(
                    initialValue = offsetX,
                    targetValue = 0f,
                    initialVelocity = velocityX.coerceIn(-2_000f, 2_000f),
                    animationSpec = springSpec
                ) { value, _ ->
                    offsetX = value
                }
            }
        }
    }
}

/**
 * The pager and media receive pointer events first, so horizontal paging and pinch zoom
 * can take ownership before this parent handles a single-finger vertical gesture.
 */
internal fun Modifier.viewerVerticalGestures(
    drag: ViewerDismissDrag,
    scope: CoroutineScope,
    canStart: () -> Boolean,
    canDismiss: () -> Boolean,
    onDismiss: () -> Unit,
    onDetails: () -> Unit
): Modifier = pointerInput(drag) {
    val edgeGuardPx = SYSTEM_EDGE_BACK_GUARD_DP.dp.toPx()
    awaitEachGesture {
        val down = awaitFirstDown(requireUnconsumed = false)
        if (!canStart()) return@awaitEachGesture
        if (isInSystemEdgeBackZone(down.position.x, size.width.toFloat(), edgeGuardPx)) {
            return@awaitEachGesture
        }

        val velocity = VelocityTracker().apply { addPointerInputChange(down) }
        var direction = 0
        var detailsDistance = 0f
        var released = false
        var releaseVelocityX = 0f
        var releaseVelocityY = 0f
        var lastMoveTime = down.uptimeMillis

        try {
            while (true) {
                val event = awaitPointerEvent()
                val change = event.changes.firstOrNull { it.id == down.id } ?: break
                if (event.changes.any { it.id != down.id && it.pressed }) break
                if (!change.pressed) {
                    released = !change.isConsumed
                    if (released && direction > 0 && change.uptimeMillis - lastMoveTime <= 64L) {
                        val v = velocity.calculateVelocity()
                        releaseVelocityX = v.x
                        releaseVelocityY = v.y
                    }
                    break
                }
                if (change.isConsumed) break
                velocity.addPointerInputChange(change)
                val delta = change.position - change.previousPosition
                if (delta != Offset.Zero) lastMoveTime = change.uptimeMillis

                if (direction == 0) {
                    val travel = change.position - down.position
                    if (abs(travel.y) <= viewConfiguration.touchSlop) continue
                    if (abs(travel.y) < abs(travel.x) * 1.25f) break
                    if (travel.y > 0f && !canDismiss()) break
                    direction = if (travel.y > 0f) 1 else -1
                    if (direction > 0) drag.start()
                }

                change.consume()
                if (direction > 0) {
                    drag.dragBy(delta.x, delta.y)
                } else {
                    detailsDistance -= delta.y
                    if (detailsDistance >= 64.dp.toPx()) {
                        onDetails()
                        break
                    }
                }
            }
        } finally {
            if (direction > 0) {
                if (released && canDismiss() &&
                    shouldDismissViewer(drag.offsetPx / density, releaseVelocityY / density, size.height / density)
                ) {
                    onDismiss()
                } else {
                    drag.settle(scope, releaseVelocityX, releaseVelocityY)
                }
            } else if (released && detailsDistance >= 36.dp.toPx()) {
                onDetails()
            }
        }
    }
}

internal fun shouldDismissViewer(
    distanceDp: Float,
    velocityDpPerSecond: Float,
    viewportHeightDp: Float
): Boolean {
    val threshold = (viewportHeightDp * 0.16f).coerceAtLeast(84f)
    if (velocityDpPerSecond < -850f) return false
    return distanceDp >= threshold ||
        (distanceDp >= 24f && velocityDpPerSecond >= 850f && distanceDp + velocityDpPerSecond * 0.12f >= threshold)
}
