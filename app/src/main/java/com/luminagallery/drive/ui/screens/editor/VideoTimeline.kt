package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChange
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.setProgress
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.roundToLong

internal enum class TimelineGrip { START, END, PLAYHEAD }

/** Which part of the strip a finger is after. Handles win over the playhead, the nearer one first. */
internal fun timelineGripAt(x: Float, startX: Float, endX: Float, outer: Float, inner: Float): TimelineGrip {
    val onStart = x in startX - outer..startX + inner
    val onEnd = x in endX - inner..endX + outer
    return when {
        onStart && onEnd -> if (x <= (startX + endX) / 2f) TimelineGrip.START else TimelineGrip.END
        onStart -> TimelineGrip.START
        onEnd -> TimelineGrip.END
        else -> TimelineGrip.PLAYHEAD
    }
}

/**
 * Play button, frames of the whole video and two handles around the part that stays.
 * Holding still while dragging slows the drag down for exact cuts.
 */
@Composable
internal fun VideoTimeline(
    frames: List<Bitmap?>,
    durationMs: Long,
    startMs: Long,
    endMs: Long,
    parts: List<VideoPart>,
    positionMs: () -> Long,
    playing: Boolean,
    enabled: Boolean,
    onPlay: () -> Unit,
    onGrab: (TimelineGrip) -> Unit,
    onMove: (TimelineGrip, Long) -> Unit,
    onRelease: (TimelineGrip) -> Unit
) {
    val haptic = LocalHapticFeedback.current
    val density = LocalDensity.current
    val grabbed = remember { mutableStateOf<TimelineGrip?>(null) }
    var fine by remember { mutableStateOf(false) }
    val start by rememberUpdatedState(startMs)
    val end by rememberUpdatedState(endMs)
    val grab by rememberUpdatedState(onGrab)
    val move by rememberUpdatedState(onMove)
    val release by rememberUpdatedState(onRelease)

    Row(
        Modifier.fillMaxWidth().padding(start = 6.dp, end = 10.dp, top = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        PlayButton(playing, enabled, 48.dp, onPlay)
        BoxWithConstraints(Modifier.weight(1f).height(52.dp)) {
            val inset = with(density) { HANDLE.toPx() }
            val track = (constraints.maxWidth - 2 * inset).coerceAtLeast(1f)
            fun xOf(ms: Long) = inset + ms.toFloat() / durationMs.coerceAtLeast(1L) * track

            Row(
                Modifier.fillMaxSize().padding(horizontal = HANDLE, vertical = 3.dp)
                    .clip(RoundedCornerShape(2.dp)).background(EditorCardBg)
            ) {
                frames.forEach { frame ->
                    Box(Modifier.weight(1f).fillMaxHeight()) {
                        val shown by animateFloatAsState(if (frame != null) 1f else 0f, label = "frame")
                        if (frame != null) Image(
                            remember(frame) { frame.asImageBitmap() }, null, Modifier.fillMaxSize(),
                            contentScale = ContentScale.Crop, alpha = shown
                        )
                    }
                }
            }

            val glow by animateFloatAsState(if (grabbed.value == TimelineGrip.START || grabbed.value == TimelineGrip.END) 1f else 0f, label = "grip")
            Canvas(
                Modifier.fillMaxSize().pointerInput(durationMs, track, enabled) {
                    if (!enabled) return@pointerInput
                    awaitEachGesture {
                        val down = awaitFirstDown()
                        down.consume()
                        val grip = timelineGripAt(down.position.x, xOf(start), xOf(end), 30.dp.toPx(), 12.dp.toPx())
                        // Kept as a fraction so slow movements add up instead of rounding away.
                        var at = when (grip) {
                            TimelineGrip.START -> start.toDouble()
                            TimelineGrip.END -> end.toDouble()
                            TimelineGrip.PLAYHEAD -> ((down.position.x - inset) / track).toDouble() * durationMs
                        }
                        fun report() = move(grip, at.roundToLong().coerceIn(0L, durationMs))
                        var started = grip == TimelineGrip.PLAYHEAD
                        if (started) {
                            grabbed.value = grip
                            grab(grip)
                            report()
                        }
                        var slack = 0f
                        try {
                            while (true) {
                                val event = if (fine || !started) awaitPointerEvent()
                                else withTimeoutOrNull(FINE_AFTER_MS) { awaitPointerEvent() }
                                if (event == null) {
                                    fine = true
                                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                    continue
                                }
                                val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                if (!change.pressed) break
                                val dx = change.positionChange().x
                                change.consume()
                                if (!started) {
                                    slack += dx
                                    if (abs(slack) < viewConfiguration.touchSlop / 2f) continue
                                    started = true
                                    grabbed.value = grip
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    grab(grip)
                                }
                                if (dx == 0f) continue
                                at = (at + dx / track * durationMs * (if (fine) FINE_FACTOR else 1.0)).coerceIn(0.0, durationMs.toDouble())
                                report()
                            }
                        } finally {
                            fine = false
                            grabbed.value = null
                            if (started) release(grip)
                        }
                    }
                }
            ) {
                val left = xOf(startMs)
                val right = xOf(endMs)
                val pad = 3.dp.toPx()
                val dim = EditorPanelBg.copy(alpha = 0.72f)
                drawRect(dim, Offset(inset, pad), Size((left - inset).coerceAtLeast(0f), size.height - 2 * pad))
                drawRect(dim, Offset(right, pad), Size((size.width - inset - right).coerceAtLeast(0f), size.height - 2 * pad))

                if (parts.size > 1) {
                    val here = parts.lastOrNull { positionMs() >= it.span.from }
                    parts.forEachIndexed { i, part ->
                        val a = xOf(part.span.from)
                        val b = xOf(part.span.to)
                        if (!part.kept) {
                            drawRect(EditorPanelBg.copy(alpha = 0.78f), Offset(a, pad), Size(b - a, size.height - 2 * pad))
                            clipRect(a, pad, b, size.height - pad) {
                                var x = a - size.height
                                while (x < b) {
                                    drawLine(Color(0xFFFF7A7A).copy(alpha = 0.5f), Offset(x, size.height), Offset(x + size.height, 0f), 1.5.dp.toPx())
                                    x += 9.dp.toPx()
                                }
                            }
                        }
                        // The part that Remove is about to act on.
                        if (part == here) drawRect(
                            Color.White.copy(alpha = 0.95f), Offset(a + 1.dp.toPx(), pad + 1.dp.toPx()),
                            Size((b - a - 2.dp.toPx()).coerceAtLeast(1f), size.height - 2 * pad - 2.dp.toPx()),
                            style = androidx.compose.ui.graphics.drawscope.Stroke(1.5.dp.toPx())
                        )
                        if (i > 0) drawLine(EditorPanelBg, Offset(a, pad), Offset(a, size.height - pad), 3.dp.toPx())
                    }
                }

                val trimmed = startMs > 0L || endMs < durationMs
                val color = if (trimmed || glow > 0f) EditorAccent else Color.White
                val frame = Path().apply {
                    fillType = PathFillType.EvenOdd
                    addRoundRect(RoundRect(Rect(left - inset, 0f, right + inset, size.height), CornerRadius(10.dp.toPx())))
                    addRect(Rect(left, pad, right.coerceAtLeast(left), size.height - pad))
                }
                drawPath(frame, color)
                for (x in listOf(left - inset / 2f, right + inset / 2f)) {
                    val half = (7 + 2 * glow).dp.toPx()
                    drawLine(EditorSurface, Offset(x, size.height / 2f - half), Offset(x, size.height / 2f + half), 2.dp.toPx(), StrokeCap.Round)
                }
                val head = xOf(positionMs()).coerceIn(left, right.coerceAtLeast(left))
                drawLine(Color.Black.copy(alpha = 0.45f), Offset(head, 0f), Offset(head, size.height), 5.dp.toPx(), StrokeCap.Round)
                drawLine(Color.White, Offset(head, 0f), Offset(head, size.height), 2.5.dp.toPx(), StrokeCap.Round)
            }

            if (enabled) {
                TimelineHandleSemantics("Clip start", xOf(startMs), startMs, durationMs) { move(TimelineGrip.START, it) }
                TimelineHandleSemantics("Clip end", xOf(endMs), endMs, durationMs) { move(TimelineGrip.END, it) }
            }
        }
    }
    Row(
        Modifier.fillMaxWidth().padding(start = 62.dp, end = 14.dp, top = 3.dp),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        // The only text that changes every frame, so only this one is redrawn.
        TimelineClock(positionMs, startMs)
        Text(
            if (fine) "Fine" else formatClipTime(parts.filter { it.kept }.sumOf { it.span.length }),
            color = if (fine || startMs > 0L || endMs < durationMs || parts.any { !it.kept }) EditorAccent else EditorMuted,
            fontSize = 11.sp, fontWeight = FontWeight.SemiBold
        )
    }
}

@Composable
private fun PlayButton(playing: Boolean, enabled: Boolean, size: Dp, onPlay: () -> Unit) {
    Box(
        Modifier.size(size).clip(CircleShape)
            .oneUiClickable(enabled = enabled, pressedScale = 0.85f, onClick = onPlay)
            .semantics { contentDescription = if (playing) "Pause" else "Play" },
        contentAlignment = Alignment.Center
    ) {
        AnimatedContent(
            playing,
            transitionSpec = { (fadeIn() + scaleIn(initialScale = 0.6f)).togetherWith(fadeOut() + scaleOut(targetScale = 0.6f)) },
            label = "play"
        ) { on ->
            Icon(if (on) Icons.Rounded.Pause else Icons.Rounded.PlayArrow, null, tint = Color.White, modifier = Modifier.size(28.dp))
        }
    }
}

/** Play and a thin bar, for the pages where the video itself matters more than its length. */
@Composable
internal fun VideoScrubber(
    parts: List<VideoPart>,
    positionMs: () -> Long,
    playing: Boolean,
    enabled: Boolean,
    onPlay: () -> Unit,
    onGrab: () -> Unit,
    onMove: (Long) -> Unit,
    onRelease: () -> Unit
) {
    val start = parts.firstOrNull()?.span?.from ?: 0L
    val end = parts.lastOrNull()?.span?.to ?: 1L
    val length = (end - start).coerceAtLeast(1L)
    val grab by rememberUpdatedState(onGrab)
    val move by rememberUpdatedState(onMove)
    val release by rememberUpdatedState(onRelease)
    var held by remember { mutableStateOf(false) }
    val thick by animateFloatAsState(if (held) 7f else 4f, label = "scrub")
    Row(
        Modifier.fillMaxWidth().padding(start = 8.dp, end = 16.dp).height(42.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        PlayButton(playing, enabled, 42.dp, onPlay)
        Canvas(
            Modifier.weight(1f).fillMaxHeight()
                .semantics {
                    contentDescription = "Position in the video"
                    progressBarRangeInfo = ProgressBarRangeInfo((positionMs() - start).toFloat(), 0f..length.toFloat())
                    setProgress { move(start + it.roundToLong().coerceIn(0L, length)); true }
                }
                .pointerInput(start, end, enabled) {
                    if (!enabled) return@pointerInput
                    awaitEachGesture {
                        val down = awaitFirstDown()
                        down.consume()
                        fun report(x: Float) = move(start + (x / size.width * length).roundToLong().coerceIn(0L, length))
                        held = true
                        grab()
                        report(down.position.x)
                        try {
                            while (true) {
                                val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                                if (!change.pressed) break
                                change.consume()
                                report(change.position.x)
                            }
                        } finally {
                            held = false
                            release()
                        }
                    }
                }
        ) {
            val y = size.height / 2f
            fun xOf(ms: Long) = (ms - start).toFloat() / length * size.width
            parts.forEach { part ->
                drawLine(
                    Color.White.copy(alpha = if (part.kept) 0.2f else 0.06f), Offset(xOf(part.span.from), y), Offset(xOf(part.span.to), y),
                    thick.dp.toPx(), if (parts.size == 1) StrokeCap.Round else StrokeCap.Butt
                )
            }
            val x = xOf(positionMs().coerceIn(start, end))
            drawLine(EditorAccent, Offset(0f, y), Offset(x, y), thick.dp.toPx(), StrokeCap.Round)
            drawCircle(Color.White, (if (held) 8 else 6).dp.toPx(), Offset(x, y))
        }
        TimelineClock(positionMs, start)
    }
}

@Composable
private fun TimelineClock(positionMs: () -> Long, startMs: Long) {
    Text(formatClipTime(positionMs() - startMs), color = EditorMuted, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
}

/** Invisible stand-in so screen readers can move a handle too. */
@Composable
private fun TimelineHandleSemantics(label: String, x: Float, valueMs: Long, durationMs: Long, onChange: (Long) -> Unit) {
    val half = with(LocalDensity.current) { 12.dp.toPx() }
    Box(
        Modifier.offset { IntOffset((x - half).roundToInt(), 0) }.size(24.dp, 52.dp).semantics {
            contentDescription = label
            stateDescription = formatClipTime(valueMs)
            progressBarRangeInfo = ProgressBarRangeInfo(valueMs.toFloat(), 0f..durationMs.coerceAtLeast(1L).toFloat())
            setProgress { target -> onChange(target.roundToLong()); true }
        }
    )
}

private val HANDLE = 14.dp
private const val FINE_AFTER_MS = 450L
private const val FINE_FACTOR = 0.12
