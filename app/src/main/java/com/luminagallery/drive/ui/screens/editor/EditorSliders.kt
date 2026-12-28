package com.luminagallery.drive.ui.screens.editor

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.setProgress
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlin.math.abs
import kotlin.math.roundToInt

internal fun signedPercent(v: Float): String = (v * 100f).roundToInt().let { if (it > 0) "+$it" else "$it" }
internal fun plainPercent(v: Float): String = "${(v * 100f).roundToInt()}"

/** Where a slider value ends up: on whole steps, and held at [reset] when it comes close. */
internal fun sliderValue(raw: Float, range: ClosedFloatingPointRange<Float>, reset: Float, step: Float): Float {
    val span = range.endInclusive - range.start
    val inside = raw.coerceIn(range.start, range.endInclusive)
    if (reset in range && abs(inside - reset) <= span * 0.012f) return reset
    return ((inside / step).roundToInt() * step).coerceIn(range.start, range.endInclusive)
}

/**
 * One line: name, track, value. Every tool in both editors uses this one. Dragging moves the
 * value from where it was, so a finger that lands anywhere on the row never makes it jump.
 */
@Composable
internal fun ToneSlider(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float> = -1f..1f,
    modifier: Modifier = Modifier,
    reset: Float = 0f,
    step: Float = 0.01f,
    track: List<Color>? = null,
    display: (Float) -> String = if (range.start < 0f) ::signedPercent else ::plainPercent,
    dimmed: Boolean = false,
    checkpoint: () -> Unit = {},
    onDragging: (Boolean) -> Unit = {},
    onChange: (Float) -> Unit
) {
    val haptic = LocalHapticFeedback.current
    val current by rememberUpdatedState(value)
    val mark by rememberUpdatedState(checkpoint)
    val change by rememberUpdatedState(onChange)
    val dragging by rememberUpdatedState(onDragging)
    var held by remember { mutableStateOf(false) }
    val span = range.endInclusive - range.start
    val edited = abs(value - reset) > step * 0.4f
    val alpha by animateFloatAsState(if (dimmed) 0.2f else 1f, label = "sliderDim")
    val knob by animateDpAsState(if (held) 12.dp else 9.dp, editorSpring<Dp>(), label = "sliderKnob")
    val large = LocalDensity.current.fontScale > 1.15f

    fun toReset() {
        if (abs(current - reset) <= step * 0.4f) return
        mark()
        change(reset)
        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
    }

    Row(
        modifier.fillMaxWidth().height(40.dp).graphicsLayer { this.alpha = alpha }.padding(start = 18.dp, end = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            label, color = if (held || edited) Color.White else Color(0xFFD5DAE0), fontSize = 13.sp, maxLines = 1,
            fontWeight = if (edited) FontWeight.SemiBold else FontWeight.Medium, overflow = TextOverflow.Ellipsis,
            modifier = Modifier.width(if (large) 96.dp else 80.dp)
        )
        Canvas(
            Modifier.weight(1f).fillMaxHeight()
                .semantics {
                    contentDescription = label
                    stateDescription = display(value)
                    progressBarRangeInfo = ProgressBarRangeInfo(value, range)
                    setProgress { target ->
                        val next = sliderValue(target, range, reset, step)
                        if (next != current) {
                            mark()
                            change(next)
                        }
                        true
                    }
                }
                .pointerInput(range, reset, step) {
                    val pad = KNOB_PAD.toPx()
                    detectTapGestures(
                        onDoubleTap = { toReset() },
                        onTap = { at ->
                            val next = sliderValue(
                                range.start + (at.x - pad) / (size.width - 2 * pad).coerceAtLeast(1f) * span, range, reset, step
                            )
                            if (next != current) {
                                mark()
                                change(next)
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            }
                        }
                    )
                }
                .pointerInput(range, reset, step) {
                    val width = (size.width - 2 * KNOB_PAD.toPx()).coerceAtLeast(1f)
                    var raw = 0f
                    var last = 0f
                    var marked = false
                    fun finish() {
                        held = false
                        dragging(false)
                    }
                    detectHorizontalDragGestures(
                        onDragStart = {
                            raw = current
                            last = current
                            marked = false
                            held = true
                            dragging(true)
                        },
                        onDragEnd = ::finish,
                        onDragCancel = ::finish,
                        onHorizontalDrag = { pointer, dx ->
                            pointer.consume()
                            raw = (raw + dx / width * span).coerceIn(range.start, range.endInclusive)
                            val next = sliderValue(raw, range, reset, step)
                            if (next != last) {
                                // Only a drag that changes something becomes an undo step.
                                if (!marked) mark()
                                marked = true
                                if (next == reset || next == range.start || next == range.endInclusive) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                                last = next
                                change(next)
                            }
                        }
                    )
                }
        ) {
            val pad = KNOB_PAD.toPx()
            val width = (size.width - 2 * pad).coerceAtLeast(1f)
            val y = size.height / 2f
            val thick = (if (track != null) 6.dp else 4.dp).toPx()
            fun xOf(v: Float) = pad + ((v - range.start) / span).coerceIn(0f, 1f) * width
            val line = Size(width + thick, thick)
            val corner = CornerRadius(thick / 2f)
            val from = Offset(pad - thick / 2f, y - thick / 2f)
            if (track != null) {
                drawRoundRect(Brush.horizontalGradient(track, pad, pad + width), from, line, corner)
            } else {
                drawRoundRect(Color.White.copy(alpha = 0.16f), from, line, corner)
                // Two-sided values grow from their middle, amounts from the left.
                val origin = if (range.start < 0f) reset else range.start
                if (abs(value - origin) > step * 0.4f) drawLine(
                    if (edited || held) EditorAccent else Color.White.copy(alpha = 0.55f), Offset(xOf(origin), y), Offset(xOf(value), y), thick, StrokeCap.Round
                )
            }
            if (range.start < 0f && reset > range.start && reset < range.endInclusive) {
                val half = 5.dp.toPx()
                drawLine(Color.White.copy(alpha = 0.6f), Offset(xOf(reset), y - half), Offset(xOf(reset), y + half), 1.5.dp.toPx(), StrokeCap.Round)
            }
            val at = Offset(xOf(value), y)
            drawCircle(EditorPanelBg, knob.toPx() + 2.5.dp.toPx(), at)
            drawCircle(if (edited || held) EditorAccent else Color.White, knob.toPx(), at)
        }
        Box(
            Modifier.width(if (large) 58.dp else 48.dp).fillMaxHeight()
                .then(
                    if (edited) Modifier.oneUiClickable(pressedScale = 0.85f, onClick = ::toReset)
                        .semantics { contentDescription = "Reset $label"; role = Role.Button }
                    else Modifier
                ),
            contentAlignment = Alignment.CenterEnd
        ) {
            Text(
                display(value), color = if (edited) EditorAccent else EditorMuted, fontSize = 13.sp, maxLines = 1,
                fontWeight = if (edited) FontWeight.Bold else FontWeight.Medium, textAlign = TextAlign.End,
                modifier = Modifier.padding(end = 6.dp)
            )
        }
    }
}

private val KNOB_PAD = 14.dp

/** Names in a row with a line under the open one. Spreads out when there is room, scrolls when not. */
@Composable
internal fun <T> PanelTabs(
    items: List<T>,
    selected: T,
    label: (T) -> String,
    edited: (T) -> Boolean,
    modifier: Modifier = Modifier,
    onSelect: (T) -> Unit
) {
    BoxWithConstraints(modifier.fillMaxWidth().height(38.dp)) {
        Row(
            Modifier.horizontalScroll(rememberScrollState()).widthIn(min = maxWidth).fillMaxHeight().padding(horizontal = 8.dp).selectableGroup(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            items.forEach { item ->
                val on = item == selected
                val ink by animateColorAsState(if (on) Color.White else EditorMuted.copy(alpha = 0.78f), label = "panelTab")
                val line by animateFloatAsState(if (on) 1f else 0f, editorSpring(), label = "panelTabLine")
                Box(
                    Modifier.fillMaxHeight()
                        .selectable(on, role = Role.Tab, indication = null, interactionSource = remember { MutableInteractionSource() }) { onSelect(item) }
                        .then(if (edited(item)) Modifier.semantics { stateDescription = "Edited" } else Modifier)
                        .padding(horizontal = 7.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(label(item), color = ink, fontSize = 13.sp, maxLines = 1, fontWeight = if (on) FontWeight.Bold else FontWeight.Medium)
                    if (edited(item)) Box(Modifier.align(Alignment.TopEnd).padding(top = 7.dp).offset(x = 5.dp).size(4.dp).background(EditorAccent, CircleShape))
                    Box(
                        Modifier.align(Alignment.BottomCenter).padding(bottom = 3.dp).size(18.dp, 3.dp)
                            .graphicsLayer { scaleX = line; this.alpha = line }.background(EditorAccent, CircleShape)
                    )
                }
            }
        }
    }
}

/** Two to four choices in one capsule, with a highlight that slides between them. */
@Composable
internal fun <T> SegmentedPill(
    items: List<T>,
    selected: T,
    label: (T) -> String,
    modifier: Modifier = Modifier,
    edited: (T) -> Boolean = { false },
    onSelect: (T) -> Unit
) {
    BoxWithConstraints(modifier.height(34.dp).background(EditorCardBg, CircleShape).padding(3.dp)) {
        val slot = maxWidth / items.size
        val x by animateDpAsState(slot * items.indexOf(selected).coerceAtLeast(0), editorSpring<Dp>(), label = "segment")
        Box(Modifier.offset(x = x).width(slot).fillMaxHeight().background(Color(0xFF39424D), CircleShape))
        Row(Modifier.fillMaxSize().selectableGroup()) {
            items.forEach { item ->
                val on = item == selected
                Row(
                    Modifier.weight(1f).fillMaxHeight().clip(CircleShape).selectable(on, role = Role.RadioButton) { onSelect(item) },
                    horizontalArrangement = Arrangement.Center, verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        label(item), color = if (on) Color.White else EditorMuted, maxLines = 1,
                        fontSize = (12f / maxOf(1f, LocalDensity.current.fontScale / 1.12f)).sp,
                        fontWeight = if (on) FontWeight.Bold else FontWeight.Medium, overflow = TextOverflow.Ellipsis
                    )
                    if (edited(item)) Box(Modifier.padding(start = 4.dp).size(4.dp).background(EditorAccent, CircleShape))
                }
            }
        }
    }
}

/** Icon above its name. For things that happen at once, such as rotating or splitting. */
@Composable
internal fun ActionTile(
    label: String,
    icon: ImageVector,
    modifier: Modifier = Modifier,
    active: Boolean = false,
    enabled: Boolean = true,
    tint: Color? = null,
    description: String = label,
    onClick: () -> Unit
) {
    val ink by animateColorAsState(
        when {
            !enabled -> Color(0xFF626A75)
            active -> EditorAccent
            else -> tint ?: Color.White
        }, label = "tileInk"
    )
    Column(
        modifier.clip(RoundedCornerShape(16.dp)).oneUiClickable(enabled = enabled, pressedScale = 0.88f, onClick = onClick)
            .semantics(mergeDescendants = true) {
                role = Role.Button
                contentDescription = description
                if (active) stateDescription = "On"
            }
            .padding(vertical = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Box(
            Modifier.size(42.dp).background(if (active) EditorAccent.copy(alpha = 0.18f) else EditorCardBg, CircleShape)
                .border(1.dp, if (active) EditorAccent.copy(alpha = 0.45f) else EditorHairline, CircleShape),
            contentAlignment = Alignment.Center
        ) { Icon(icon, null, tint = ink, modifier = Modifier.size(20.dp)) }
        Text(
            label, color = if (enabled && !active) EditorMuted else ink, maxLines = 1, overflow = TextOverflow.Ellipsis,
            fontSize = (11f / maxOf(1f, LocalDensity.current.fontScale / 1.15f)).sp, lineHeight = 14.sp, fontWeight = FontWeight.Medium
        )
    }
}

/** Grip on top of the tools. Tap or drag down to see the photo without them. */
@Composable
internal fun DockGrip(open: Boolean, onOpen: (Boolean) -> Unit) {
    val toggle by rememberUpdatedState(onOpen)
    val isOpen by rememberUpdatedState(open)
    val width by animateDpAsState(if (open) 32.dp else 44.dp, editorSpring<Dp>(), label = "grip")
    Box(
        Modifier.fillMaxWidth().height(18.dp)
            .pointerInput(Unit) { detectTapGestures { toggle(!isOpen) } }
            .pointerInput(Unit) {
                var travelled = 0f
                detectVerticalDragGestures(
                    onDragStart = { travelled = 0f },
                    onVerticalDrag = { change, dy ->
                        change.consume()
                        travelled += dy
                        if (abs(travelled) > 14.dp.toPx()) toggle(travelled < 0f)
                    }
                )
            }
            .semantics {
                role = Role.Button
                contentDescription = if (open) "Hide tools" else "Show tools"
                onClick { toggle(!isOpen); true }
            },
        contentAlignment = Alignment.Center
    ) { Box(Modifier.size(width, 4.dp).background(Color.White.copy(alpha = if (open) 0.22f else 0.5f), CircleShape)) }
}

/**
 * A ruler that slides under a fixed needle. Much finer than a slider over the same width, which
 * is what straightening a horizon needs.
 */
@Composable
internal fun AngleRuler(
    label: String,
    value: Float,
    limit: Float,
    modifier: Modifier = Modifier,
    checkpoint: () -> Unit,
    onDragging: (Boolean) -> Unit,
    onChange: (Float) -> Unit
) {
    val haptic = LocalHapticFeedback.current
    val current by rememberUpdatedState(value)
    val mark by rememberUpdatedState(checkpoint)
    val change by rememberUpdatedState(onChange)
    val dragging by rememberUpdatedState(onDragging)
    val shown = String.format(java.util.Locale.US, "%+.1f°", value).let { if (abs(value) < 0.05f) "0°" else it }
    val edited = abs(value) >= 0.05f

    Column(modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
        Row(
            Modifier.clip(CircleShape)
                .oneUiClickable(enabled = edited, pressedScale = 0.9f) {
                    mark()
                    change(0f)
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                }
                .semantics { if (edited) contentDescription = "Reset $label" }
                .padding(horizontal = 12.dp, vertical = 2.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically
        ) {
            Text(label, color = EditorMuted, fontSize = 12.sp, fontWeight = FontWeight.Medium)
            Text(shown, color = if (edited) EditorAccent else Color.White, fontSize = 13.sp, fontWeight = FontWeight.Bold)
        }
        Canvas(
            Modifier.fillMaxWidth().height(38.dp)
                .semantics {
                    contentDescription = label
                    stateDescription = shown
                    progressBarRangeInfo = ProgressBarRangeInfo(value, -limit..limit)
                    setProgress { mark(); change(it.coerceIn(-limit, limit)); true }
                }
                .pointerInput(label, limit) {
                    var raw = 0f
                    var last = 0f
                    var marked = false
                    fun finish() = dragging(false)
                    detectHorizontalDragGestures(
                        onDragStart = {
                            raw = current
                            last = current
                            marked = false
                            dragging(true)
                        },
                        onDragEnd = ::finish, onDragCancel = ::finish,
                        onHorizontalDrag = { pointer, dx ->
                            pointer.consume()
                            // The ruler follows the finger, so pulling left raises the number.
                            raw = (raw - dx / DEGREE.toPx()).coerceIn(-limit, limit)
                            val next = if (abs(raw) < 0.35f) 0f else (raw * 10f).roundToInt() / 10f
                            if (next != last) {
                                if (!marked) mark()
                                marked = true
                                if (next == 0f || next.toInt() != last.toInt()) haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                last = next
                                change(next)
                            }
                        }
                    )
                }
        ) {
            val gap = DEGREE.toPx()
            val mid = size.width / 2f
            val base = size.height - 8.dp.toPx()
            val reach = (mid / gap).toInt() + 1
            for (degree in (value.toInt() - reach)..(value.toInt() + reach)) {
                if (abs(degree) > limit) continue
                val x = mid + (degree - value) * gap
                val fade = (1f - abs(x - mid) / mid).coerceIn(0f, 1f)
                val big = degree % 5 == 0
                val between = if (value >= 0f) degree >= 0 && degree <= value else degree <= 0 && degree >= value
                drawLine(
                    (if (edited && between) EditorAccent else Color.White).copy(alpha = fade * if (big) 0.85f else 0.4f),
                    Offset(x, base - (if (big) 14 else 8).dp.toPx()), Offset(x, base), 1.5.dp.toPx(), StrokeCap.Round
                )
                if (degree == 0) drawCircle(Color.White.copy(alpha = fade), 2.dp.toPx(), Offset(x, base - 20.dp.toPx()))
            }
            drawLine(EditorAccent, Offset(mid, base - 22.dp.toPx()), Offset(mid, base + 3.dp.toPx()), 2.5.dp.toPx(), StrokeCap.Round)
        }
    }
}

private val DEGREE = 9.dp
