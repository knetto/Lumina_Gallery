package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateRotation
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.Shadow
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.min
import kotlin.math.roundToInt

internal enum class MarkupTool(val label: String, val icon: ImageVector) {
    PEN("Pen", Icons.Rounded.Draw),
    MARKER("Marker", Icons.Rounded.BorderColor),
    TEXT("Text", Icons.Rounded.TextFields),
    SHAPE("Shapes", Icons.Rounded.Category),
    EMOJI("Emoji", Icons.Rounded.EmojiEmotions),
    BLUR("Blur", Icons.Rounded.BlurOn),
    ERASER("Eraser", Icons.Rounded.CleaningServices)
}

/** A caption being typed. [id] is null while it is new. */
internal data class CaptionDraft(val id: Long?, val label: Label)

@Stable
internal class MarkupState {
    var tool by mutableStateOf(MarkupTool.PEN)
    var argb by mutableIntStateOf(MARKUP_COLORS[2].second)
    var penWidth by mutableFloatStateOf(0.012f)
    var markerWidth by mutableFloatStateOf(0.022f)
    var blurWidth by mutableFloatStateOf(0.05f)
    var shapeWidth by mutableFloatStateOf(0.012f)
    var shape by mutableStateOf(ShapeKind.ARROW)
    var filled by mutableStateOf(false)
    var font by mutableStateOf(LabelFont.BOLD)
    var style by mutableStateOf(LabelStyle.BOX)
    var selected by mutableStateOf<Long?>(null)
    var typing by mutableStateOf<CaptionDraft?>(null)
    var mixing by mutableStateOf(false)

    fun startTyping(at: Offset = Offset(0.5f, 0.5f)) {
        selected = null
        typing = CaptionDraft(null, Label(0L, "", argb, at, font = font, style = style))
    }
}

internal val MARKUP_COLORS = listOf(
    "White" to 0xFFFFFFFF, "Black" to 0xFF101318, "Red" to 0xFFFF453A, "Orange" to 0xFFFF9F0A, "Yellow" to 0xFFFFD60A,
    "Green" to 0xFF32D74B, "Mint" to 0xFF66E3C4, "Sky" to 0xFF4CC2FF, "Blue" to 0xFF2F7BFF, "Purple" to 0xFFAF6BFF, "Pink" to 0xFFFF5FA8
).map { it.first to it.second.toInt() }

private val EMOJI = listOf(
    "❤️", "😂", "😍", "🥰", "😎", "🥳", "😊", "😭", "🤣", "😘", "🤔", "😱", "🙈", "👍", "👏", "🙏", "💪", "👀", "🔥", "✨",
    "⭐", "🎉", "🎂", "🎁", "💯", "✅", "❌", "❗", "❓", "➡️", "⬅️", "⬆️", "⬇️", "📍", "☀️", "🌙", "🌈", "🌸", "🌴", "🐶",
    "🐱", "🍕", "🍺", "☕", "✈️", "🚗", "🏖️", "🏠", "⚽", "🎵"
)

internal fun List<MarkupItem>.nextId(): Long = (maxOfOrNull { it.id } ?: 0L) + 1L
internal fun List<MarkupItem>.replacing(item: MarkupItem): List<MarkupItem> = map { if (it.id == item.id) item else it }

private enum class Grab { DELETE, RESIZE, FROM, TO, MOVE, DRAW, ERASE, NONE }

/**
 * The drawings, and the fingers on them. What was drawn can always be picked up again: tap it to
 * select, drag to move, pinch or pull the corner to resize and turn.
 */
@Composable
internal fun MarkupLayer(
    items: List<MarkupItem>,
    state: MarkupState,
    picture: Rect,
    visible: Rect,
    zoom: Float,
    blurred: Bitmap?,
    editable: Boolean,
    onCommit: (List<MarkupItem>) -> Unit
) {
    val haptic = LocalHapticFeedback.current
    var draft by remember { mutableStateOf<MarkupItem?>(null) }
    var erased by remember { mutableStateOf<Set<Long>>(emptySet()) }
    var guides by remember { mutableStateOf(false to false) }
    val latest by rememberUpdatedState(items)
    val rect by rememberUpdatedState(picture)
    val shown by rememberUpdatedState(visible)
    val magnified by rememberUpdatedState(zoom)
    val commit by rememberUpdatedState(onCommit)

    val fingers = if (!editable) Modifier else Modifier.pointerInput(Unit) {
        awaitEachGesture {
            val down = awaitFirstDown()
            val w = rect.width
            val h = rect.height
            val px = 1f / magnified
            val reach = 24.dp.toPx() * px
            val touch = 12.dp.toPx() * px
            fun local(p: Offset) = p - rect.topLeft
            fun norm(p: Offset) = local(p).let { Offset(it.x / w, it.y / h) }
            val at = local(down.position)
            val before = latest
            val chosen = before.firstOrNull { it.id == state.selected }
            val line = (chosen as? Shape)?.takeIf { it.isLine }
            val knobs = chosen?.let { selectionKnobs(it, w, h, SELECTION_PAD.toPx() * px, 26.dp.toPx() * px) }
            val drawing = state.tool == MarkupTool.PEN || state.tool == MarkupTool.MARKER || state.tool == MarkupTool.BLUR || state.tool == MarkupTool.SHAPE
            var target = chosen
            val grab = when {
                knobs != null && (at - knobs.delete).getDistance() < reach -> Grab.DELETE
                line != null && (at - Offset(line.to.x * w, line.to.y * h)).getDistance() < reach -> Grab.TO
                line != null && (at - Offset(line.from.x * w, line.from.y * h)).getDistance() < reach -> Grab.FROM
                knobs?.resize != null && (at - knobs.resize).getDistance() < reach -> Grab.RESIZE
                chosen != null && (MarkupPainter.touches(chosen, at, w, h, touch) || line == null && MarkupPainter.boxOf(chosen, w, h).contains(at, touch / 2)) -> Grab.MOVE
                !shown.contains(down.position) -> Grab.NONE
                state.tool == MarkupTool.ERASER -> Grab.ERASE
                drawing -> Grab.DRAW
                else -> MarkupPainter.hit(before, at, w, h, touch)?.let {
                    target = it
                    state.selected = it.id
                    Grab.MOVE
                } ?: Grab.NONE
            }
            down.consume()
            var moved = false
            var cancelled = false
            var travelled = Offset.Zero
            var transformed: MarkupItem? = null
            val points = mutableListOf(norm(down.position))
            if (grab == Grab.ERASE) MarkupPainter.hit(before, at, w, h, touch)?.let { erased = setOf(it.id) }

            fun fresh(id: Long, to: Offset): MarkupItem = if (state.tool == MarkupTool.SHAPE) {
                Shape(id, state.shape, state.argb, state.shapeWidth, points.first(), to, state.filled)
            } else {
                val (kind, width) = when (state.tool) {
                    MarkupTool.MARKER -> InkKind.MARKER to state.markerWidth
                    MarkupTool.BLUR -> InkKind.BLUR to state.blurWidth
                    else -> InkKind.PEN to state.penWidth
                }
                // Zoomed in, the same finger draws a finer line.
                Ink(id, kind, state.argb, width / magnified, points.toList())
            }

            try {
                while (true) {
                    val event = awaitPointerEvent()
                    if (event.changes.any { it.isConsumed }) {
                        cancelled = true
                        break
                    }
                    val pressed = event.changes.filter { it.pressed }
                    if (pressed.isEmpty()) break
                    val pan = event.calculatePan()
                    travelled += pan
                    if (!moved && pressed.size < 2 && travelled.getDistance() < viewConfiguration.touchSlop * 0.6f * px) continue
                    moved = true
                    event.changes.forEach { it.consume() }
                    val item = target
                    val finger = pressed.first().position
                    if (pressed.size >= 2 && item != null && grab != Grab.DRAW) {
                        val now = transformed ?: item
                        transformed = now.moved(pan.x / w, pan.y / h)
                            .scaledAndTurned(event.calculateZoom(), event.calculateRotation(), w / h)
                        draft = transformed
                        continue
                    }
                    when (grab) {
                        Grab.MOVE -> if (item != null) {
                            if (transformed != null) {
                                transformed = transformed.moved(pan.x / w, pan.y / h)
                                draft = transformed
                            } else {
                                val free = item.moved(travelled.x / w, travelled.y / h)
                                val centre = MarkupPainter.boxOf(free, w, h).center + rect.topLeft
                                val pull = 7.dp.toPx() * px
                                val sx = (shown.center.x - centre.x).takeIf { abs(it) < pull } ?: 0f
                                val sy = (shown.center.y - centre.y).takeIf { abs(it) < pull } ?: 0f
                                val next = (abs(shown.center.x - centre.x) < pull) to (abs(shown.center.y - centre.y) < pull)
                                if (next != guides && (next.first || next.second)) haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                guides = next
                                draft = free.moved(sx / w, sy / h)
                            }
                        }
                        Grab.RESIZE -> if (item != null) {
                            val centre = MarkupPainter.boxOf(item, w, h).center
                            val a = at - centre
                            val b = local(finger) - centre
                            val scale = (b.getDistance() / a.getDistance().coerceAtLeast(1f)).coerceIn(0.1f, 12f)
                            val degrees = Math.toDegrees((atan2(b.y, b.x) - atan2(a.y, a.x)).toDouble()).toFloat()
                            draft = item.scaledAndTurned(scale, levelled(item, degrees), w / h)
                        }
                        Grab.FROM -> if (line != null) draft = line.copy(from = norm(finger))
                        Grab.TO -> if (line != null) draft = line.copy(to = norm(finger))
                        Grab.DRAW -> {
                            state.selected = null
                            val to = norm(finger)
                            pressed.first().historical.forEach { points += norm(it.position) }
                            points += to
                            draft = fresh(Long.MAX_VALUE, to)
                        }
                        Grab.ERASE -> MarkupPainter.hit(before.filter { it.id !in erased }, local(finger), w, h, touch)?.let {
                            erased = erased + it.id
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        }
                        Grab.DELETE, Grab.NONE -> Unit
                    }
                }
                if (cancelled) return@awaitEachGesture
                val made = draft
                when {
                    grab == Grab.ERASE -> if (erased.isNotEmpty()) commit(before.filter { it.id !in erased })
                    grab == Grab.DELETE -> if (!moved && chosen != null) {
                        state.selected = null
                        commit(before - chosen)
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    }
                    moved && made != null -> if (grab == Grab.DRAW) {
                        val id = before.nextId()
                        commit(before + made.withId(id))
                        if (made is Shape) state.selected = id
                    } else commit(before.replacing(made))
                    moved -> Unit
                    grab == Grab.MOVE -> if (chosen is Label && !chosen.emoji) state.typing = CaptionDraft(chosen.id, chosen)
                    grab == Grab.DRAW -> {
                        val hit = MarkupPainter.hit(before.filter { it !is Ink }, at, w, h, touch)
                        when {
                            hit != null -> state.selected = hit.id
                            chosen != null -> state.selected = null
                            state.tool != MarkupTool.SHAPE -> commit(before + fresh(before.nextId(), points.first()))
                        }
                    }
                    chosen != null -> state.selected = null
                    grab == Grab.NONE && state.tool == MarkupTool.TEXT && shown.contains(down.position) -> state.startTyping(norm(down.position))
                }
            } finally {
                draft = null
                erased = emptySet()
                guides = false to false
            }
        }
    }

    Canvas(Modifier.fillMaxSize().then(if (editable) Modifier.semantics { contentDescription = "Drawing area" } else Modifier).then(fingers)) {
        if (picture.width < 1f || picture.height < 1f) return@Canvas
        val live = draft
        val all = when {
            erased.isNotEmpty() -> items.filter { it.id !in erased }
            live == null -> items
            live.id == Long.MAX_VALUE -> items + live
            else -> items.replacing(live)
        }.filter { it.id != state.typing?.id }
        clipRect(visible.left, visible.top, visible.right, visible.bottom) {
            drawIntoCanvas {
                it.nativeCanvas.save()
                it.nativeCanvas.translate(picture.left, picture.top)
                MarkupPainter.draw(it.nativeCanvas, all, picture.width, picture.height, blurred)
                it.nativeCanvas.restore()
            }
            val faint = EditorAccent.copy(alpha = 0.9f)
            if (guides.first) drawLine(faint, Offset(visible.center.x, visible.top), Offset(visible.center.x, visible.bottom), 1.dp.toPx() / zoom)
            if (guides.second) drawLine(faint, Offset(visible.left, visible.center.y), Offset(visible.right, visible.center.y), 1.dp.toPx() / zoom)
        }
        if (editable && state.typing == null) all.firstOrNull { it.id == state.selected }?.let { drawSelection(it, picture, zoom) }
    }
}

/** Turning snaps to level and upright, where most captions belong. */
private fun levelled(item: MarkupItem, degrees: Float): Float {
    val own = when (item) {
        is Label -> item.angle
        is Shape -> item.angle
        is Ink -> 0f
    }
    val total = own + degrees
    val nearest = (total / 90f).roundToInt() * 90f
    return if (abs(total - nearest) < 4f) nearest - own else degrees
}

private val SELECTION_PAD = 8.dp

private class Knobs(val delete: Offset, val resize: Offset?)

private fun selectionKnobs(item: MarkupItem, w: Float, h: Float, pad: Float, away: Float): Knobs {
    if (item is Shape && item.isLine) {
        val a = Offset(item.from.x * w, item.from.y * h)
        val b = Offset(item.to.x * w, item.to.y * h)
        val along = (b - a).let { it / it.getDistance().coerceAtLeast(1f) }
        // Always on the upper side, clear of the finger.
        val normal = Offset(along.y, -along.x).let { if (it.y > 0f) it * -1f else it }
        return Knobs((a + b) / 2f + normal * (away + item.width * min(w, h)), null)
    }
    val box = MarkupPainter.boxOf(item, w, h).padded(pad)
    return Knobs(box.corner(-1f, -1f), box.corner(1f, 1f))
}

private fun MarkupBox.padded(by: Float) = MarkupBox(center, halfW + by, halfH + by, degrees)

private fun DrawScope.drawSelection(item: MarkupItem, picture: Rect, zoom: Float) {
    val px = 1f / zoom
    val w = picture.width
    val h = picture.height
    val pad = SELECTION_PAD.toPx() * px
    val knobs = selectionKnobs(item, w, h, pad, 26.dp.toPx() * px)
    fun knob(at: Offset, fill: Color) {
        drawCircle(Color.Black.copy(alpha = 0.35f), 13.dp.toPx() * px, at)
        drawCircle(fill, 11.5.dp.toPx() * px, at)
    }
    if (item is Shape && item.isLine) {
        for (end in listOf(item.from, item.to)) knob(picture.topLeft + Offset(end.x * w, end.y * h), Color.White)
    } else {
        val box = MarkupPainter.boxOf(item, w, h).padded(pad)
        val outline = Path().apply {
            listOf(-1f to -1f, 1f to -1f, 1f to 1f, -1f to 1f).forEachIndexed { i, (x, y) ->
                val p = picture.topLeft + box.corner(x, y)
                if (i == 0) moveTo(p.x, p.y) else lineTo(p.x, p.y)
            }
            close()
        }
        drawPath(outline, Color.Black.copy(alpha = 0.35f), style = Stroke(2.5.dp.toPx() * px))
        drawPath(
            outline, Color.White,
            style = Stroke(1.4.dp.toPx() * px, pathEffect = PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx() * px, 4.dp.toPx() * px)))
        )
    }
    val s = 3.8.dp.toPx() * px
    val thick = 1.8.dp.toPx() * px
    val del = picture.topLeft + knobs.delete
    knob(del, Color(0xFFFF453A))
    drawLine(Color.White, del + Offset(-s, -s), del + Offset(s, s), thick, StrokeCap.Round)
    drawLine(Color.White, del + Offset(-s, s), del + Offset(s, -s), thick, StrokeCap.Round)
    knobs.resize?.let {
        val at = picture.topLeft + it
        knob(at, Color.White)
        val ink = EditorSurface
        drawLine(ink, at + Offset(-s, -s), at + Offset(s, s), thick, StrokeCap.Round)
        for (d in listOf(-1f, 1f)) {
            drawLine(ink, at + Offset(s, s) * d, at + Offset(0f, s) * d, thick, StrokeCap.Round)
            drawLine(ink, at + Offset(s, s) * d, at + Offset(s, 0f) * d, thick, StrokeCap.Round)
        }
    }
}

/** Tools when nothing is selected, and what can be done with the selected item when something is. */
@Composable
internal fun MarkupPanel(
    items: List<MarkupItem>,
    state: MarkupState,
    offerBlur: Boolean,
    checkpoint: () -> Unit,
    onItems: (List<MarkupItem>) -> Unit
) {
    val item = items.firstOrNull { it.id == state.selected }
    fun commit(next: List<MarkupItem>) {
        checkpoint()
        onItems(next)
    }

    Row(Modifier.fillMaxWidth().padding(horizontal = 6.dp)) {
        val slot = Modifier.weight(1f)
        if (item != null) {
            if (item is Label && !item.emoji) ActionTile("Edit", Icons.Rounded.Edit, slot, description = "Edit text") {
                state.typing = CaptionDraft(item.id, item)
            }
            ActionTile("Copy", Icons.Rounded.ContentCopy, slot, description = "Duplicate") {
                val id = items.nextId()
                commit(items + item.moved(0.05f, 0.05f).withId(id))
                state.selected = id
            }
            ActionTile("To front", Icons.Rounded.FlipToFront, slot, enabled = items.lastOrNull()?.id != item.id) { commit(items - item + item) }
            ActionTile("Delete", Icons.Rounded.DeleteOutline, slot, tint = Color(0xFFFF7A7A)) {
                state.selected = null
                commit(items - item)
            }
            ActionTile("Done", Icons.Rounded.Check, slot, active = true) { state.selected = null }
        } else MarkupTool.entries.filter { offerBlur || it != MarkupTool.BLUR }.forEach { tool ->
            ActionTile(tool.label, tool.icon, slot, active = state.tool == tool) {
                state.tool = tool
                state.mixing = false
                if (tool == MarkupTool.TEXT) state.startTyping()
            }
        }
    }

    when {
        item is Shape -> {
            if (!item.isLine) FillRow(item.filled) { state.filled = it; commit(items.replacing(item.copy(filled = it))) }
            WidthSlider(item.width, INK_RANGE, checkpoint) { state.shapeWidth = it; onItems(items.replacing(item.copy(width = it))) }
        }
        item is Ink -> WidthSlider(item.width, if (item.kind == InkKind.BLUR) BLUR_RANGE else INK_RANGE, checkpoint) {
            onItems(items.replacing(item.copy(width = it)))
        }
        item is Label -> {
            ToneSlider("Size", item.size, 0.03f..0.5f, reset = 0.09f, step = 0.002f, checkpoint = checkpoint) {
                onItems(items.replacing(item.copy(size = it)))
            }
            if (!item.emoji) LabelLook(item.font, item.style) { font, style ->
                state.font = font
                state.style = style
                commit(items.replacing(item.copy(font = font, style = style)))
            }
        }
        state.tool == MarkupTool.PEN -> WidthSlider(state.penWidth, INK_RANGE) { state.penWidth = it }
        state.tool == MarkupTool.MARKER -> WidthSlider(state.markerWidth, INK_RANGE) { state.markerWidth = it }
        state.tool == MarkupTool.BLUR -> {
            WidthSlider(state.blurWidth, BLUR_RANGE) { state.blurWidth = it }
            Hint("Paint over faces, numbers or addresses to hide them.")
        }
        state.tool == MarkupTool.SHAPE -> {
            Row(Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 4.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SegmentedPill(ShapeKind.entries, state.shape, { it.label }, Modifier.weight(1f)) { state.shape = it }
            }
            WidthSlider(state.shapeWidth, INK_RANGE) { state.shapeWidth = it }
        }
        state.tool == MarkupTool.TEXT -> Box(Modifier.fillMaxWidth().padding(horizontal = 18.dp, vertical = 8.dp)) {
            EditorPrimaryButton("Add text", Modifier.fillMaxWidth(), Icons.Rounded.TextFields) { state.startTyping() }
        }
        state.tool == MarkupTool.EMOJI -> Row(
            Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 10.dp, vertical = 6.dp)
        ) {
            EMOJI.forEach { emoji ->
                Box(
                    Modifier.size(48.dp).clip(CircleShape).selectable(false, role = Role.Button) {
                        val id = items.nextId()
                        // Every next one lands a little further, so none hides under another.
                        val step = (items.count { it is Label } % 5) * 0.06f
                        commit(items + Label(id, emoji, state.argb, Offset(0.5f + step, 0.5f + step), size = 0.2f, emoji = true))
                        state.selected = id
                    },
                    contentAlignment = Alignment.Center
                ) { Text(emoji, fontSize = 27.sp) }
            }
        }
        else -> Row(
            Modifier.fillMaxWidth().padding(horizontal = 18.dp, vertical = 8.dp), verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Swipe over a drawing to remove it.", color = EditorMuted, fontSize = 13.sp, modifier = Modifier.weight(1f))
            if (items.isNotEmpty()) EditorChip("Clear all") { commit(emptyList()) }
        }
    }

    val colored = if (item != null) !(item is Label && item.emoji) && !(item is Ink && item.kind == InkKind.BLUR)
        else state.tool != MarkupTool.BLUR && state.tool != MarkupTool.ERASER && state.tool != MarkupTool.EMOJI
    if (colored) ColorRow(
        argb = item?.argb ?: state.argb, mixing = state.mixing, onMixing = { state.mixing = it }, checkpoint = { if (item != null) checkpoint() }
    ) { argb, final ->
        state.argb = argb
        if (item != null) {
            if (final) checkpoint()
            onItems(items.replacing(item.recolored(argb)))
        }
    }
}

private val INK_RANGE = 0.003f..0.06f
private val BLUR_RANGE = 0.015f..0.14f

@Composable
private fun WidthSlider(value: Float, range: ClosedFloatingPointRange<Float>, checkpoint: () -> Unit = {}, onChange: (Float) -> Unit) =
    ToneSlider(
        "Size", value.coerceIn(range.start, range.endInclusive), range, reset = if (range == BLUR_RANGE) 0.05f else 0.012f, step = 0.0005f,
        display = { "${((it - range.start) / (range.endInclusive - range.start) * 99f).roundToInt() + 1}" },
        checkpoint = checkpoint, onChange = onChange
    )

@Composable
private fun Hint(text: String) = Text(
    text, color = EditorMuted, fontSize = 12.sp, lineHeight = 16.sp, textAlign = TextAlign.Center,
    modifier = Modifier.fillMaxWidth().padding(horizontal = 18.dp, vertical = 4.dp)
)

@Composable
private fun FillRow(filled: Boolean, onFill: (Boolean) -> Unit) =
    SegmentedPill(
        listOf(false, true), filled, { if (it) "Filled" else "Outline" }, Modifier.fillMaxWidth().padding(horizontal = 14.dp), onSelect = onFill
    )

@Composable
private fun LabelLook(font: LabelFont, style: LabelStyle, onChange: (LabelFont, LabelStyle) -> Unit) {
    SegmentedPill(LabelStyle.entries, style, { it.label }, Modifier.fillMaxWidth().padding(horizontal = 14.dp)) { onChange(font, it) }
    Row(
        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp, vertical = 2.dp).selectableGroup(),
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        LabelFont.entries.forEach { f ->
            val on = f == font
            Box(
                Modifier.height(38.dp).clip(CircleShape).selectable(on, role = Role.RadioButton) { onChange(f, style) }
                    .background(if (on) EditorAccent.copy(alpha = 0.18f) else EditorCardBg).padding(horizontal = 15.dp),
                contentAlignment = Alignment.Center
            ) { Text(f.label, color = if (on) EditorAccent else Color.White, fontSize = 14.sp, fontFamily = remember(f) { FontFamily(f.typeface) }) }
        }
    }
}

/** Ready-made colours, and a rainbow for any other one. [onColor]'s flag tells a finished pick from a sliding one. */
@Composable
private fun ColorRow(
    argb: Int,
    mixing: Boolean,
    onMixing: (Boolean) -> Unit,
    checkpoint: () -> Unit,
    onColor: (Int, Boolean) -> Unit
) {
    if (mixing) {
        val hsl = remember { FloatArray(3).also { androidx.core.graphics.ColorUtils.colorToHSL(argb, it) } }
        var hue by remember { mutableFloatStateOf(hsl[0]) }
        var light by remember { mutableFloatStateOf(hsl[2].coerceIn(0.1f, 0.95f)) }
        fun mixed(h: Float, l: Float) = Color.hsl(h.coerceIn(0f, 359.9f), 0.88f, l)
        ToneSlider(
            "Color", hue, 0f..360f, reset = 0f, step = 1f, track = (0..12).map { mixed(it * 29.9f, 0.55f) },
            display = { "${it.roundToInt()}°" }, checkpoint = checkpoint
        ) { hue = it; onColor(mixed(it, light).toArgb(), false) }
        ToneSlider(
            "Light", light, 0.1f..0.95f, reset = 0.55f, track = listOf(mixed(hue, 0.1f), mixed(hue, 0.55f), mixed(hue, 0.95f)), checkpoint = checkpoint
        ) { light = it; onColor(mixed(hue, it).toArgb(), false) }
    }
    Row(
        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 10.dp, vertical = 2.dp).selectableGroup(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Swatch("Any color", mixing || MARKUP_COLORS.none { it.second == argb }, Brush.sweepGradient((0..6).map { Color.hsl((it * 60f) % 360f, 0.9f, 0.6f) })) {
            onMixing(!mixing)
        }
        MARKUP_COLORS.forEach { (name, value) ->
            Swatch(name, !mixing && value == argb, SolidColor(Color(value))) {
                onMixing(false)
                if (value != argb) onColor(value, true)
            }
        }
    }
}

@Composable
private fun Swatch(name: String, on: Boolean, fill: Brush, onClick: () -> Unit) {
    Box(
        Modifier.size(42.dp).semantics { contentDescription = name }.clip(CircleShape).selectable(on, role = Role.RadioButton, onClick = onClick)
            .border(2.dp, if (on) Color.White else Color.Transparent, CircleShape),
        contentAlignment = Alignment.Center
    ) { Box(Modifier.size(29.dp).background(fill, CircleShape).border(1.dp, Color.White.copy(alpha = 0.22f), CircleShape)) }
}

/** Typing happens right over the photo, looking the way it will end up. */
@Composable
internal fun CaptionEditor(state: MarkupState, onDone: (Label, Long?) -> Unit) {
    val draft = state.typing ?: return
    var label by remember(draft.id) { mutableStateOf(draft.label) }
    val focus = remember { FocusRequester() }
    fun finish() {
        state.typing = null
        state.argb = label.argb
        state.font = label.font
        state.style = label.style
        onDone(label.copy(text = label.text.trim()), draft.id)
    }
    androidx.activity.compose.BackHandler { finish() }
    LaunchedEffect(Unit) { runCatching { focus.requestFocus() } }

    Column(
        Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.72f)).pointerInput(Unit) { detectTapGestures { finish() } }
            .statusBarsPadding().navigationBarsPadding().imePadding()
    ) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 6.dp), horizontalArrangement = Arrangement.SpaceBetween) {
            EditorChip("Cancel") { state.typing = null }
            EditorChip("Done", true, Icons.Rounded.Check) { finish() }
        }
        Box(Modifier.weight(1f).fillMaxWidth().padding(horizontal = 24.dp), contentAlignment = Alignment.Center) {
            val boxed = label.style == LabelStyle.BOX || label.style == LabelStyle.SOFT
            val ink = if (label.style == LabelStyle.BOX) Color(readableOn(label.argb)) else Color(label.argb)
            val back = when (label.style) {
                LabelStyle.BOX -> Color(label.argb)
                LabelStyle.SOFT -> Color(0x8C0C0F14)
                else -> Color.Transparent
            }
            BasicTextField(
                label.text, { label = label.copy(text = it.take(200)) },
                Modifier.focusRequester(focus).widthIn(min = 60.dp).background(back, androidx.compose.foundation.shape.RoundedCornerShape(12.dp))
                    .padding(horizontal = if (boxed) 14.dp else 0.dp, vertical = if (boxed) 6.dp else 0.dp)
                    .semantics { contentDescription = "Caption" },
                textStyle = TextStyle(
                    color = ink, fontSize = 30.sp, lineHeight = 37.sp, textAlign = TextAlign.Center, fontFamily = FontFamily(label.font.typeface),
                    shadow = if (boxed) null else Shadow(
                        if (label.style == LabelStyle.OUTLINE) Color(readableOn(label.argb)) else Color.Black.copy(alpha = 0.6f), blurRadius = 8f
                    )
                ),
                cursorBrush = SolidColor(if (label.style == LabelStyle.BOX) ink else EditorAccent),
                decorationBox = { field ->
                    Box(contentAlignment = Alignment.Center) {
                        if (label.text.isEmpty()) Text("Type something", color = ink.copy(alpha = 0.5f), fontSize = 30.sp, maxLines = 1)
                        field()
                    }
                }
            )
        }
        Column(
            // Touches between the buttons should not close the keyboard.
            Modifier.fillMaxWidth().pointerInput(Unit) { detectTapGestures { } }.padding(vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            LabelLook(label.font, label.style) { font, style -> label = label.copy(font = font, style = style) }
            ColorRow(label.argb, state.mixing, { state.mixing = it }, {}) { argb, _ -> label = label.copy(argb = argb) }
        }
    }
}

/** The list after typing: a new caption, a changed one, or one less when its text was cleared. */
internal fun List<MarkupItem>.withCaption(label: Label, id: Long?): List<MarkupItem> = when {
    id == null && label.text.isBlank() -> this
    id == null -> this + label.copy(id = nextId())
    label.text.isBlank() -> filter { it.id != id }
    else -> replacing(label.copy(id = id))
}
