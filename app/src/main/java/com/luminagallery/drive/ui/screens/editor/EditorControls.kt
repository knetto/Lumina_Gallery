package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import android.graphics.Paint as AndroidPaint
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Remove
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.rememberSliderState
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.abs
import kotlin.math.roundToInt

internal val EditorAccent = Color(0xFFA0EBD5)
internal val EditorWarmAmber = Color(0xFFF5B971)
internal val EditorClipBlue = Color(0xFF4BA8FF)
internal val EditorClipRed = Color(0xFFFF5252)
internal val EditorMuted = Color(0xFFBEC5CD)
internal val EditorSurface = Color(0xFF15191F)
internal val EditorPanelBg = Color(0xFF101318)
internal val EditorDockBg = Color(0xFF0A0C10)

@Composable
internal fun EditorAction(
    icon: ImageVector,
    label: String,
    enabled: Boolean = true,
    tint: Color? = null,
    onClick: () -> Unit
) {
    IconButton(onClick = onClick, enabled = enabled, modifier = Modifier.size(44.dp)) {
        Icon(
            icon,
            label,
            tint = tint ?: if (enabled) Color.White else Color(0xFF626A75),
            modifier = Modifier.size(21.dp)
        )
    }
}

@Composable
internal fun ToolButton(
    label: String,
    icon: ImageVector,
    selected: Boolean,
    modifier: Modifier = Modifier,
    changed: Boolean = false,
    onClick: () -> Unit
) {
    val ink = if (selected) EditorAccent else EditorMuted
    Column(
        modifier = modifier.clip(RoundedCornerShape(14.dp))
            .selectable(selected, role = Role.Tab, onClick = onClick)
            .then(if (changed) Modifier.semantics { stateDescription = "Edited" } else Modifier)
            .padding(vertical = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Box(
            Modifier.width(46.dp).height(28.dp)
                .background(if (selected) EditorAccent.copy(alpha = .17f) else Color.Transparent, CircleShape),
            contentAlignment = Alignment.Center
        ) {
            Icon(icon, null, tint = ink, modifier = Modifier.size(20.dp))
            if (changed) {
                Box(Modifier.align(Alignment.TopEnd).padding(3.dp).size(5.dp).background(EditorAccent, CircleShape))
            }
        }
        Text(
            label,
            color = ink,
            fontSize = 11.sp,
            lineHeight = 15.sp,
            maxLines = 1,
            fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
internal fun EditorChip(
    label: String,
    selected: Boolean = false,
    icon: ImageVector? = null,
    onClick: () -> Unit
) {
    val ink = if (selected) EditorAccent else Color.White
    Row(
        Modifier.heightIn(min = 40.dp).clip(CircleShape)
            .clickable(role = Role.Button, onClick = onClick)
            .padding(vertical = 3.dp)
            .background(if (selected) Color(0xFF21413D) else Color(0xFF232830), CircleShape)
            .border(
                width = 0.8.dp,
                color = if (selected) EditorAccent.copy(alpha = 0.45f) else Color.White.copy(alpha = 0.08f),
                shape = CircleShape
            )
            .padding(horizontal = 13.dp, vertical = 6.dp),
        horizontalArrangement = Arrangement.spacedBy(5.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        if (icon != null) Icon(icon, null, tint = ink, modifier = Modifier.size(16.dp))
        Text(label, color = ink, fontWeight = FontWeight.Medium, fontSize = 12.sp, maxLines = 1)
    }
}

/** A drag is one undo step. Kept intact for ReflectionControls and Retouch tools. */
@Composable
internal fun EditorSlider(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float> = -1f..1f,
    reset: Float = 0f,
    step: Float = .01f,
    degrees: Boolean = false,
    compact: Boolean = false,
    checkpoint: () -> Unit = {},
    onChange: (Float) -> Unit
) {
    key(label, range) {
        val span = range.endInclusive - range.start
        val fraction = ((value - range.start) / span).coerceIn(0f, 1f)
        val sliderState = rememberSliderState(fraction)
        SideEffect { sliderState.value = fraction }
        var dragging by remember { mutableStateOf(false) }
        val percent = (value * 100).roundToInt()
        val display = when {
            degrees -> String.format(java.util.Locale.US, "%.1f°", value)
            step < .01f -> String.format(java.util.Locale.US, "%.1f%%", value * 100)
            range.start >= 0f -> "$percent%"
            percent > 0 -> "+$percent"
            else -> "$percent"
        }
        fun change(raw: Float, continuous: Boolean = false) {
            val next = ((raw / step).roundToInt() * step).coerceIn(range.start, range.endInclusive)
            if (next == value) return
            if (!continuous || !dragging) checkpoint()
            dragging = continuous
            onChange(next)
        }
        Column {
            if (!compact) {
                Row(
                    Modifier.fillMaxWidth().padding(start = 16.dp, end = 4.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        label,
                        fontSize = 15.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = Color.White,
                        maxLines = 1,
                        modifier = Modifier.weight(1f)
                    )
                    Text(display, fontSize = 15.sp, fontWeight = FontWeight.Bold, color = EditorAccent)
                    EditorAction(Icons.Rounded.Refresh, "Reset $label", value != reset) {
                        checkpoint()
                        onChange(reset)
                    }
                }
            }
            Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                if (compact) {
                    Text(
                        label,
                        color = EditorMuted,
                        fontSize = 13.sp,
                        maxLines = 1,
                        modifier = Modifier.padding(start = 12.dp).width(78.dp)
                    )
                } else {
                    EditorAction(Icons.Rounded.Remove, "Decrease $label", value > range.start) {
                        change(value - step)
                    }
                }
                Slider(
                    state = sliderState,
                    onValueChange = { change(range.start + it * span, true) },
                    onValueChangeFinished = { dragging = false },
                    modifier = Modifier.weight(1f).semantics {
                        contentDescription = label
                        stateDescription = display
                    },
                    colors = SliderDefaults.colors(
                        thumbColor = EditorAccent,
                        activeTrackColor = EditorAccent,
                        inactiveTrackColor = Color(0xFF39424C)
                    )
                )
                if (compact) {
                    Text(
                        display,
                        color = EditorAccent,
                        fontSize = 13.sp,
                        maxLines = 1,
                        modifier = Modifier.padding(start = 10.dp).width(52.dp)
                    )
                } else {
                    EditorAction(Icons.Rounded.Add, "Increase $label", value < range.endInclusive) {
                        change(value + step)
                    }
                }
            }
        }
    }
}

/**
 * Apple / Lightroom-inspired tactile precision ruler dial with magnetic zero-detent,
 * proportional drag sensitivity, signed active tick bar, and double-tap / pill reset.
 */
@Composable
internal fun PrecisionRulerDial(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float> = -1f..1f,
    reset: Float = 0f,
    step: Float = 0.01f,
    valueFormatter: (Float) -> String = { v ->
        val p = (v * 100f).roundToInt()
        when {
            range.start >= 0f -> "$p"
            p > 0 -> "+$p"
            else -> "$p"
        }
    },
    checkpoint: () -> Unit = {},
    onDragStateChange: (Boolean) -> Unit = {},
    onChange: (Float) -> Unit
) {
    val haptic = LocalHapticFeedback.current
    val latestValue by rememberUpdatedState(value)
    val latestCheckpoint by rememberUpdatedState(checkpoint)
    val latestOnChange by rememberUpdatedState(onChange)
    val latestOnDragState by rememberUpdatedState(onDragStateChange)

    val span = (range.endInclusive - range.start).coerceAtLeast(0.001f)
    val isEdited = abs(value - reset) > step * 0.4f
    val display = valueFormatter(value)
    val activeTint = if (value < reset - step * 0.4f && range.start < reset) EditorWarmAmber else EditorAccent

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 14.dp, vertical = 2.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(bottom = 2.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = label,
                color = Color.White.copy(alpha = 0.88f),
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                modifier = Modifier.weight(1f)
            )
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(50))
                    .background(if (isEdited) activeTint.copy(alpha = 0.14f) else Color(0xFF1A1F27))
                    .clickable(enabled = isEdited) {
                        latestCheckpoint()
                        latestOnChange(reset)
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    }
                    .padding(horizontal = 10.dp, vertical = 3.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                Text(
                    text = display,
                    color = if (isEdited) activeTint else EditorMuted,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1
                )
                if (isEdited) {
                    Icon(
                        imageVector = Icons.Rounded.Refresh,
                        contentDescription = "Reset $label",
                        tint = activeTint,
                        modifier = Modifier.size(13.dp)
                    )
                }
            }
        }

        val tickCount = 41
        val zeroFraction = ((reset - range.start) / span).coerceIn(0f, 1f)
        val valFraction = ((value - range.start) / span).coerceIn(0f, 1f)

        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(38.dp)
                .semantics {
                    contentDescription = label
                    stateDescription = display
                }
                .pointerInput(label, range, step, reset) {
                    detectTapGestures(
                        onDoubleTap = {
                            if (abs(latestValue - reset) > step * 0.4f) {
                                latestCheckpoint()
                                latestOnChange(reset)
                                haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            }
                        }
                    )
                }
                .pointerInput(label, range, step, reset) {
                    var startValue = 0f
                    var totalDrag = 0f
                    var lastHapticBucket = Int.MIN_VALUE
                    var snappedDetent = false
                    detectHorizontalDragGestures(
                        onDragStart = {
                            startValue = latestValue
                            totalDrag = 0f
                            lastHapticBucket = ((startValue - range.start) / span * 20f).roundToInt()
                            snappedDetent = abs(startValue - reset) < step * 0.4f
                            latestCheckpoint()
                            latestOnDragState(true)
                        },
                        onDragEnd = { latestOnDragState(false) },
                        onDragCancel = { latestOnDragState(false) },
                        onHorizontalDrag = { change, dragAmount ->
                            change.consume()
                            totalDrag += dragAmount
                            val dragSpanPx = (size.width * 0.86f).coerceAtLeast(120f)
                            val raw = (startValue + (totalDrag / dragSpanPx) * span)
                                .coerceIn(range.start, range.endInclusive)
                            val snapWindow = span * 0.017f
                            val snapped = if (abs(raw - reset) <= snapWindow) {
                                if (!snappedDetent) {
                                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                    snappedDetent = true
                                }
                                reset
                            } else {
                                snappedDetent = false
                                ((raw / step).roundToInt() * step).coerceIn(range.start, range.endInclusive)
                            }
                            if (abs(snapped - latestValue) >= step * 0.4f) {
                                val bucket = ((snapped - range.start) / span * 20f).roundToInt()
                                if (bucket != lastHapticBucket && snapped != reset) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    lastHapticBucket = bucket
                                }
                                latestOnChange(snapped)
                            }
                        }
                    )
                }
        ) {
            val padX = 10.dp.toPx()
            val trackW = (size.width - padX * 2f).coerceAtLeast(1f)
            val baselineY = size.height * 0.56f
            val minFrac = minOf(zeroFraction, valFraction)
            val maxFrac = maxOf(zeroFraction, valFraction)

            // Subtle baseline
            drawLine(
                color = Color.White.copy(alpha = 0.08f),
                start = Offset(padX, baselineY),
                end = Offset(padX + trackW, baselineY),
                strokeWidth = 1.dp.toPx()
            )

            // Active highlighted bar from zero to current value
            if (isEdited) {
                drawLine(
                    color = activeTint.copy(alpha = 0.55f),
                    start = Offset(padX + minFrac * trackW, baselineY),
                    end = Offset(padX + maxFrac * trackW, baselineY),
                    strokeWidth = 2.4.dp.toPx(),
                    cap = StrokeCap.Round
                )
            }

            // Ruler ticks
            for (i in 0 until tickCount) {
                val f = i.toFloat() / (tickCount - 1)
                val x = padX + f * trackW
                val isMajor = i % 5 == 0
                val isCenter = abs(f - zeroFraction) < 0.013f
                val tickH = when {
                    isCenter -> 15.dp.toPx()
                    isMajor -> 11.dp.toPx()
                    else -> 6.5.dp.toPx()
                }
                val insideActive = isEdited && f in (minFrac - 0.005f)..(maxFrac + 0.005f)
                val tickColor = when {
                    insideActive -> activeTint
                    isCenter -> Color.White.copy(alpha = 0.72f)
                    isMajor -> Color.White.copy(alpha = 0.34f)
                    else -> Color.White.copy(alpha = 0.16f)
                }
                drawLine(
                    color = tickColor,
                    start = Offset(x, baselineY - tickH * 0.5f),
                    end = Offset(x, baselineY + tickH * 0.5f),
                    strokeWidth = if (isCenter || isMajor) 1.5.dp.toPx() else 1.dp.toPx(),
                    cap = StrokeCap.Round
                )
            }

            // Zero anchor dot above center tick
            if (range.start < reset && range.endInclusive > reset) {
                drawCircle(
                    color = if (!isEdited) Color.White.copy(alpha = 0.85f) else Color.White.copy(alpha = 0.38f),
                    radius = 2.dp.toPx(),
                    center = Offset(padX + zeroFraction * trackW, 4.dp.toPx())
                )
            }

            // Tactile thumb indicator
            val thumbX = padX + valFraction * trackW
            drawCircle(
                color = EditorDockBg,
                radius = 7.5.dp.toPx(),
                center = Offset(thumbX, baselineY)
            )
            drawCircle(
                color = if (isEdited) activeTint else Color.White,
                radius = 5.5.dp.toPx(),
                center = Offset(thumbX, baselineY)
            )
        }
    }
}

/**
 * Apple Photos / Darkroom-style circular progress ring button.
 * Tap to select; double-tap to reset that single adjustment.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
internal fun RingToolButton(
    label: String,
    icon: ImageVector,
    selected: Boolean,
    normalizedValue: Float,
    modifier: Modifier = Modifier,
    onSelect: () -> Unit,
    onReset: () -> Unit
) {
    val haptic = LocalHapticFeedback.current
    val isEdited = abs(normalizedValue) > 0.004f
    val ringTint = if (normalizedValue < 0f) EditorWarmAmber else EditorAccent
    val iconTint = when {
        selected && isEdited -> ringTint
        selected -> EditorAccent
        isEdited -> ringTint
        else -> EditorMuted
    }

    Column(
        modifier = modifier
            .widthIn(min = 60.dp)
            .clip(RoundedCornerShape(12.dp))
            .combinedClickable(
                onClick = onSelect,
                onDoubleClick = {
                    if (isEdited) {
                        onReset()
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    } else {
                        onSelect()
                    }
                }
            )
            .padding(horizontal = 4.dp, vertical = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Box(
            modifier = Modifier.size(42.dp),
            contentAlignment = Alignment.Center
        ) {
            Canvas(Modifier.fillMaxSize()) {
                val strokeW = 2.dp.toPx()
                drawCircle(
                    color = if (selected) iconTint.copy(alpha = 0.28f) else Color.White.copy(alpha = 0.12f),
                    style = Stroke(width = strokeW)
                )
                if (selected) {
                    drawCircle(color = iconTint.copy(alpha = 0.12f))
                }
                if (isEdited) {
                    val sweep = (normalizedValue.coerceIn(-1f, 1f) * 359f)
                    drawArc(
                        color = ringTint,
                        startAngle = -90f,
                        sweepAngle = sweep,
                        useCenter = false,
                        style = Stroke(width = 2.4.dp.toPx(), cap = StrokeCap.Round)
                    )
                }
            }
            Icon(
                imageVector = icon,
                contentDescription = label,
                tint = iconTint,
                modifier = Modifier.size(19.dp)
            )
        }
        Spacer(Modifier.height(2.dp))
        Text(
            text = label,
            color = if (selected || isEdited) Color.White else EditorMuted,
            fontSize = 11.sp,
            fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
internal fun <T> SubCategoryPillBar(
    items: List<Pair<T, Boolean>>,
    selected: T,
    labelOf: (T) -> String,
    onSelect: (T) -> Unit
) {
    LazyRow(
        modifier = Modifier.fillMaxWidth().padding(bottom = 2.dp),
        contentPadding = PaddingValues(horizontal = 12.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally)
    ) {
        items(items) { (item, hasEdits) ->
            val isSelected = item == selected
            Row(
                modifier = Modifier
                    .height(30.dp)
                    .clip(CircleShape)
                    .background(
                        if (isSelected) Color(0xFF1F3834) else Color(0xFF181C23),
                        CircleShape
                    )
                    .border(
                        width = 0.8.dp,
                        color = if (isSelected) EditorAccent.copy(alpha = 0.55f) else Color.White.copy(alpha = 0.08f),
                        shape = CircleShape
                    )
                    .clickable(role = Role.Tab) { onSelect(item) }
                    .padding(horizontal = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                Text(
                    text = labelOf(item),
                    color = if (isSelected) EditorAccent else Color.White.copy(alpha = 0.78f),
                    fontSize = 12.sp,
                    fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Medium,
                    maxLines = 1
                )
                if (hasEdits) {
                    Box(
                        modifier = Modifier
                            .size(5.dp)
                            .background(EditorAccent, CircleShape)
                    )
                }
            }
        }
    }
}

@Composable
internal fun CompactHistogramCard(
    histogram: ImageHistogram,
    clippingEnabled: Boolean,
    modifier: Modifier = Modifier,
    onToggleClipping: () -> Unit
) {
    val shape = RoundedCornerShape(10.dp)
    Box(
        modifier = modifier
            .size(width = 98.dp, height = 40.dp)
            .clip(shape)
            .background(Color(0xBC0A0D12), shape)
            .border(
                width = 0.9.dp,
                color = if (clippingEnabled) EditorAccent.copy(alpha = 0.65f) else Color.White.copy(alpha = 0.16f),
                shape = shape
            )
            .clickable(onClick = onToggleClipping)
            .semantics {
                contentDescription = if (clippingEnabled) {
                    "Histogram, clipping warnings enabled, tap to disable"
                } else {
                    "Histogram, tap to toggle clipping warnings"
                }
            }
            .padding(horizontal = 6.dp, vertical = 5.dp)
    ) {
        Canvas(Modifier.fillMaxSize()) {
            val w = size.width
            val h = size.height
            fun drawChannel(bins: FloatArray, color: Color, blend: BlendMode = BlendMode.Plus) {
                if (bins.isEmpty()) return
                val path = Path().apply {
                    moveTo(0f, h)
                    val last = (bins.size - 1).coerceAtLeast(1)
                    for (i in bins.indices) {
                        val x = (i.toFloat() / last) * w
                        val y = h - bins[i].coerceIn(0f, 1f) * (h - 2f)
                        lineTo(x, y)
                    }
                    lineTo(w, h)
                    close()
                }
                drawPath(path = path, color = color, blendMode = blend)
            }
            drawChannel(histogram.r, Color(0x70FF4A4A))
            drawChannel(histogram.g, Color(0x704BE07A))
            drawChannel(histogram.b, Color(0x704E8BFF))
            drawChannel(histogram.luma, Color(0x45FFFFFF), BlendMode.SrcOver)

            val tri = 5.dp.toPx()
            if (histogram.shadowClipped) {
                val p = Path().apply {
                    moveTo(0f, 0f)
                    lineTo(tri, 0f)
                    lineTo(0f, tri)
                    close()
                }
                drawPath(p, EditorClipBlue)
            }
            if (histogram.highlightClipped) {
                val p = Path().apply {
                    moveTo(w, 0f)
                    lineTo(w - tri, 0f)
                    lineTo(w, tri)
                    close()
                }
                drawPath(p, EditorClipRed)
            }
        }
    }
}

@Composable
internal fun SplitCompareOverlay(
    original: Bitmap,
    imgRect: Rect,
    straightenDeg: Float,
    perspectiveV: Float,
    perspectiveH: Float,
    modifier: Modifier = Modifier
) {
    var divider by remember { mutableFloatStateOf(0.5f) }
    val androidPaint = remember {
        AndroidPaint(AndroidPaint.ANTI_ALIAS_FLAG or AndroidPaint.FILTER_BITMAP_FLAG)
    }

    Box(modifier = modifier.fillMaxSize()) {
        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(imgRect) {
                    detectHorizontalDragGestures { change, _ ->
                        change.consume()
                        if (imgRect.width > 1f) {
                            divider = ((change.position.x - imgRect.left) / imgRect.width).coerceIn(0.03f, 0.97f)
                        }
                    }
                }
        ) {
            if (imgRect.width <= 1f || imgRect.height <= 1f) return@Canvas
            val splitX = imgRect.left + divider * imgRect.width
            clipRect(imgRect.left, imgRect.top, splitX, imgRect.bottom) {
                drawIntoCanvas { canvas ->
                    val geom = buildGeometryMatrix(
                        width = original.width.toFloat(),
                        height = original.height.toFloat(),
                        straightenDeg = straightenDeg,
                        perspectiveV = perspectiveV,
                        perspectiveH = perspectiveH
                    )
                    geom.postScale(
                        imgRect.width / original.width.toFloat().coerceAtLeast(1f),
                        imgRect.height / original.height.toFloat().coerceAtLeast(1f)
                    )
                    geom.postTranslate(imgRect.left, imgRect.top)
                    canvas.nativeCanvas.drawBitmap(original, geom, androidPaint)
                }
            }

            // Crisp split divider + draggable handle
            drawLine(
                color = Color.White,
                start = Offset(splitX, imgRect.top),
                end = Offset(splitX, imgRect.bottom),
                strokeWidth = 1.6.dp.toPx()
            )
            val centerY = imgRect.center.y
            drawCircle(
                color = Color.Black.copy(alpha = 0.65f),
                radius = 15.dp.toPx(),
                center = Offset(splitX, centerY)
            )
            drawCircle(
                color = Color.White,
                radius = 14.dp.toPx(),
                center = Offset(splitX, centerY),
                style = Stroke(width = 1.6.dp.toPx())
            )
            val arrowDx = 5.dp.toPx()
            val arrowDy = 4.dp.toPx()
            val leftArrow = Path().apply {
                moveTo(splitX - arrowDx - 2.dp.toPx(), centerY)
                lineTo(splitX - 2.dp.toPx(), centerY - arrowDy)
                lineTo(splitX - 2.dp.toPx(), centerY + arrowDy)
                close()
            }
            val rightArrow = Path().apply {
                moveTo(splitX + arrowDx + 2.dp.toPx(), centerY)
                lineTo(splitX + 2.dp.toPx(), centerY - arrowDy)
                lineTo(splitX + 2.dp.toPx(), centerY + arrowDy)
                close()
            }
            drawPath(leftArrow, Color.White)
            drawPath(rightArrow, Color.White)
        }

        // Before / After corner labels
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 10.dp)
                .align(Alignment.BottomCenter),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            SplitPillLabel("ORIGINAL")
            SplitPillLabel("EDITED", accent = true)
        }
    }
}

@Composable
private fun SplitPillLabel(text: String, accent: Boolean = false) {
    Box(
        modifier = Modifier
            .clip(CircleShape)
            .background(Color.Black.copy(alpha = 0.62f))
            .border(
                0.8.dp,
                if (accent) EditorAccent.copy(alpha = 0.55f) else Color.White.copy(alpha = 0.25f),
                CircleShape
            )
            .padding(horizontal = 10.dp, vertical = 4.dp)
    ) {
        Text(
            text = text,
            color = if (accent) EditorAccent else Color.White,
            fontSize = 10.sp,
            fontWeight = FontWeight.Bold,
            letterSpacing = 0.9.sp
        )
    }
}
