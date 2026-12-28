package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import android.graphics.Paint as AndroidPaint
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.*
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
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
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
    visible: Rect,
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
                .pointerInput(visible) {
                    detectHorizontalDragGestures { change, _ ->
                        change.consume()
                        if (visible.width > 1f) {
                            divider = ((change.position.x - visible.left) / visible.width).coerceIn(0.03f, 0.97f)
                        }
                    }
                }
        ) {
            if (imgRect.width <= 1f || imgRect.height <= 1f) return@Canvas
            val splitX = visible.left + divider * visible.width
            clipRect(visible.left, visible.top, splitX, visible.bottom) {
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
                start = Offset(splitX, visible.top),
                end = Offset(splitX, visible.bottom),
                strokeWidth = 1.6.dp.toPx()
            )
            val centerY = visible.center.y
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
