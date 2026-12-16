package com.luminagallery.drive.ui.screens.editor

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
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
import androidx.compose.material3.rememberSliderState
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt

internal val EditorAccent = Color(0xFFA0EBD5)
internal val EditorMuted = Color(0xFFBEC5CD)
internal val EditorSurface = Color(0xFF15191F)

@Composable
internal fun EditorAction(
    icon: ImageVector,
    label: String,
    enabled: Boolean = true,
    onClick: () -> Unit
) {
    IconButton(onClick = onClick, enabled = enabled, modifier = Modifier.size(48.dp)) {
        Icon(icon, label, tint = if (enabled) Color.White else Color(0xFF626A75), modifier = Modifier.size(22.dp))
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
            Modifier.width(48.dp).height(30.dp)
                .background(if (selected) EditorAccent.copy(alpha = .17f) else Color.Transparent, CircleShape),
            contentAlignment = Alignment.Center
        ) {
            Icon(icon, null, tint = ink, modifier = Modifier.size(21.dp))
            if (changed) Box(Modifier.align(Alignment.TopEnd).padding(3.dp).size(5.dp).background(EditorAccent, CircleShape))
        }
        Text(label, color = ink, fontSize = 12.sp, lineHeight = 17.sp, maxLines = 1,
            fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium, overflow = TextOverflow.Ellipsis)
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
    Row(Modifier.heightIn(min = 48.dp).clip(CircleShape).clickable(role = Role.Button, onClick = onClick)
        .padding(vertical = 5.dp).background(if (selected) Color(0xFF21413D) else Color(0xFF252B33), CircleShape)
        .padding(horizontal = 14.dp, vertical = 7.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
        if (icon != null) Icon(icon, null, tint = ink, modifier = Modifier.size(18.dp))
        Text(label, color = ink, fontWeight = FontWeight.Medium, fontSize = 13.sp, maxLines = 1)
    }
}

/** A drag is one undo step. The buttons provide precision independent of screen width. */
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
        // Undo, reset and the precision buttons can all update the value externally.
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
                Row(Modifier.fillMaxWidth().padding(start = 16.dp, end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(label, fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = Color.White,
                        maxLines = 1, modifier = Modifier.weight(1f))
                    Text(display, fontSize = 15.sp, fontWeight = FontWeight.Bold, color = EditorAccent)
                    EditorAction(Icons.Rounded.Refresh, "Reset $label", value != reset) {
                        checkpoint()
                        onChange(reset)
                    }
                }
            }
            Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                if (compact) {
                    Text(label, color = EditorMuted, fontSize = 13.sp, maxLines = 1, modifier = Modifier.padding(start = 12.dp).width(78.dp))
                } else {
                    EditorAction(Icons.Rounded.Remove, "Decrease $label", value > range.start) { change(value - step) }
                }
                Slider(
                    state = sliderState, onValueChange = { change(range.start + it * span, true) },
                    onValueChangeFinished = { dragging = false },
                    modifier = Modifier.weight(1f).semantics {
                        contentDescription = label
                        stateDescription = display
                    },
                    colors = SliderDefaults.colors(thumbColor = EditorAccent, activeTrackColor = EditorAccent,
                        inactiveTrackColor = Color(0xFF39424C))
                )
                if (compact) {
                    Text(display, color = EditorAccent, fontSize = 13.sp, maxLines = 1,
                        modifier = Modifier.padding(start = 10.dp).width(52.dp))
                } else {
                    EditorAction(Icons.Rounded.Add, "Increase $label", value < range.endInclusive) { change(value + step) }
                }
            }
        }
    }
}
