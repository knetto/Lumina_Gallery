package com.luminagallery.drive.ui.screens.editor

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.abs
import kotlin.math.roundToInt

internal enum class CurveChannel(val label: String, val tint: Color) {
    MASTER("RGB", Color.White),
    RED("R", Color(0xFFFF6B6B)),
    GREEN("G", Color(0xFF5CE38D)),
    BLUE("B", Color(0xFF5CA3FF))
}

internal enum class HslAxis(val label: String) {
    HUE("Hue"),
    SATURATION("Sat"),
    LUMINANCE("Lum")
}

internal enum class GradeZone(val label: String) {
    SHADOWS("Shadows"),
    HIGHLIGHTS("Highlights"),
    BALANCE("Balance")
}

@Composable
internal fun InteractiveToneCurvePanel(
    curves: ToneCurveSet,
    lumaHistogram: FloatArray?,
    checkpoint: () -> Unit,
    onChange: (ToneCurveSet) -> Unit
) {
    val haptic = LocalHapticFeedback.current
    val density = LocalDensity.current
    var channel by remember { mutableStateOf(CurveChannel.MASTER) }
    var draggingIdx by remember { mutableStateOf<Int?>(null) }

    val latestCurves by rememberUpdatedState(curves)
    val latestChannel by rememberUpdatedState(channel)
    val latestCheckpoint by rememberUpdatedState(checkpoint)
    val latestOnChange by rememberUpdatedState(onChange)

    fun nodesFor(set: ToneCurveSet, ch: CurveChannel): List<CurveNode> = when (ch) {
        CurveChannel.MASTER -> set.master
        CurveChannel.RED -> set.red
        CurveChannel.GREEN -> set.green
        CurveChannel.BLUE -> set.blue
    }

    fun replaceChannel(set: ToneCurveSet, ch: CurveChannel, nodes: List<CurveNode>): ToneCurveSet = when (ch) {
        CurveChannel.MASTER -> set.copy(master = nodes)
        CurveChannel.RED -> set.copy(red = nodes)
        CurveChannel.GREEN -> set.copy(green = nodes)
        CurveChannel.BLUE -> set.copy(blue = nodes)
    }

    val activeNodes = nodesFor(curves, channel)
    val activeLinear = ToneCurveSet.isLinearCurve(activeNodes)

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp, vertical = 2.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            CurveChannel.entries.forEach { ch ->
                val selected = ch == channel
                val edited = !ToneCurveSet.isLinearCurve(nodesFor(curves, ch))
                Row(
                    modifier = Modifier
                        .height(28.dp)
                        .clip(CircleShape)
                        .background(if (selected) ch.tint.copy(alpha = 0.18f) else Color(0xFF1A1F27), CircleShape)
                        .border(
                            0.8.dp,
                            if (selected) ch.tint.copy(alpha = 0.7f) else Color.White.copy(alpha = 0.08f),
                            CircleShape
                        )
                        .clickable(role = Role.Tab) { channel = ch }
                        .padding(horizontal = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Text(
                        text = ch.label,
                        color = if (selected) ch.tint else Color.White.copy(alpha = 0.72f),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold
                    )
                    if (edited) {
                        Box(Modifier.size(4.dp).background(ch.tint, CircleShape))
                    }
                }
            }
            Spacer(Modifier.weight(1f))
            CurveMiniChip("S-Curve") {
                latestCheckpoint()
                latestOnChange(replaceChannel(latestCurves, latestChannel, CURVE_MEDIUM_S))
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            }
            CurveMiniChip("Matte") {
                latestCheckpoint()
                latestOnChange(replaceChannel(latestCurves, latestChannel, CURVE_MATTE_FADE))
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            }
            IconButton(
                onClick = {
                    if (!activeLinear) {
                        latestCheckpoint()
                        latestOnChange(replaceChannel(latestCurves, latestChannel, CURVE_LINEAR))
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    }
                },
                enabled = !activeLinear,
                modifier = Modifier.size(28.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Refresh,
                    contentDescription = "Reset ${channel.label} curve",
                    tint = if (!activeLinear) EditorAccent else Color(0xFF565E69),
                    modifier = Modifier.size(16.dp)
                )
            }
        }

        val hitRadiusPx = with(density) { 26.dp.toPx() }
        val activeDraggedNode = draggingIdx?.let { activeNodes.getOrNull(it) }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(112.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(Color(0xFF0B0D12))
                .border(0.8.dp, Color.White.copy(alpha = 0.12f), RoundedCornerShape(12.dp))
        ) {
            Canvas(
                modifier = Modifier
                    .fillMaxSize()
                    .pointerInput(channel, hitRadiusPx) {
                        fun toNorm(pos: Offset): Offset {
                            val pad = 10.dp.toPx()
                            val w = (size.width - pad * 2f).coerceAtLeast(1f)
                            val h = (size.height - pad * 2f).coerceAtLeast(1f)
                            val nx = ((pos.x - pad) / w).coerceIn(0f, 1f)
                            val ny = (1f - (pos.y - pad) / h).coerceIn(0f, 1f)
                            return Offset(nx, ny)
                        }

                        fun toScreen(node: CurveNode): Offset {
                            val pad = 10.dp.toPx()
                            val w = (size.width - pad * 2f).coerceAtLeast(1f)
                            val h = (size.height - pad * 2f).coerceAtLeast(1f)
                            return Offset(pad + node.x * w, pad + (1f - node.y) * h)
                        }

                        detectTapGestures(
                            onDoubleTap = { pos ->
                                val nodes = nodesFor(latestCurves, latestChannel).toMutableList()
                                val hitIdx = nodes.indexOfFirst { (toScreen(it) - pos).getDistance() < hitRadiusPx }
                                if (hitIdx > 0 && hitIdx < nodes.lastIndex && nodes.size > 2) {
                                    latestCheckpoint()
                                    nodes.removeAt(hitIdx)
                                    latestOnChange(replaceChannel(latestCurves, latestChannel, nodes))
                                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                }
                            },
                            onTap = { pos ->
                                val nodes = nodesFor(latestCurves, latestChannel).toMutableList()
                                val hitIdx = nodes.indexOfFirst { (toScreen(it) - pos).getDistance() < hitRadiusPx }
                                if (hitIdx == -1 && nodes.size < 7) {
                                    val n = toNorm(pos)
                                    if (n.x in 0.05f..0.95f && nodes.none { abs(it.x - n.x) < 0.05f }) {
                                        val curveY = sampleCurveValue(nodes, n.x)
                                        if (abs(n.y - curveY) < 0.22f) {
                                            latestCheckpoint()
                                            nodes.add(CurveNode(n.x, n.y))
                                            nodes.sortBy { it.x }
                                            latestOnChange(replaceChannel(latestCurves, latestChannel, nodes))
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        }
                                    }
                                }
                            }
                        )
                    }
                    .pointerInput(channel, hitRadiusPx) {
                        var activeIdx: Int? = null
                        fun toNorm(pos: Offset): Offset {
                            val pad = 10.dp.toPx()
                            val w = (size.width - pad * 2f).coerceAtLeast(1f)
                            val h = (size.height - pad * 2f).coerceAtLeast(1f)
                            val nx = ((pos.x - pad) / w).coerceIn(0f, 1f)
                            val ny = (1f - (pos.y - pad) / h).coerceIn(0f, 1f)
                            return Offset(nx, ny)
                        }

                        fun toScreen(node: CurveNode): Offset {
                            val pad = 10.dp.toPx()
                            val w = (size.width - pad * 2f).coerceAtLeast(1f)
                            val h = (size.height - pad * 2f).coerceAtLeast(1f)
                            return Offset(pad + node.x * w, pad + (1f - node.y) * h)
                        }

                        detectDragGestures(
                            onDragStart = { pos ->
                                val nodes = nodesFor(latestCurves, latestChannel).toMutableList()
                                var hitIdx = nodes.indexOfFirst { (toScreen(it) - pos).getDistance() < hitRadiusPx }
                                if (hitIdx == -1 && nodes.size < 7) {
                                    val n = toNorm(pos)
                                    if (n.x in 0.05f..0.95f && nodes.none { abs(it.x - n.x) < 0.05f }) {
                                        val curveY = sampleCurveValue(nodes, n.x)
                                        if (abs(n.y - curveY) < 0.22f) {
                                            latestCheckpoint()
                                            nodes.add(CurveNode(n.x, n.y))
                                            nodes.sortBy { it.x }
                                            hitIdx = nodes.indexOfFirst { abs(it.x - n.x) < 0.002f }
                                            latestOnChange(replaceChannel(latestCurves, latestChannel, nodes))
                                        }
                                    }
                                } else if (hitIdx != -1) {
                                    latestCheckpoint()
                                }
                                activeIdx = hitIdx.takeIf { it >= 0 }
                                draggingIdx = activeIdx
                            },
                            onDragEnd = {
                                activeIdx = null
                                draggingIdx = null
                            },
                            onDragCancel = {
                                activeIdx = null
                                draggingIdx = null
                            },
                            onDrag = { change, _ ->
                                val idx = activeIdx ?: return@detectDragGestures
                                change.consume()
                                val nodes = nodesFor(latestCurves, latestChannel).toMutableList()
                                if (idx !in nodes.indices) return@detectDragGestures
                                val n = toNorm(change.position)
                                val minX = if (idx == 0) 0f else nodes[idx - 1].x + 0.045f
                                val maxX = if (idx == nodes.lastIndex) 1f else nodes[idx + 1].x - 0.045f
                                val clampedX = when (idx) {
                                    0 -> 0f
                                    nodes.lastIndex -> 1f
                                    else -> n.x.coerceIn(minX, maxX)
                                }
                                nodes[idx] = CurveNode(clampedX, n.y.coerceIn(0f, 1f))
                                latestOnChange(replaceChannel(latestCurves, latestChannel, nodes))
                            }
                        )
                    }
            ) {
                val pad = 10.dp.toPx()
                val w = (size.width - pad * 2f).coerceAtLeast(1f)
                val h = (size.height - pad * 2f).coerceAtLeast(1f)

                // Subtle luminance histogram backdrop
                if (lumaHistogram != null && lumaHistogram.isNotEmpty()) {
                    val histPath = Path().apply {
                        moveTo(pad, pad + h)
                        val last = (lumaHistogram.size - 1).coerceAtLeast(1)
                        for (i in lumaHistogram.indices) {
                            val hx = pad + (i.toFloat() / last) * w
                            val hy = pad + h - lumaHistogram[i].coerceIn(0f, 1f) * h * 0.85f
                            lineTo(hx, hy)
                        }
                        lineTo(pad + w, pad + h)
                        close()
                    }
                    drawPath(histPath, Color.White.copy(alpha = 0.08f))
                }

                // 4x4 grid + diagonal identity reference
                for (g in 1..3) {
                    val f = g * 0.25f
                    drawLine(
                        color = Color.White.copy(alpha = 0.08f),
                        start = Offset(pad + w * f, pad),
                        end = Offset(pad + w * f, pad + h),
                        strokeWidth = 0.75.dp.toPx()
                    )
                    drawLine(
                        color = Color.White.copy(alpha = 0.08f),
                        start = Offset(pad, pad + h * f),
                        end = Offset(pad + w, pad + h * f),
                        strokeWidth = 0.75.dp.toPx()
                    )
                }
                drawLine(
                    color = Color.White.copy(alpha = 0.16f),
                    start = Offset(pad, pad + h),
                    end = Offset(pad + w, pad),
                    strokeWidth = 0.9.dp.toPx()
                )

                fun drawSpline(nodes: List<CurveNode>, color: Color, strokeDp: Float) {
                    val lut = buildCurveLut256(nodes)
                    val path = Path().apply {
                        for (i in 0..64) {
                            val idx = ((i / 64f) * 255f).roundToInt().coerceIn(0, 255)
                            val sx = pad + (i / 64f) * w
                            val sy = pad + (1f - lut[idx]) * h
                            if (i == 0) moveTo(sx, sy) else lineTo(sx, sy)
                        }
                    }
                    drawPath(path, color, style = Stroke(width = strokeDp.dp.toPx(), cap = StrokeCap.Round))
                }

                // Inactive edited channels faintly behind active curve
                for (ch in CurveChannel.entries) {
                    if (ch == channel) continue
                    val nodes = nodesFor(curves, ch)
                    if (!ToneCurveSet.isLinearCurve(nodes)) {
                        drawSpline(nodes, ch.tint.copy(alpha = 0.28f), 1.3f)
                    }
                }

                // Active channel spline
                drawSpline(activeNodes, channel.tint, 2.2f)

                // Control nodes
                for ((idx, node) in activeNodes.withIndex()) {
                    val cx = pad + node.x * w
                    val cy = pad + (1f - node.y) * h
                    val isDragging = idx == draggingIdx
                    if (isDragging) {
                        drawCircle(
                            color = channel.tint.copy(alpha = 0.24f),
                            radius = 12.dp.toPx(),
                            center = Offset(cx, cy)
                        )
                    }
                    drawCircle(
                        color = Color(0xFF0B0D12),
                        radius = if (isDragging) 6.dp.toPx() else 4.8.dp.toPx(),
                        center = Offset(cx, cy)
                    )
                    drawCircle(
                        color = channel.tint,
                        radius = if (isDragging) 5.5.dp.toPx() else 4.2.dp.toPx(),
                        center = Offset(cx, cy),
                        style = Stroke(width = 1.8.dp.toPx())
                    )
                }
            }

            if (activeDraggedNode != null) {
                val inVal = (activeDraggedNode.x * 255f).roundToInt()
                val outVal = (activeDraggedNode.y * 255f).roundToInt()
                Text(
                    text = "$inVal → $outVal",
                    color = channel.tint,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(8.dp)
                        .background(Color.Black.copy(alpha = 0.72f), CircleShape)
                        .padding(horizontal = 8.dp, vertical = 2.dp)
                )
            }
        }
    }
}

@Composable
private fun CurveMiniChip(label: String, onClick: () -> Unit) {
    Box(
        modifier = Modifier
            .height(26.dp)
            .clip(CircleShape)
            .background(Color(0xFF1D222B))
            .border(0.7.dp, Color.White.copy(alpha = 0.10f), CircleShape)
            .clickable(onClick = onClick)
            .padding(horizontal = 9.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(label, color = Color.White.copy(alpha = 0.85f), fontSize = 11.sp, fontWeight = FontWeight.Medium)
    }
}

@Composable
internal fun HslColorMixerPanel(
    hsl: Map<HslBand, HslChannelShift>,
    checkpoint: () -> Unit,
    onChange: (Map<HslBand, HslChannelShift>) -> Unit
) {
    val haptic = LocalHapticFeedback.current
    var selectedBand by remember { mutableStateOf(HslBand.BLUE) }
    var selectedAxis by remember { mutableStateOf(HslAxis.SATURATION) }

    val shift = hsl[selectedBand] ?: HslChannelShift()
    val hasBandEdits = !shift.isZero
    val hasAnyHsl = hsl.values.any { !it.isZero }

    val activeValue = when (selectedAxis) {
        HslAxis.HUE -> shift.hue
        HslAxis.SATURATION -> shift.saturation
        HslAxis.LUMINANCE -> shift.luminance
    }

    fun updateShift(newValue: Float) {
        val nextShift = when (selectedAxis) {
            HslAxis.HUE -> shift.copy(hue = newValue)
            HslAxis.SATURATION -> shift.copy(saturation = newValue)
            HslAxis.LUMINANCE -> shift.copy(luminance = newValue)
        }
        val nextMap = hsl.toMutableMap()
        if (nextShift.isZero) nextMap.remove(selectedBand) else nextMap[selectedBand] = nextShift
        onChange(nextMap)
    }

    Column(
        modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        // 8-color swatch row
        LazyRow(
            modifier = Modifier.fillMaxWidth(),
            contentPadding = PaddingValues(horizontal = 12.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp, Alignment.CenterHorizontally)
        ) {
            items(HslBand.entries) { band ->
                val isSelected = band == selectedBand
                val bandEdited = hsl[band]?.isZero == false
                val swatch = Color(band.swatchArgb)
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    modifier = Modifier
                        .clip(RoundedCornerShape(10.dp))
                        .clickable(role = Role.RadioButton) { selectedBand = band }
                        .padding(horizontal = 2.dp, vertical = 2.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(28.dp)
                            .border(
                                width = if (isSelected) 2.2.dp else 1.dp,
                                color = if (isSelected) Color.White else Color.White.copy(alpha = 0.22f),
                                shape = CircleShape
                            )
                            .padding(3.dp)
                            .background(swatch, CircleShape)
                    )
                    Spacer(Modifier.height(3.dp))
                    Box(
                        modifier = Modifier
                            .size(4.dp)
                            .background(if (bandEdited) EditorAccent else Color.Transparent, CircleShape)
                    )
                }
            }
        }

        // Hue / Sat / Lum toggle + Reset
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            HslAxis.entries.forEach { axis ->
                val isSelected = axis == selectedAxis
                val axisEdited = when (axis) {
                    HslAxis.HUE -> abs(shift.hue) > 0.002f
                    HslAxis.SATURATION -> abs(shift.saturation) > 0.002f
                    HslAxis.LUMINANCE -> abs(shift.luminance) > 0.002f
                }
                Row(
                    modifier = Modifier
                        .height(28.dp)
                        .clip(CircleShape)
                        .background(if (isSelected) Color(0xFF21413D) else Color(0xFF1A1F27), CircleShape)
                        .border(
                            0.8.dp,
                            if (isSelected) EditorAccent.copy(alpha = 0.55f) else Color.White.copy(alpha = 0.08f),
                            CircleShape
                        )
                        .clickable(role = Role.Tab) { selectedAxis = axis }
                        .padding(horizontal = 11.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Text(
                        axis.label,
                        color = if (isSelected) EditorAccent else Color.White.copy(alpha = 0.8f),
                        fontSize = 11.sp,
                        fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Medium
                    )
                    if (axisEdited) {
                        Box(Modifier.size(4.dp).background(EditorAccent, CircleShape))
                    }
                }
            }
            Spacer(Modifier.weight(1f))
            if (hasBandEdits) {
                CurveMiniChip("Reset ${selectedBand.label}") {
                    checkpoint()
                    onChange(hsl - selectedBand)
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                }
            } else if (hasAnyHsl) {
                CurveMiniChip("Reset all") {
                    checkpoint()
                    onChange(emptyMap())
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                }
            }
        }

        PrecisionRulerDial(
            label = "${selectedBand.label} ${selectedAxis.label}",
            value = activeValue,
            range = -1f..1f,
            reset = 0f,
            step = 0.01f,
            valueFormatter = { v ->
                if (selectedAxis == HslAxis.HUE) {
                    val deg = (v * 36f).roundToInt()
                    if (deg > 0) "+${deg}°" else "${deg}°"
                } else {
                    val p = (v * 100f).roundToInt()
                    if (p > 0) "+$p" else "$p"
                }
            },
            checkpoint = checkpoint,
            onChange = ::updateShift
        )
    }
}

@Composable
internal fun ColorGradingPanel(
    grade: SplitToneGrade,
    checkpoint: () -> Unit,
    onChange: (SplitToneGrade) -> Unit
) {
    val haptic = LocalHapticFeedback.current
    var zone by remember { mutableStateOf(GradeZone.SHADOWS) }
    val latestGrade by rememberUpdatedState(grade)
    val latestCheckpoint by rememberUpdatedState(checkpoint)
    val latestOnChange by rememberUpdatedState(onChange)

    Column(
        modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            GradeZone.entries.forEach { z ->
                val isSelected = z == zone
                val edited = when (z) {
                    GradeZone.SHADOWS -> grade.shadowSat > 0.005f
                    GradeZone.HIGHLIGHTS -> grade.highlightSat > 0.005f
                    GradeZone.BALANCE -> abs(grade.balance) > 0.01f
                }
                Row(
                    modifier = Modifier
                        .height(28.dp)
                        .clip(CircleShape)
                        .background(if (isSelected) Color(0xFF21413D) else Color(0xFF1A1F27), CircleShape)
                        .border(
                            0.8.dp,
                            if (isSelected) EditorAccent.copy(alpha = 0.55f) else Color.White.copy(alpha = 0.08f),
                            CircleShape
                        )
                        .clickable(role = Role.Tab) { zone = z }
                        .padding(horizontal = 11.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Text(
                        z.label,
                        color = if (isSelected) EditorAccent else Color.White.copy(alpha = 0.8f),
                        fontSize = 11.sp,
                        fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Medium
                    )
                    if (edited) {
                        Box(Modifier.size(4.dp).background(EditorAccent, CircleShape))
                    }
                }
            }
            Spacer(Modifier.weight(1f))
            if (!grade.isZero || abs(grade.balance) > 0.01f) {
                CurveMiniChip("Reset") {
                    latestCheckpoint()
                    latestOnChange(SplitToneGrade())
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                }
            }
        }

        if (zone == GradeZone.BALANCE) {
            PrecisionRulerDial(
                label = "Shadow ↔ Highlight Balance",
                value = grade.balance,
                range = -1f..1f,
                reset = 0f,
                step = 0.02f,
                checkpoint = checkpoint,
                onChange = { onChange(grade.copy(balance = it)) }
            )
        } else {
            val isShadow = zone == GradeZone.SHADOWS
            val activeHue = if (isShadow) grade.shadowHue else grade.highlightHue
            val activeSat = if (isShadow) grade.shadowSat else grade.highlightSat

            HueSpectrumBar(
                hueDeg = activeHue,
                checkpoint = checkpoint,
                onHueChange = { nextHue ->
                    val cur = latestGrade
                    val next = if (isShadow) {
                        cur.copy(
                            shadowHue = nextHue,
                            shadowSat = if (cur.shadowSat < 0.01f) 0.25f else cur.shadowSat
                        )
                    } else {
                        cur.copy(
                            highlightHue = nextHue,
                            highlightSat = if (cur.highlightSat < 0.01f) 0.25f else cur.highlightSat
                        )
                    }
                    latestOnChange(next)
                }
            )

            PrecisionRulerDial(
                label = "${zone.label} Tint",
                value = activeSat,
                range = 0f..1f,
                reset = 0f,
                step = 0.01f,
                valueFormatter = { "${(it * 100f).roundToInt()}%" },
                checkpoint = checkpoint,
                onChange = { sat ->
                    onChange(if (isShadow) grade.copy(shadowSat = sat) else grade.copy(highlightSat = sat))
                }
            )
        }
    }
}

@Composable
private fun HueSpectrumBar(
    hueDeg: Float,
    checkpoint: () -> Unit,
    onHueChange: (Float) -> Unit
) {
    val latestCheckpoint by rememberUpdatedState(checkpoint)
    val latestOnHueChange by rememberUpdatedState(onHueChange)
    val spectrumColors = remember {
        listOf(
            Color(0xFFFF4D4D),
            Color(0xFFFFB84D),
            Color(0xFFE8FF4D),
            Color(0xFF4DFF88),
            Color(0xFF4DFFFF),
            Color(0xFF4D88FF),
            Color(0xFFB84DFF),
            Color(0xFFFF4DB8),
            Color(0xFFFF4D4D)
        )
    }

    Row(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Box(
            modifier = Modifier
                .weight(1f)
                .height(26.dp)
                .clip(CircleShape)
                .background(Brush.horizontalGradient(spectrumColors))
                .border(0.8.dp, Color.White.copy(alpha = 0.25f), CircleShape)
                .pointerInput(Unit) {
                    detectTapGestures { pos ->
                        latestCheckpoint()
                        val hue = ((pos.x / size.width.coerceAtLeast(1)) * 360f).coerceIn(0f, 360f)
                        latestOnHueChange(hue)
                    }
                }
                .pointerInput(Unit) {
                    detectHorizontalDragGestures(
                        onDragStart = { latestCheckpoint() },
                        onHorizontalDrag = { change, _ ->
                            change.consume()
                            val hue = ((change.position.x / size.width.coerceAtLeast(1)) * 360f).coerceIn(0f, 360f)
                            latestOnHueChange(hue)
                        }
                    )
                }
        ) {
            Canvas(Modifier.fillMaxSize()) {
                val frac = (hueDeg / 360f).coerceIn(0f, 1f)
                val x = (frac * size.width).coerceIn(10.dp.toPx(), size.width - 10.dp.toPx())
                drawCircle(
                    color = Color.Black.copy(alpha = 0.45f),
                    radius = 9.dp.toPx(),
                    center = Offset(x, size.height * 0.5f)
                )
                drawCircle(
                    color = Color.White,
                    radius = 7.5.dp.toPx(),
                    center = Offset(x, size.height * 0.5f),
                    style = Stroke(width = 2.dp.toPx())
                )
            }
        }
        Text(
            text = "${hueDeg.roundToInt()}°",
            color = EditorMuted,
            fontSize = 11.sp,
            fontWeight = FontWeight.Bold,
            modifier = Modifier.width(34.dp)
        )
    }
}
