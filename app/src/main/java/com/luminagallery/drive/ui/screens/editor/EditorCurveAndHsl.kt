package com.luminagallery.drive.ui.screens.editor

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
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
                        .height(34.dp)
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
                        fontSize = 12.sp,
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
                modifier = Modifier.size(34.dp)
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
                .height(176.dp)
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
            .height(34.dp)
            .clip(CircleShape)
            .background(Color(0xFF1D222B))
            .border(0.7.dp, Color.White.copy(alpha = 0.10f), CircleShape)
            .clickable(onClick = onClick)
            .padding(horizontal = 11.dp),
        contentAlignment = Alignment.Center
    ) {
        Text(label, color = Color.White.copy(alpha = 0.85f), fontSize = 12.sp, fontWeight = FontWeight.Medium)
    }
}
