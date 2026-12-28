package com.luminagallery.drive.ui.screens.editor

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt

/** Crop frame with eight handles, shared by photos and videos. [aligning] shows a finer grid. */
@Composable
internal fun CropOverlay(
    imgRect: Rect,
    crop: CropRectNorm,
    imageWidth: Int,
    imageHeight: Int,
    aspect: CropAspect,
    landscape: Boolean,
    aligning: Boolean,
    onDragStart: () -> Unit,
    onCrop: (CropRectNorm) -> Unit
) {
    var activeHandle by remember { mutableStateOf<CropHandle?>(null) }
    val gridAlpha by animateFloatAsState(
        targetValue = if (activeHandle != null || aligning) 0.56f else 0.18f,
        animationSpec = tween(160),
        label = "cropGridAlpha"
    )
    val hitRadiusPx = with(LocalDensity.current) { 26.dp.toPx() }
    val imgRatio = imageWidth.toFloat() / imageHeight.toFloat().coerceAtLeast(1f)
    val latestCrop by rememberUpdatedState(crop)
    val latestStart by rememberUpdatedState(onDragStart)
    val latestOnCrop by rememberUpdatedState(onCrop)

    Box(Modifier.fillMaxSize()) {
        Canvas(
            Modifier.fillMaxSize().pointerInput(imgRect, aspect, landscape, imgRatio, hitRadiusPx) {
                val normRatio = aspect.effectiveRatio(imgRatio, landscape)?.let { it / imgRatio }
                detectDragGestures(
                    onDragStart = { pos ->
                        val c = latestCrop
                        val l = imgRect.left + c.left * imgRect.width
                        val t = imgRect.top + c.top * imgRect.height
                        val r = imgRect.left + c.right * imgRect.width
                        val b = imgRect.top + c.bottom * imgRect.height
                        val midX = (l + r) * 0.5f
                        val midY = (t + b) * 0.5f
                        fun near(x: Float, y: Float) = (pos - Offset(x, y)).getDistance() < hitRadiusPx
                        activeHandle = when {
                            near(l, t) -> CropHandle.TOP_LEFT
                            near(r, t) -> CropHandle.TOP_RIGHT
                            near(l, b) -> CropHandle.BOTTOM_LEFT
                            near(r, b) -> CropHandle.BOTTOM_RIGHT
                            near(midX, t) -> CropHandle.TOP
                            near(midX, b) -> CropHandle.BOTTOM
                            near(l, midY) -> CropHandle.LEFT
                            near(r, midY) -> CropHandle.RIGHT
                            pos.x in l..r && pos.y in t..b -> CropHandle.MOVE
                            else -> null
                        }
                        if (activeHandle != null) latestStart()
                    },
                    onDragEnd = { activeHandle = null },
                    onDragCancel = { activeHandle = null },
                    onDrag = { change, drag ->
                        change.consume()
                        val handle = activeHandle ?: return@detectDragGestures
                        latestOnCrop(
                            applyCropDrag(latestCrop, handle, drag.x / imgRect.width, drag.y / imgRect.height, normRatio)
                        )
                    }
                )
            }
        ) {
            val l = imgRect.left + crop.left * imgRect.width
            val t = imgRect.top + crop.top * imgRect.height
            val r = imgRect.left + crop.right * imgRect.width
            val b = imgRect.top + crop.bottom * imgRect.height
            val scrim = Color.Black.copy(alpha = 0.62f)
            drawRect(scrim, Offset(imgRect.left, imgRect.top), Size(imgRect.width, (t - imgRect.top).coerceAtLeast(0f)))
            drawRect(scrim, Offset(imgRect.left, b), Size(imgRect.width, (imgRect.bottom - b).coerceAtLeast(0f)))
            drawRect(scrim, Offset(imgRect.left, t), Size((l - imgRect.left).coerceAtLeast(0f), (b - t).coerceAtLeast(0f)))
            drawRect(scrim, Offset(r, t), Size((imgRect.right - r).coerceAtLeast(0f), (b - t).coerceAtLeast(0f)))

            val w = r - l
            val h = b - t
            drawRect(Color.White.copy(alpha = 0.9f), Offset(l, t), Size(w, h), style = Stroke(width = 1.4.dp.toPx()))

            val subdivisions = if (aligning) 9 else 3
            val gridColor = Color.White.copy(alpha = gridAlpha)
            val gridStroke = if (aligning) 0.6.dp.toPx() else 0.75.dp.toPx()
            for (step in 1 until subdivisions) {
                val frac = step.toFloat() / subdivisions
                drawLine(gridColor, Offset(l + w * frac, t), Offset(l + w * frac, b), gridStroke)
                drawLine(gridColor, Offset(l, t + h * frac), Offset(r, t + h * frac), gridStroke)
            }

            val stroke = 3.5.dp.toPx()
            fun bar(from: Offset, to: Offset) = drawLine(Color.White, from, to, stroke, StrokeCap.Round)
            val corner = 20.dp.toPx()
            for ((x, dx) in listOf(l to corner, r to -corner)) {
                for ((y, dy) in listOf(t to corner, b to -corner)) {
                    bar(Offset(x, y), Offset(x + dx, y))
                    bar(Offset(x, y), Offset(x, y + dy))
                }
            }
            val edge = 14.dp.toPx()
            val midX = (l + r) * 0.5f
            val midY = (t + b) * 0.5f
            for (y in listOf(t, b)) bar(Offset(midX - edge, y), Offset(midX + edge, y))
            for (x in listOf(l, r)) bar(Offset(x, midY - edge), Offset(x, midY + edge))
        }

        if (activeHandle != null) {
            val outW = ((crop.right - crop.left) * imageWidth).roundToInt().coerceAtLeast(1)
            val outH = ((crop.bottom - crop.top) * imageHeight).roundToInt().coerceAtLeast(1)
            Box(
                Modifier.align(Alignment.TopCenter).padding(top = 8.dp)
                    .background(Color.Black.copy(alpha = 0.72f), CircleShape)
                    .padding(horizontal = 10.dp, vertical = 4.dp)
            ) {
                Text("$outW × $outH", color = EditorAccent, fontSize = 11.sp, fontWeight = FontWeight.Bold)
            }
        }
    }
}
