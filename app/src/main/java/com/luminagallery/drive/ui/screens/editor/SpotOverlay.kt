package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.dp
import kotlin.math.min

/** One repair per release. Drag to aim, or leave the image to cancel. */
@Composable
internal fun SpotOverlay(
    image: Bitmap,
    imageRect: Rect,
    allowed: Rect,
    angle: Float,
    colorFilter: ColorFilter?,
    diameter: Float,
    onSpot: (Float, Float) -> Unit
) {
    var target by remember { mutableStateOf<Offset?>(null) }
    val applySpot by rememberUpdatedState(onSpot)
    val fill = computeStraightenFillScale(angle, imageRect.width, imageRect.height)
    Canvas(Modifier.fillMaxSize().pointerInput(imageRect, allowed, angle, diameter) {
        try {
            awaitEachGesture {
                val down = awaitFirstDown()
                if (!allowed.contains(down.position)) return@awaitEachGesture
                down.consume()
                target = down.position
                while (true) {
                    val event = awaitPointerEvent()
                    val pointer = event.changes.singleOrNull() ?: break
                    if (pointer.isConsumed) break
                    val point = pointer.position
                    target = point.takeIf { allowed.contains(it) }
                    pointer.consume()
                    if (!pointer.pressed) {
                        if (target != null) {
                            val (x, y) = photoPoint((point.x - imageRect.left) / imageRect.width,
                                (point.y - imageRect.top) / imageRect.height, imageRect.width, imageRect.height, angle)
                            applySpot(x, y)
                        }
                        break
                    }
                }
                target = null
            }
        } finally {
            target = null
        }
    }) {
        val point = target ?: return@Canvas
        val radius = min(imageRect.width, imageRect.height) * diameter * fill * .5f
        drawCircle(Color.Black.copy(.7f), radius, point, style = Stroke(3.dp.toPx()))
        drawCircle(Color.White, radius, point, style = Stroke(1.5.dp.toPx()))

        val lens = min(58.dp.toPx(), size.minDimension * .22f)
        val inset = lens + 8.dp.toPx()
        val center = Offset(if (point.x > size.width / 2) inset else size.width - inset, inset)
        val zoom = min(3.5f, lens * .78f / radius)
        drawCircle(Color.Black, lens, center)
        clipPath(Path().apply { addOval(Rect(center, lens)) }) {
            withTransform({
                translate(center.x - point.x, center.y - point.y)
                scale(zoom, zoom, point)
                rotate(angle, imageRect.center)
                scale(fill, fill, imageRect.center)
                translate(imageRect.left, imageRect.top)
                scale(imageRect.width / image.width, imageRect.height / image.height, Offset.Zero)
            }) { drawImage(image.asImageBitmap(), colorFilter = colorFilter) }
        }
        drawCircle(Color.White, lens, center, style = Stroke(2.dp.toPx()))
        drawCircle(Color.Black, radius * zoom, center, style = Stroke(2.dp.toPx()))
        drawCircle(EditorAccent, radius * zoom, center, style = Stroke(1.dp.toPx()))
    }
}
