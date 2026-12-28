package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import android.graphics.Canvas as AndroidCanvas
import android.graphics.Paint
import android.graphics.Path as AndroidPath
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Undo
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.Groups
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.TileMode
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminagallery.drive.data.repository.ai.AiModelPackState
import com.luminagallery.drive.data.repository.ai.EraseMask
import com.luminagallery.drive.data.repository.ai.ErasePatch
import com.luminagallery.drive.data.repository.ai.EraserMath
import com.luminagallery.drive.data.repository.ai.ObjectEraserEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.ui.components.LuminaHyperModalDialog
import com.luminagallery.drive.ui.components.LuminaDialogActionRow
import kotlin.math.min
import kotlin.math.roundToInt

private const val MASK_SIDE = 768

/** How the photo is currently turned. Selections are stored un-turned, so rotating never moves them. */
internal data class PhotoTurn(val rotationDeg: Int = 0, val flipH: Boolean = false, val flipV: Boolean = false)

private fun maskSize(photoWidth: Int, photoHeight: Int): Pair<Int, Int> {
    val scale = MASK_SIDE.toFloat() / maxOf(photoWidth, photoHeight)
    return (photoWidth * scale).roundToInt().coerceAtLeast(8) to (photoHeight * scale).roundToInt().coerceAtLeast(8)
}

private fun EraseMask?.orEmpty(photo: Bitmap): EraseMask {
    val (w, h) = maskSize(photo.width, photo.height)
    return this?.takeIf { it.width == w && it.height == h } ?: EraseMask(w, h, FloatArray(w * h))
}

/**
 * Adds a brush stroke. [points] are fractions of the photo as shown (turned); [diameter] is a
 * fraction of its short side. Circling something selects the inside as well.
 */
internal fun EraseMask?.withStroke(photo: Bitmap, points: List<Offset>, diameter: Float, turn: PhotoTurn): EraseMask {
    val base = orEmpty(photo)
    if (points.isEmpty()) return base
    val mapped = points.map { EraserMath.orientedToSource(it.x, it.y, turn.rotationDeg, turn.flipH, turn.flipV) }
    val bitmap = Bitmap.createBitmap(base.width, base.height, Bitmap.Config.ARGB_8888)
    val brush = (min(base.width, base.height) * diameter).coerceAtLeast(3f)
    val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = android.graphics.Color.WHITE
        strokeWidth = brush
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        style = Paint.Style.STROKE
    }
    val path = AndroidPath()
    mapped.forEachIndexed { i, (x, y) ->
        if (i == 0) path.moveTo(x * base.width, y * base.height) else path.lineTo(x * base.width, y * base.height)
    }
    if (mapped.size == 1) path.lineTo(mapped[0].first * base.width + 0.1f, mapped[0].second * base.height)
    if (EraserMath.isClosedLoop(mapped, base.width.toFloat() / base.height, brush / base.height)) {
        path.close()
        paint.style = Paint.Style.FILL_AND_STROKE
    }
    AndroidCanvas(bitmap).drawPath(path, paint)
    val pixels = IntArray(base.width * base.height)
    bitmap.getPixels(pixels, 0, base.width, 0, 0, base.width, base.height)
    bitmap.recycle()
    return EraseMask(base.width, base.height, FloatArray(pixels.size) { maxOf(base.values[it], (pixels[it] ushr 24) / 255f) })
}

/** Adds an AI selection made on the photo as shown. */
internal fun EraseMask?.withObject(
    photo: Bitmap,
    alpha: FloatArray,
    alphaWidth: Int,
    alphaHeight: Int,
    box: PersonMemoryEngine.FaceBox,
    turn: PhotoTurn
): EraseMask {
    val base = orEmpty(photo)
    val out = base.values.copyOf()
    // Walk the shown photo's grid and write back, so only the inverse mapping is ever needed.
    val turned = turn.rotationDeg % 180 != 0
    val vw = if (turned) base.height else base.width
    val vh = if (turned) base.width else base.height
    for (y in 0 until vh) for (x in 0 until vw) {
        val u = (x + 0.5f) / vw
        val v = (y + 0.5f) / vh
        if (u < box.left || u > box.right || v < box.top || v > box.bottom) continue
        val ax = ((u - box.left) / box.width * alphaWidth).toInt().coerceIn(0, alphaWidth - 1)
        val ay = ((v - box.top) / box.height * alphaHeight).toInt().coerceIn(0, alphaHeight - 1)
        val value = alpha[ay * alphaWidth + ax]
        if (value < EraseMask.ON) continue
        val (sx, sy) = EraserMath.orientedToSource(u, v, turn.rotationDeg, turn.flipH, turn.flipV)
        val i = (sy * base.height).toInt().coerceIn(0, base.height - 1) * base.width +
            (sx * base.width).toInt().coerceIn(0, base.width - 1)
        out[i] = maxOf(out[i], value)
    }
    return EraseMask(base.width, base.height, out)
}

/** Selection highlight in the photo's shown orientation, ready to be drawn over it. */
internal fun EraseMask.highlight(turn: PhotoTurn): Bitmap {
    val soft = EraserMath.boxBlur(values, width, height, 1)
    val inner = EraserMath.boxBlur(values, width, height, 3)
    val pixels = IntArray(width * height) { i ->
        val v = soft[i].coerceIn(0f, 1f)
        if (v < 0.05f) 0 else {
            // Brighter rim, calmer middle: the shape stays readable on any photo.
            val rim = (1f - kotlin.math.abs(inner[i] * 2f - 1f)).coerceIn(0f, 1f)
            val alpha = ((0.42f + 0.45f * rim) * v * 255f).roundToInt().coerceIn(0, 255)
            (alpha shl 24) or 0xFF5C8A
        }
    }
    val flat = Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
    if (turn == PhotoTurn()) return flat
    return applyRotateFlip(flat, turn.rotationDeg, turn.flipH, turn.flipV).also { if (it !== flat) flat.recycle() }
}

/** Fresh copy of [source] with every fill applied. */
internal fun withErasePatches(source: Bitmap, patches: List<ErasePatch>, owned: Boolean = false): Bitmap {
    if (patches.isEmpty()) return source
    val out = if (owned && source.isMutable && source.config == Bitmap.Config.ARGB_8888) source
        else source.copy(Bitmap.Config.ARGB_8888, true)
    ObjectEraserEngine.applyPatches(out, patches)
    return out
}

@Composable
internal fun EraseControls(
    status: AiModelPackState,
    downloadBytes: Long,
    usesLama: Boolean,
    canSelectObjects: Boolean,
    hasSelection: Boolean,
    working: String?,
    brush: Float,
    onBrush: (Float) -> Unit,
    onDownload: () -> Unit,
    onCancelDownload: () -> Unit,
    onFindPeople: () -> Unit,
    onUndoSelection: () -> Unit,
    onClear: () -> Unit,
    onErase: () -> Unit,
    onCancel: () -> Unit,
    onBack: () -> Unit
) {
    var license by remember { mutableStateOf(false) }
    ToolHeader("Erase", onBack) {
        if (hasSelection && working == null) {
            EditorAction(Icons.AutoMirrored.Rounded.Undo, "Undo last selection", onClick = onUndoSelection)
            EditorAction(Icons.Rounded.DeleteSweep, "Clear selection", onClick = onClear)
        }
    }
    val megabytes = (downloadBytes / 1_000_000f).roundToInt()
    when {
        working != null -> Row(
            Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 14.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically
        ) {
            CircularProgressIndicator(Modifier.size(22.dp), color = EditorAccent, strokeWidth = 2.5.dp)
            Text(working, color = Color.White, fontSize = 14.sp, modifier = Modifier.weight(1f))
            EditorChip("Cancel", onClick = onCancel)
        }
        status is AiModelPackState.Downloading -> Column(
            Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 8.dp),
            horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text("Getting the eraser ready · ${(status.progress * 100).roundToInt()}%", color = Color.White, fontSize = 14.sp)
            LinearProgressIndicator(
                progress = { status.progress }, modifier = Modifier.fillMaxWidth(),
                color = EditorAccent, trackColor = Color.White.copy(alpha = 0.10f)
            )
            EditorChip("Cancel", onClick = onCancelDownload)
        }
        status is AiModelPackState.NeedsDownload || status is AiModelPackState.Error -> Column(
            Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 4.dp),
            horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Text(
                if (status is AiModelPackState.Error) status.message
                else "Removes people and objects and fills in what was behind them. One download, then it works offline. Your photos never leave this phone.",
                color = EditorMuted, fontSize = 13.sp, lineHeight = 18.sp, textAlign = TextAlign.Center
            )
            EditorPrimaryButton(
                if (status is AiModelPackState.Error) "Try again · $megabytes MB" else "Download · $megabytes MB",
                icon = Icons.Rounded.Download, onClick = onDownload
            )
            TextButton(onClick = { license = true }) { Text("Model licence", color = EditorMuted, fontSize = 12.sp) }
        }
        status !is AiModelPackState.Ready -> CircularProgressIndicator(
            Modifier.padding(20.dp).size(24.dp), color = EditorAccent, strokeWidth = 2.5.dp
        )
        else -> {
            EditorSlider("Brush size", brush, .02f..0.25f, step = .005f, compact = true, onChange = onBrush)
            Text(
                when {
                    hasSelection -> "Add more, or erase what is highlighted."
                    canSelectObjects -> "Tap something to select it, or paint or circle it."
                    else -> "Paint over something, or draw a circle around it."
                },
                color = EditorMuted, fontSize = 12.sp, lineHeight = 16.sp, textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp)
            )
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically
            ) {
                if (canSelectObjects) EditorChip("People behind", icon = Icons.Rounded.Groups, onClick = onFindPeople)
                EditorPrimaryButton("Erase", Modifier.weight(1f), Icons.Rounded.AutoFixHigh, hasSelection, onErase)
            }
        }
    }
    if (license) ModelLicenseDialog(
        title = if (usesLama) "LaMa" else "MI-GAN",
        asset = if (usesLama) "LaMa-LICENSE.txt" else "MI-GAN-LICENSE.txt"
    ) { license = false }
}

@Composable
private fun ModelLicenseDialog(title: String, asset: String, onClose: () -> Unit) {
    val context = LocalContext.current
    val terms = remember(asset) { context.assets.open(asset).bufferedReader().use { it.readText() } }
    LuminaHyperModalDialog(
        onDismissRequest = onClose, containerColor = Color(0xFF181A22), borderColor = Color.White.copy(alpha = 0.13f)
    ) { dismiss ->
        Text(title, color = Color.White, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
        Text(
            terms, color = Color.White.copy(alpha = 0.72f), fontSize = 12.sp, lineHeight = 16.sp,
            modifier = Modifier.heightIn(max = 340.dp).verticalScroll(rememberScrollState())
        )
        LuminaDialogActionRow(
            secondaryLabel = "Close", primaryLabel = "OK", primaryEnabled = true, darkroomStyle = true,
            onSecondaryClick = dismiss, onPrimaryClick = dismiss
        )
    }
}

/**
 * Selection layer. Tap and brush share one gesture, so there is no mode to switch: a touch that
 * stays put selects the object there, a touch that moves paints.
 */
@Composable
internal fun EraseOverlay(
    highlight: Bitmap?,
    rect: Rect,
    crop: Rect,
    geometry: (Float, Float) -> android.graphics.Matrix,
    brushPx: Float,
    enabled: Boolean,
    working: Boolean,
    onTap: (Offset) -> Unit,
    onStroke: (List<Offset>) -> Unit
) {
    val tap by rememberUpdatedState(onTap)
    val stroke by rememberUpdatedState(onStroke)
    val trail = remember(rect) { mutableStateListOf<Offset>() }
    var finger by remember { mutableStateOf<Offset?>(null) }
    val motion = rememberInfiniteTransition(label = "erase")
    val pulse by motion.animateFloat(
        0.78f, 1f, infiniteRepeatable(tween(900), RepeatMode.Reverse), label = "erasePulse"
    )
    val sweep by motion.animateFloat(
        -0.3f, 1.3f, infiniteRepeatable(tween(1300, easing = LinearEasing)), label = "eraseSweep"
    )
    val paint = remember { Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG) }
    Canvas(Modifier.fillMaxSize().pointerInput(rect, crop, enabled) {
        if (!enabled) return@pointerInput
        try {
            awaitEachGesture {
                val down = awaitFirstDown()
                if (!crop.contains(down.position)) return@awaitEachGesture
                down.consume()
                var painting = false
                finger = down.position
                trail.add(down.position)
                while (true) {
                    val change = awaitPointerEvent().changes.singleOrNull() ?: break
                    if (change.isConsumed) break
                    change.consume()
                    val at = Offset(
                        change.position.x.coerceIn(crop.left, crop.right), change.position.y.coerceIn(crop.top, crop.bottom)
                    )
                    if ((at - down.position).getDistance() > viewConfiguration.touchSlop) painting = true
                    finger = at
                    if (painting && (trail.last() - at).getDistance() > 2f) trail.add(at)
                    if (!change.pressed) {
                        if (painting) stroke(trail.toList()) else tap(down.position)
                        break
                    }
                }
                finger = null
                trail.clear()
            }
        } finally {
            finger = null
            trail.clear()
        }
    }) {
        clipRect(crop.left, crop.top, crop.right, crop.bottom) {
            if (highlight != null) drawIntoCanvas { canvas ->
                val matrix = geometry(highlight.width.toFloat(), highlight.height.toFloat())
                matrix.postScale(rect.width / highlight.width, rect.height / highlight.height)
                matrix.postTranslate(rect.left, rect.top)
                paint.alpha = ((if (working) 0.45f else pulse) * 255f).roundToInt()
                canvas.nativeCanvas.drawBitmap(highlight, matrix, paint)
            }
            if (working) {
                val x = crop.left + sweep * crop.width
                val half = crop.width * 0.22f
                drawRect(
                    Brush.linearGradient(
                        listOf(Color.Transparent, Color.White.copy(alpha = 0.26f), Color.Transparent),
                        start = Offset(x - half, crop.top), end = Offset(x + half, crop.top + half), tileMode = TileMode.Decal
                    )
                )
            }
            if (trail.size > 1) {
                val color = Color(0x99FF5C8A)
                for (i in 1 until trail.size) drawLine(color, trail[i - 1], trail[i], brushPx, StrokeCap.Round)
            }
            finger?.let {
                drawCircle(Color.Black.copy(alpha = 0.45f), brushPx / 2f + 1.dp.toPx(), it, style = Stroke(1.dp.toPx()))
                drawCircle(Color.White, brushPx / 2f, it, style = Stroke(1.5.dp.toPx()))
            }
        }
    }
}
