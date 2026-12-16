package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.luminagallery.drive.data.repository.ai.AiModelPackManager
import com.luminagallery.drive.data.repository.ai.AiModelPackState
import com.luminagallery.drive.data.repository.ai.GlassPoint
import com.luminagallery.drive.data.repository.ai.GlassSelection
import com.luminagallery.drive.data.repository.ai.GlassStroke
import com.luminagallery.drive.data.repository.ai.ReflectionEngine
import com.luminagallery.drive.data.repository.ai.ReflectionField
import kotlinx.coroutines.CancellationException
import kotlin.math.min
import kotlin.math.roundToInt

internal enum class GlassMode { VIEW, BRUSH, RESTORE, COMPARE }

@Composable
internal fun ReflectionControls(
    source: Bitmap,
    models: AiModelPackManager,
    analyzed: Boolean,
    selection: GlassSelection,
    mode: GlassMode,
    brushSize: Float,
    onMode: (GlassMode) -> Unit,
    onSize: (Float) -> Unit,
    checkpoint: () -> Unit,
    onChange: (GlassSelection) -> Unit,
    onResult: (ReflectionField) -> Unit,
    back: () -> Unit
) {
    val status by models.reflectionState.collectAsStateWithLifecycle()
    var error by remember { mutableStateOf<String?>(null) }
    var license by remember { mutableStateOf(false) }
    val applyResult by rememberUpdatedState(onResult)
    LaunchedEffect(models) {
        if (!analyzed && status is AiModelPackState.Checking) models.prepareReflectionModel(download = false)
    }
    LaunchedEffect(source, status, analyzed, error) {
        if (analyzed || error != null || status !is AiModelPackState.Ready) return@LaunchedEffect
        try {
            applyResult(ReflectionEngine.predict(source, models))
        } catch (cancel: CancellationException) {
            throw cancel
        } catch (_: OutOfMemoryError) {
            error = "Low memory. Close other apps and retry."
        } catch (_: ReflectionEngine.LowMemory) {
            error = "Low memory. Close other apps and retry."
        } catch (_: LinkageError) {
            error = "The AI runtime is unavailable on this device."
        } catch (_: Exception) {
            error = "Couldn’t separate reflections on this device."
        }
    }

    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        EditorAction(Icons.AutoMirrored.Rounded.ArrowBack, "Back to Retouch", onClick = back)
        Text("Remove reflections", color = Color.White, fontWeight = FontWeight.SemiBold,
            fontSize = 15.sp, maxLines = 1, modifier = Modifier.weight(1f))
        if (analyzed) {
            EditorAction(Icons.Rounded.Compare, "Toggle split comparison") {
                onMode(if (mode == GlassMode.COMPARE) GlassMode.VIEW else GlassMode.COMPARE)
            }
            EditorAction(Icons.Rounded.Refresh, "Clear reflection edits", selection.amount > 0f || selection.strokes.isNotEmpty()) {
                checkpoint()
                onChange(GlassSelection())
                onMode(GlassMode.VIEW)
            }
        }
    }
    if (analyzed) {
        EditorSlider("Strength", selection.amount, 0f..1f, compact = true, checkpoint = checkpoint) {
            onChange(selection.copy(amount = it))
        }
        LazyRow(Modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 10.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally)) {
            item {
                EditorChip("Whole photo", mode == GlassMode.VIEW && selection.amount > 0f &&
                    selection.whole && selection.strokes.isEmpty()) {
                    val whole = GlassSelection(amount = selection.amount.takeIf { it > 0f } ?: 1f)
                    if (selection != whole) {
                        checkpoint()
                        onChange(whole)
                    }
                    onMode(GlassMode.VIEW)
                }
            }
            item { EditorChip("Brush", mode == GlassMode.BRUSH) { onMode(GlassMode.BRUSH) } }
            item { EditorChip("Restore", mode == GlassMode.RESTORE) { onMode(GlassMode.RESTORE) } }
        }
        if (mode == GlassMode.BRUSH || mode == GlassMode.RESTORE) {
            EditorSlider("Brush size", brushSize, .03f..0.40f, compact = true, onChange = onSize)
        }
        val hint = when (mode) {
            GlassMode.VIEW -> "Use Brush to limit the edit to the glass."
            GlassMode.COMPARE -> "Drag the divider · Original on the left"
            GlassMode.BRUSH -> "Paint the glass to remove reflections there."
            GlassMode.RESTORE -> "Paint to bring back the original detail."
        }
        Text(hint, color = EditorMuted, fontSize = 12.sp, lineHeight = 16.sp)
    } else {
        val state = status
        when {
            error != null && state is AiModelPackState.Ready -> {
                Text(error.orEmpty(), color = EditorMuted, fontSize = 13.sp)
                EditorChip("Retry") { error = null }
            }
            state is AiModelPackState.Downloading -> {
                Text("Downloading model · ${(state.progress * 100).roundToInt()}%", color = EditorMuted)
                EditorChip("Cancel") { models.cancelReflectionDownload() }
            }
            state is AiModelPackState.NeedsDownload || state is AiModelPackState.Error -> {
                Text(if (state is AiModelPackState.Error) state.message else "One-time download. Photos stay on your device.",
                    color = EditorMuted, fontSize = 13.sp, maxLines = 2, modifier = Modifier.padding(horizontal = 12.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    EditorChip(if (state is AiModelPackState.Error) "Retry download" else "Download · 89 MB", true) {
                        error = null
                        models.prepareReflectionModel(download = true)
                    }
                    TextButton(onClick = { license = true }) { Text("Model terms", color = EditorMuted) }
                }
            }
            else -> {
                CircularProgressIndicator(modifier = Modifier.size(24.dp), color = EditorAccent)
                Text(if (state is AiModelPackState.Ready) "Separating reflections on device…" else "Checking model…",
                    color = EditorMuted, fontSize = 13.sp, modifier = Modifier.padding(8.dp))
            }
        }
    }
    if (license) {
        val context = LocalContext.current
        val terms = remember {
            listOf("Reflection-Removal-LICENSE.txt", "DINOv3-LICENSE.txt").joinToString("\n\n") { name ->
                context.assets.open(name).bufferedReader().use { it.readText() }
            }
        }
        AlertDialog(onDismissRequest = { license = false }, title = { Text("PINTO0309 · DINOv3") },
            text = { Text(terms, modifier = Modifier.verticalScroll(rememberScrollState())) },
            confirmButton = { TextButton(onClick = { license = false }) { Text("Close") } })
    }
}

@Composable
internal fun GlassOverlay(
    original: Bitmap,
    rect: Rect,
    crop: Rect,
    angle: Float,
    mode: GlassMode,
    diameter: Float,
    onStroke: (GlassStroke) -> Unit
) {
    val commit by rememberUpdatedState(onStroke)
    var divider by remember { mutableFloatStateOf(.5f) }
    val trail = remember(mode, rect) { mutableStateListOf<Offset>() }
    val compare = mode == GlassMode.COMPARE
    val scale = computeStraightenFillScale(angle, rect.width, rect.height)
    Canvas(Modifier.fillMaxSize().pointerInput(rect, crop, angle, mode, diameter) {
        try {
            awaitEachGesture {
                val down = awaitFirstDown()
                if (!crop.contains(down.position)) return@awaitEachGesture
                down.consume()
                fun point(pos: Offset) {
                    if (compare) divider = ((pos.x - crop.left) / crop.width).coerceIn(0f, 1f)
                    else if (trail.isEmpty() || (trail.last() - pos).getDistance() > 2f) trail.add(pos)
                }
                point(down.position)
                while (true) {
                    val change = awaitPointerEvent().changes.singleOrNull() ?: break
                    if (change.isConsumed) break
                    change.consume()
                    val outside = !compare && !crop.contains(change.position)
                    val pos = if (outside) Offset(change.position.x.coerceIn(crop.left, crop.right),
                        change.position.y.coerceIn(crop.top, crop.bottom)) else change.position
                    point(pos)
                    if (outside || !change.pressed) {
                        if (!compare) {
                            val points = trail.map {
                                val (x, y) = photoPoint((it.x - rect.left) / rect.width,
                                    (it.y - rect.top) / rect.height, rect.width, rect.height, angle)
                                GlassPoint(x, y)
                            }
                            commit(GlassStroke(points, diameter, mode == GlassMode.RESTORE))
                        }
                        break
                    }
                }
                trail.clear()
            }
        } finally {
            trail.clear()
        }
    }) {
        if (compare) {
            val x = crop.left + divider * crop.width
            clipRect(crop.left, crop.top, x, crop.bottom) {
                withTransform({
                    rotate(angle, rect.center)
                    scale(scale, scale, rect.center)
                    translate(rect.left, rect.top)
                    scale(rect.width / original.width, rect.height / original.height, Offset.Zero)
                }) { drawImage(original.asImageBitmap(), topLeft = Offset.Zero) }
            }
            drawLine(Color.White, Offset(x, crop.top), Offset(x, crop.bottom), 2.dp.toPx())
            drawCircle(Color.White, 13.dp.toPx(), Offset(x, crop.center.y))
            for (dx in listOf(-3.dp.toPx(), 3.dp.toPx())) {
                drawLine(EditorSurface, Offset(x + dx, crop.center.y - 5.dp.toPx()),
                    Offset(x + dx, crop.center.y + 5.dp.toPx()), 2.dp.toPx())
            }
        } else if (trail.isNotEmpty()) {
            val width = min(rect.width, rect.height) * scale * diameter
            val color = if (mode == GlassMode.RESTORE) Color(0x88FFBD86) else EditorAccent.copy(alpha = .55f)
            clipRect(crop.left, crop.top, crop.right, crop.bottom) {
                drawCircle(color, width / 2f, trail.first())
                for (i in 1 until trail.size) drawLine(color, trail[i - 1], trail[i], width, StrokeCap.Round)
            }
        }
    }
}
