package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import com.luminagallery.drive.data.repository.ai.GlassSelection
import com.luminagallery.drive.data.repository.ai.ReflectionField
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.roundToInt

internal fun Bitmap.limitEditorSize(limit: Int): Bitmap {
    val size = maxOf(width, height)
    if (size <= limit) return this
    val scale = limit.toFloat() / size
    return Bitmap.createScaledBitmap(this, (width * scale).roundToInt().coerceAtLeast(1),
        (height * scale).roundToInt().coerceAtLeast(1), true)
}

internal fun Bitmap.autoTone(): AutoTone {
    val small = limitEditorSize(192)
    val pixels = IntArray(small.width * small.height)
    small.getPixels(pixels, 0, small.width, 0, 0, small.width, small.height)
    if (small !== this) small.recycle()
    return suggestTone(pixels)
}

/**
 * Keep the last retouched frame so changing tone doesn't replay every repair. Complete
 * the current small preview even during a continuous drag, then take the newest input.
 */
@Composable
internal fun localPreview(source: Bitmap?, edits: LocalEdits, field: ReflectionField?): Bitmap? {
    val latest by rememberUpdatedState(edits)
    var preview by remember(source) { mutableStateOf<Bitmap?>(null) }
    LaunchedEffect(source, field) {
        if (source == null) return@LaunchedEffect
        var detailed: Job? = null
        var applied = emptyList<Spot>()
        var repaired: Bitmap = source
        var small: Bitmap? = null
        var glassInput: Bitmap? = null
        snapshotFlow { latest }.conflate().collect { request ->
            detailed?.cancelAndJoin()
            if (request.glass.amount > 0f) {
                if (field == null) return@collect
                val frame = glassInput ?: withContext(Dispatchers.Default) { source.limitEditorSize(900) }
                glassInput = frame
                preview = withContext(Dispatchers.Default) { request.render(frame, field = field) }
                if (frame !== source) {
                    detailed = launch {
                        delay(160)
                        preview = withContext(Dispatchers.Default) { request.render(source, field = field) }
                    }
                }
                return@collect
            }
            glassInput = null
            val spots = request.spots
            if (spots != applied) {
                val append = spots.size > applied.size && spots.subList(0, applied.size) == applied
                val start = if (append) repaired else source
                val pending = if (append) spots.drop(applied.size) else spots
                repaired = withContext(Dispatchers.Default) { LocalEdits(pending).render(start) }
                applied = spots
                small = null
            }
            val curve = request.copy(spots = emptyList())
            val full = repaired
            if (!curve.active) {
                preview = if (full === source) null else full
                small = null
            } else {
                val frame = small ?: withContext(Dispatchers.Default) { full.limitEditorSize(900) }
                small = frame
                preview = withContext(Dispatchers.Default) { curve.render(frame) }
                if (frame !== full) {
                    detailed = launch {
                        delay(160)
                        preview = withContext(Dispatchers.Default) { curve.render(full) }
                    }
                }
            }
        }
    }
    return if (edits.active) preview ?: source else source
}

private data class GradePreviewRequest(
    val recipe: PhotoEditRecipe,
    val showClipping: Boolean,
    val areas: AreaEdits,
    val mask: Bitmap?,
    val frame: CropRectNorm
) {
    val untouched: Boolean get() = recipe.isNeutral && !showClipping && !hasAreas
    val hasAreas: Boolean get() = areas.active && mask != null

    suspend fun render(source: Bitmap): Pair<Bitmap, ImageHistogram> {
        val parts = if (hasAreas) areas.render(source, mask!!) else source
        return PhotoColorEngine.renderBitmap(parts, recipe, owned = parts !== source, showClippingOverlay = showClipping, frame = frame)
    }
}

/**
 * Two-stage non-blocking color-science preview:
 * 1) Renders a 720px frame immediately during continuous dial/curve drags.
 * 2) Upgrades to the full preview resolution (~2200px) once input settles for 130ms.
 */
@Composable
internal fun gradedPreview(
    source: Bitmap?,
    recipe: PhotoEditRecipe,
    showClipping: Boolean,
    areas: AreaEdits = AreaEdits(),
    mask: Bitmap? = null,
    crop: CropRectNorm = CropRectNorm()
): Pair<Bitmap?, ImageHistogram?> {
    // Only a vignette depends on the crop, so moving the crop does not render anything else again.
    val request = GradePreviewRequest(recipe, showClipping, areas, mask, if (recipe.vignette != 0f) crop else CropRectNorm())
    val latest by rememberUpdatedState(request)
    var preview by remember { mutableStateOf<Bitmap?>(null) }
    var histogram by remember { mutableStateOf<ImageHistogram?>(null) }

    LaunchedEffect(source) {
        if (source == null) {
            preview = null
            histogram = null
            return@LaunchedEffect
        }
        var detailed: Job? = null
        var small: Bitmap? = null
        var baseHist: ImageHistogram? = null

        snapshotFlow { latest }.conflate().collect { req ->
            detailed?.cancelAndJoin()
            if (req.untouched) {
                val hist = baseHist ?: withContext(Dispatchers.Default) {
                    val px = IntArray(source.width * source.height)
                    source.getPixels(px, 0, source.width, 0, 0, source.width, source.height)
                    computeHistogram(px, source.width, source.height)
                }.also { baseHist = it }
                preview = null
                histogram = hist
                return@collect
            }

            val frame = small ?: withContext(Dispatchers.Default) {
                source.limitEditorSize(720)
            }.also { small = it }

            val (fastBmp, fastHist) = withContext(Dispatchers.Default) {
                req.render(frame)
            }
            preview = fastBmp
            histogram = fastHist

            if (frame !== source) {
                detailed = launch {
                    delay(130)
                    try {
                        val (hiBmp, hiHist) = withContext(Dispatchers.Default) {
                            req.render(source)
                        }
                        preview = hiBmp
                        histogram = hiHist
                    } catch (cancel: CancellationException) {
                        throw cancel
                    }
                }
            }
        }
    }

    // While a changed photo is being graded, the previous frame stays up. Showing the ungraded
    // source instead would flash the original colours after every heal or erase.
    val held = preview?.takeIf { source != null && abs(it.width * source.height - it.height * source.width) <= maxOf(source.width, source.height) * 2 }
    val activeBmp = if (request.untouched) source else (held ?: source)
    return activeBmp to histogram
}

internal data class LocalEdits(
    val spots: List<Spot> = emptyList(),
    val shadows: Float = 0f,
    val highlights: Float = 0f,
    val glass: GlassSelection = GlassSelection()
) {
    val active get() = spots.isNotEmpty() || shadows != 0f || highlights != 0f || glass.amount > 0f

    /** Preview frames are shared with Compose. Only a private export decode can be modified. */
    suspend fun render(source: Bitmap, owned: Boolean = false, field: ReflectionField? = null): Bitmap {
        if (!active) return source
        val context = currentCoroutineContext()
        val out = if (owned && source.isMutable && source.config == Bitmap.Config.ARGB_8888) source
            else source.copy(Bitmap.Config.ARGB_8888, true)
        try {
            if (glass.amount > 0f) {
                checkNotNull(field) { "Reflection analysis is still in progress." }
                val mask = glass.mask(field.side, out.width, out.height)
                val buffer = IntArray(out.width * minOf(out.height, 48))
                for (y in 0 until out.height step 48) {
                    context.ensureActive()
                    val rows = minOf(out.height - y, 48)
                    out.getPixels(buffer, 0, out.width, 0, y, out.width, rows)
                    field.applyRows(buffer, out.width, out.height, y, rows, glass.amount, mask)
                    out.setPixels(buffer, 0, out.width, 0, y, out.width, rows)
                }
            }
            for (spot in spots) {
                context.ensureActive()
                val patch = SpotPatch(out.width, out.height, spot)
                with(patch) {
                    val pixels = IntArray(w * h)
                    out.getPixels(pixels, 0, w, left, top, w, h)
                    apply(pixels)
                    out.setPixels(pixels, 0, w, left, top, w, h)
                }
            }
            if (shadows != 0f || highlights != 0f) {
                val curve = ToneCurve(shadows, highlights)
                val width = out.width
                val buffer = IntArray(width * minOf(out.height, 64))
                for (y in 0 until out.height step 64) {
                    context.ensureActive()
                    val rows = minOf(out.height - y, 64)
                    out.getPixels(buffer, 0, width, 0, y, width, rows)
                    curve.apply(buffer, width * rows)
                    out.setPixels(buffer, 0, width, 0, y, width, rows)
                }
            }
            return out
        } catch (error: Throwable) {
            if (out !== source) out.recycle()
            throw error
        }
    }
}
