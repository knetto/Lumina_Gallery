package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import android.view.TextureView
import androidx.activity.compose.BackHandler
import androidx.compose.animation.*
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Redo
import androidx.compose.material.icons.automirrored.rounded.Undo
import androidx.compose.material.icons.automirrored.rounded.VolumeOff
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.ui.components.LuminaDialogActionRow
import com.luminagallery.drive.ui.components.LuminaHyperModalDialog
import com.luminagallery.drive.ui.components.LuminaSnackbarHost
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt

private enum class VideoTab(val label: String, val icon: ImageVector) {
    CLIP("Clip", Icons.Rounded.ContentCut),
    ADJUST("Adjust", Icons.Rounded.Tune),
    LOOKS("Looks", Icons.Rounded.Palette),
    CROP("Crop", Icons.Rounded.Crop)
}

internal enum class VideoTone(
    val label: String,
    val icon: ImageVector,
    val get: (PhotoEditRecipe) -> Float,
    val set: (PhotoEditRecipe, Float) -> PhotoEditRecipe,
    val limit: Float = 1f,
    val oneSided: Boolean = false
) {
    EXPOSURE("Exposure", Icons.Rounded.Exposure, { it.exposure }, { r, v -> r.copy(exposure = v) }, limit = 2f),
    CONTRAST("Contrast", Icons.Rounded.Contrast, { it.contrast }, { r, v -> r.copy(contrast = v) }),
    HIGHLIGHTS("Highlights", Icons.Rounded.Brightness7, { it.highlights }, { r, v -> r.copy(highlights = v) }),
    SHADOWS("Shadows", Icons.Rounded.Brightness4, { it.shadows }, { r, v -> r.copy(shadows = v) }),
    WHITES("Whites", Icons.Rounded.BrightnessHigh, { it.whites }, { r, v -> r.copy(whites = v) }),
    BLACKS("Blacks", Icons.Rounded.Brightness2, { it.blacks }, { r, v -> r.copy(blacks = v) }),
    WARMTH("Warmth", Icons.Rounded.WbSunny, { it.temperature }, { r, v -> r.copy(temperature = v) }),
    TINT("Tint", Icons.Rounded.Tonality, { it.tint }, { r, v -> r.copy(tint = v) }),
    VIBRANCE("Vibrance", Icons.Rounded.AutoFixHigh, { it.vibrance }, { r, v -> r.copy(vibrance = v) }),
    SATURATION("Saturation", Icons.Rounded.InvertColors, { it.saturation }, { r, v -> r.copy(saturation = v) }),
    FADE("Fade", Icons.Rounded.Gradient, { it.fade }, { r, v -> r.copy(fade = v) }, oneSided = true)
}

private const val FILM_FRAMES = 12

private sealed interface VideoLoad {
    data class Opening(val progress: Float?, val downloading: Boolean) : VideoLoad
    data class Ready(val source: VideoSource) : VideoLoad
    data class Failed(val message: String) : VideoLoad
}

@Composable
fun VideoEditorScreen(
    itemId: String,
    sourceUri: String,
    displayName: String,
    isLocal: Boolean,
    onSavedAndClose: (String) -> Unit,
    onDismiss: () -> Unit,
    isLocked: Boolean = false
) {
    val container = LocalAppContainer.current
    val context = LocalContext.current
    val private = editorWindow(itemId, sourceUri, isLocal, isLocked)
    val engine = remember {
        VideoEditEngine(context.applicationContext, container.driveApiService, container.offlineMediaManager, container.videoTrimmer)
    }
    var load by remember { mutableStateOf<VideoLoad>(VideoLoad.Opening(null, false)) }
    LaunchedEffect(itemId, sourceUri) {
        load = try {
            VideoLoad.Ready(engine.open(itemId, if (isLocal) sourceUri else "", displayName) { load = VideoLoad.Opening(it, true) })
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            VideoLoad.Failed(e.message ?: "This video can't be opened")
        }
    }
    val customJson by container.preferencesManager.customEditorPresetsJsonFlow.collectAsStateWithLifecycle(initialValue = "")
    val looks = remember(customJson) {
        val saved = decodeCustomPresetsJson(customJson).map { LookPreset(it.id, it.name, "Saved", it.recipe, isCustom = true) }
        // A look that only touches grain or sharpness would do nothing on a video.
        (listOf(BUILT_IN_LOOKS.first()) + saved + BUILT_IN_LOOKS.drop(1))
            .filter { it.id == VideoEdits.ORIGINAL_LOOK || !videoColor(it.recipe).isNeutral }
    }

    when (val state = load) {
        is VideoLoad.Ready -> {
            val preview = remember(state.source) { VideoPreview(context.applicationContext, state.source) }
            DisposableEffect(preview) {
                onDispose {
                    preview.release()
                    state.source.temporary?.delete()
                }
            }
            LifecycleEventEffect(Lifecycle.Event.ON_STOP) { preview.pause() }
            val frames = remember(state.source) { mutableStateListOf<Bitmap?>().apply { repeat(FILM_FRAMES) { add(null) } } }
            LaunchedEffect(state.source) {
                runCatching { engine.filmstrip(state.source, FILM_FRAMES, 144) { i, frame -> frames[i] = frame } }
                    .onFailure { if (it is CancellationException) throw it }
            }
            VideoEditorContent(
                source = state.source,
                preview = preview,
                frames = frames,
                looks = looks,
                private = private,
                onPhoto = { at, edits, color -> engine.savePhoto(state.source, at, edits, color) },
                onSave = { edits, color, quality, plan, progress -> engine.save(state.source, edits, color, quality, plan, progress) },
                onGalleryChanged = { container.localMediaRepository.notifyPermissionChanged() },
                onSavedAndClose = onSavedAndClose,
                onDismiss = onDismiss
            )
        }
        is VideoLoad.Opening -> VideoWaiting(
            title = if (state.downloading) "Getting your video from Drive…" else "Opening video…",
            progress = state.progress, failed = false, onClose = onDismiss
        )
        is VideoLoad.Failed -> VideoWaiting(state.message, null, failed = true, onClose = onDismiss)
    }
}

@Composable
private fun VideoWaiting(title: String, progress: Float?, failed: Boolean, onClose: () -> Unit) {
    Column(
        Modifier.fillMaxSize().background(Color.Black).padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(18.dp, Alignment.CenterVertically)
    ) {
        when {
            failed -> Icon(Icons.Rounded.ErrorOutline, null, tint = EditorMuted, modifier = Modifier.size(44.dp))
            progress == null -> CircularProgressIndicator(color = EditorAccent, strokeWidth = 3.dp)
            else -> CircularProgressIndicator(
                progress = { progress }, color = EditorAccent, strokeWidth = 4.dp,
                trackColor = Color.White.copy(alpha = 0.1f), modifier = Modifier.size(56.dp)
            )
        }
        Text(title, color = Color.White, fontSize = 15.sp, textAlign = TextAlign.Center)
        EditorChip(if (failed) "Go back" else "Cancel", onClick = onClose)
    }
}

/** Everything on screen once the video is open. Takes its work as functions, so it can be tested without a player. */
@Composable
internal fun VideoEditorContent(
    source: VideoSource,
    preview: VideoPreview?,
    frames: List<Bitmap?>,
    looks: List<LookPreset>,
    private: Boolean,
    onPhoto: suspend (Long, VideoEdits, PhotoEditRecipe) -> String,
    onSave: suspend (VideoEdits, PhotoEditRecipe, VideoQuality, VideoSavePlan, (Float?) -> Unit) -> String,
    onGalleryChanged: () -> Unit,
    onSavedAndClose: (String) -> Unit,
    onDismiss: () -> Unit
) {
    val scope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current
    val view = LocalView.current
    val density = LocalDensity.current
    val snackbar = remember { SnackbarHostState() }

    val untouched = remember(source) { VideoEdits(endMs = source.durationMs, landscape = source.size.width > source.size.height) }
    var edits by remember(source) { mutableStateOf(untouched) }
    var undo by remember(source) { mutableStateOf<List<VideoEdits>>(emptyList()) }
    var redo by remember(source) { mutableStateOf<List<VideoEdits>>(emptyList()) }
    var tab by remember { mutableStateOf(VideoTab.CLIP) }
    var tone by remember { mutableStateOf(VideoTone.EXPOSURE) }
    var dialing by remember { mutableStateOf(false) }
    var aligning by remember { mutableStateOf(false) }
    var comparing by remember { mutableStateOf(false) }
    var showSave by remember { mutableStateOf(false) }
    var showDiscard by remember { mutableStateOf(false) }
    var busy by remember { mutableStateOf<String?>(null) }
    var progress by remember { mutableStateOf<Float?>(null) }
    var job by remember { mutableStateOf<Job?>(null) }

    val color = remember(edits.recipe, edits.lookId, edits.lookStrength, looks) { edits.color(looks) }
    val changed = !color.isNeutral || edits.hasGeometry || edits.hasSpeed || edits.hasSound || edits.isTrimmed(source.durationMs)
    val tick = { haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove) }

    fun checkpoint() {
        undo = (undo + edits).takeLast(40)
        redo = emptyList()
    }

    fun change(next: VideoEdits) {
        if (next == edits) return
        checkpoint()
        edits = next
        tick()
    }

    fun stepUndo() {
        val last = undo.lastOrNull() ?: return
        redo = redo + edits
        undo = undo.dropLast(1)
        edits = last
        tick()
    }

    fun stepRedo() {
        val next = redo.lastOrNull() ?: return
        undo = undo + edits
        redo = redo.dropLast(1)
        edits = next
        tick()
    }

    fun close() {
        if (busy != null) return
        if (changed) showDiscard = true else onDismiss()
    }

    fun run(title: String, failure: String, block: suspend () -> Unit) {
        if (busy != null) return
        preview?.pause()
        busy = title
        progress = null
        job = scope.launch {
            try {
                block()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                scope.launch { snackbar.showSnackbar(e.message ?: failure) }
            } finally {
                busy = null
                progress = null
            }
        }
    }

    BackHandler {
        when {
            busy != null -> job?.cancel()
            else -> close()
        }
    }
    DisposableEffect(busy != null) {
        // A phone that falls asleep halfway would pause the export.
        view.keepScreenOn = busy != null
        onDispose { view.keepScreenOn = false }
    }

    // Keep the player in step with the edits.
    LaunchedEffect(preview, edits.startMs, edits.endMs) { preview?.setClip(edits.startMs, edits.endMs) }
    LaunchedEffect(preview, edits.volume, edits.speed) { preview?.setSound(edits.volume, edits.speed) }
    val shownColor by rememberUpdatedState(if (comparing) PhotoEditRecipe() else color)
    LaunchedEffect(preview, preview?.player) {
        val p = preview ?: return@LaunchedEffect
        snapshotFlow { shownColor }.conflate().collect { recipe ->
            withContext(Dispatchers.Default) { p.colors.set(recipe) }
            p.redraw()
        }
    }
    LaunchedEffect(preview, preview?.playing) {
        while (preview?.playing == true) {
            withFrameNanos { }
            preview.tick()
        }
    }
    LaunchedEffect(preview?.problem) { preview?.problem?.let { snackbar.showSnackbar(it) } }

    val sample = frames.getOrNull(frames.size / 2) ?: frames.firstOrNull { it != null }
    val lookThumbs by produceState<Map<String, Bitmap>>(emptyMap(), sample, looks) {
        val thumb = sample?.limitEditorSize(180) ?: return@produceState
        value = withContext(Dispatchers.Default) {
            looks.associate { it.id to if (it.recipe.isNeutral) thumb else PhotoColorEngine.renderBitmap(thumb, videoColor(it.recipe)).first }
        }
    }
    val automatic by produceState<PhotoEditRecipe?>(null, sample) {
        val thumb = sample ?: return@produceState
        value = withContext(Dispatchers.Default) {
            val small = thumb.limitEditorSize(192)
            val pixels = IntArray(small.width * small.height)
            small.getPixels(pixels, 0, small.width, 0, 0, small.width, small.height)
            videoColor(suggestProAutoTone(pixels))
        }
    }
    val chrome by animateFloatAsState(if (dialing) 0f else 1f, tween(if (dialing) 120 else 240), label = "videoChrome")

    val topBar: @Composable () -> Unit = {
        Row(
            Modifier.fillMaxWidth().statusBarsPadding().padding(horizontal = 6.dp, vertical = 4.dp).graphicsLayer { alpha = chrome },
            verticalAlignment = Alignment.CenterVertically
        ) {
            EditorAction(Icons.Rounded.Close, "Close editor", onClick = ::close)
            EditorAction(Icons.AutoMirrored.Rounded.Undo, "Undo", undo.isNotEmpty(), onClick = ::stepUndo)
            EditorAction(Icons.AutoMirrored.Rounded.Redo, "Redo", redo.isNotEmpty(), onClick = ::stepRedo)
            Spacer(Modifier.weight(1f))
            HoldToCompare(enabled = !color.isNeutral || edits.crop.isCropped || abs(edits.straighten) >= 0.05f) { comparing = it }
            EditorAction(Icons.Rounded.PhotoCamera, "Save this frame as a photo") {
                val at = preview?.positionMs ?: 0L
                val now = edits
                run("Saving photo…", "Couldn't save this frame") {
                    val name = onPhoto(at, now, color)
                    onGalleryChanged()
                    scope.launch { snackbar.showSnackbar("Photo saved: $name") }
                }
            }
            Spacer(Modifier.width(4.dp))
            val fill by animateColorAsState(if (changed) EditorAccent else EditorCardBg, label = "saveFill")
            Box(
                Modifier.height(40.dp).clip(CircleShape)
                    .oneUiClickable(enabled = changed, pressedScale = 0.92f) {
                        preview?.pause()
                        showSave = true
                    }
                    .semantics { role = Role.Button; contentDescription = "Save a copy" }
                    .background(fill, CircleShape).padding(horizontal = 18.dp),
                contentAlignment = Alignment.Center
            ) {
                Text("Save", color = if (changed) EditorSurface else EditorMuted, maxLines = 1, fontSize = 14.sp, fontWeight = FontWeight.Bold)
            }
        }
    }

    val canvas: @Composable (Modifier) -> Unit = { area ->
        VideoCanvas(
            area = area, source = source, preview = preview,
            edits = if (comparing) edits.copy(crop = CropRectNorm(), straighten = 0f) else edits,
            cropping = tab == VideoTab.CROP && !comparing,
            instant = dialing, aligning = aligning,
            onCropStart = ::checkpoint,
            onCrop = { edits = edits.copy(crop = it) }
        )
    }

    val timeline: @Composable () -> Unit = {
        Column(Modifier.graphicsLayer { alpha = chrome }) {
            var resume by remember { mutableStateOf(false) }
            VideoTimeline(
                frames = frames, durationMs = source.durationMs, startMs = edits.startMs, endMs = edits.endMs,
                positionMs = { preview?.positionMs ?: edits.startMs },
                playing = preview?.playing == true, enabled = busy == null,
                onPlay = { preview?.toggle(); tick() },
                onGrab = { grip ->
                    resume = grip == TimelineGrip.PLAYHEAD && preview?.playing == true
                    preview?.pause()
                    if (grip != TimelineGrip.PLAYHEAD) checkpoint()
                },
                onMove = { grip, ms ->
                    val at = when (grip) {
                        TimelineGrip.START -> { edits = edits.withStart(ms); edits.startMs }
                        TimelineGrip.END -> { edits = edits.withEnd(ms, source.durationMs); edits.endMs }
                        TimelineGrip.PLAYHEAD -> ms.coerceIn(edits.startMs, edits.endMs)
                    }
                    preview?.seek(at)
                },
                onRelease = {
                    tick()
                    if (resume) preview?.play()
                }
            )
        }
    }

    val dock: @Composable (Modifier, androidx.compose.ui.unit.Dp) -> Unit = { area, limit ->
        Column(
            area.clip(EditorDockShape).background(EditorPanelBg).border(1.dp, EditorHairline, EditorDockShape).navigationBarsPadding()
        ) {
            timeline()
            AnimatedContent(
                tab,
                transitionSpec = {
                    (fadeIn(tween(200, delayMillis = 60)) + slideInVertically(editorSpring()) { it / 10 })
                        .togetherWith(fadeOut(tween(90)))
                        .using(SizeTransform(clip = true) { _, _ -> editorSpring() })
                },
                contentAlignment = Alignment.BottomCenter, label = "videoDock"
            ) { page ->
                Column(
                    Modifier.fillMaxWidth().heightIn(max = limit).verticalScroll(rememberScrollState()).padding(top = 6.dp, bottom = 4.dp),
                    horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    when (page) {
                        VideoTab.CLIP -> ClipPage(source, edits, ::checkpoint, { edits = it }, ::change)
                        VideoTab.ADJUST -> {
                            val value = tone.get(edits.recipe)
                            PrecisionRulerDial(
                                label = tone.label, value = value,
                                range = if (tone.oneSided) 0f..tone.limit else -tone.limit..tone.limit,
                                step = if (tone.limit > 1f) 0.05f else 0.01f,
                                valueFormatter = { v ->
                                    if (tone == VideoTone.EXPOSURE) String.format(java.util.Locale.US, if (abs(v) < 0.005f) "0.00 EV" else "%+.2f EV", v)
                                    else (v * 100f).roundToInt().let { if (it > 0 && !tone.oneSided) "+$it" else "$it" }
                                },
                                checkpoint = ::checkpoint,
                                onDragStateChange = { dialing = it }
                            ) { edits = edits.copy(recipe = tone.set(edits.recipe, it)) }
                            LazyRow(contentPadding = PaddingValues(horizontal = 10.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                item {
                                    val auto = automatic
                                    val on = auto != null && edits.recipe == auto
                                    RingToolButton(
                                        "Auto", Icons.Rounded.AutoAwesome, on, if (on) 1f else 0f,
                                        onSelect = { if (auto != null) change(edits.copy(recipe = if (on) PhotoEditRecipe() else auto)) },
                                        onReset = { change(edits.copy(recipe = PhotoEditRecipe())) }
                                    )
                                }
                                items(VideoTone.entries) { t ->
                                    RingToolButton(
                                        t.label, t.icon, t == tone, t.get(edits.recipe) / t.limit,
                                        onSelect = { tone = t },
                                        onReset = { change(edits.copy(recipe = t.set(edits.recipe, 0f))) }
                                    )
                                }
                            }
                        }
                        VideoTab.LOOKS -> LooksPage(edits, looks, lookThumbs, sample, chrome, ::checkpoint, { dialing = it }, { edits = it }, ::change)
                        VideoTab.CROP -> CropPage(source, edits, ::checkpoint, { dialing = it; aligning = it }, { edits = it }, ::change)
                    }
                }
            }
            EditorTabBar(
                tabs = VideoTab.entries.map { t ->
                    DockTab(
                        t, t.label, t.icon, edited = when (t) {
                            VideoTab.CLIP -> edits.isTrimmed(source.durationMs) || edits.hasSpeed || edits.hasSound
                            VideoTab.ADJUST -> !edits.recipe.isNeutral
                            VideoTab.LOOKS -> edits.lookId != VideoEdits.ORIGINAL_LOOK
                            VideoTab.CROP -> edits.hasGeometry
                        }
                    )
                },
                selected = tab, modifier = Modifier.graphicsLayer { alpha = chrome }
            ) {
                if (it != tab) tick()
                tab = it
            }
        }
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        BoxWithConstraints(Modifier.fillMaxSize()) {
            val wide = maxWidth > maxHeight * 1.15f && maxWidth >= 600.dp
            val limit = if (wide) maxHeight * 0.5f else maxHeight * 0.36f
            Column(Modifier.fillMaxSize()) {
                topBar()
                if (wide) {
                    Row(Modifier.weight(1f).fillMaxWidth()) {
                        canvas(Modifier.weight(1f).fillMaxHeight())
                        Box(Modifier.width(380.dp).fillMaxHeight(), contentAlignment = Alignment.BottomCenter) {
                            dock(Modifier.fillMaxWidth(), limit)
                        }
                    }
                } else {
                    canvas(Modifier.weight(1f).fillMaxWidth())
                    dock(Modifier.fillMaxWidth(), limit)
                }
            }
        }
        busy?.let { title -> EditorBusyOverlay(title, progress) { job?.cancel() } }
        LuminaSnackbarHost(snackbar, Modifier.align(Alignment.BottomCenter).navigationBarsPadding().padding(bottom = 240.dp))
    }

    if (showSave) {
        SaveVideoSheet(source, edits, color.isNeutral, private, onDismiss = { showSave = false }) { quality, plan ->
            showSave = false
            val now = edits
            run(if (plan.copiesStream) "Copying video…" else "Saving video…", "Couldn't save the video") {
                val name = onSave(now, color, quality, plan) { progress = it }
                onGalleryChanged()
                onSavedAndClose("Saved edited copy: $name")
            }
        }
    }

    if (showDiscard) {
        LuminaHyperModalDialog(
            onDismissRequest = { showDiscard = false },
            containerColor = Color(0xFF181A22), borderColor = Color.White.copy(alpha = 0.13f)
        ) { dismissSmooth ->
            Text("Discard changes?", color = Color.White, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
            Text("Your edits haven't been saved yet.", color = Color.White.copy(alpha = 0.72f), fontSize = 14.sp)
            LuminaDialogActionRow(
                secondaryLabel = "Keep editing", primaryLabel = "Discard", primaryDestructive = true, darkroomStyle = true,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = { dismissSmooth(); onDismiss() }
            )
        }
    }
}

@Composable
private fun HoldToCompare(enabled: Boolean, onHold: (Boolean) -> Unit) {
    val hold by rememberUpdatedState(onHold)
    var held by remember { mutableStateOf(false) }
    Box(
        Modifier.size(44.dp).clip(CircleShape).pointerInput(enabled) {
            if (!enabled) return@pointerInput
            awaitEachGesture {
                awaitFirstDown().consume()
                held = true
                hold(true)
                try {
                    waitForUpOrCancellation()
                } finally {
                    held = false
                    hold(false)
                }
            }
        }.semantics {
            role = Role.Button
            contentDescription = "Hold to see the original"
            if (enabled) onClick("Switch original on or off") { held = !held; hold(held); true }
        },
        contentAlignment = Alignment.Center
    ) {
        Icon(
            Icons.Rounded.Compare, null, Modifier.size(21.dp),
            tint = if (held) EditorAccent else if (enabled) Color.White else Color(0xFF626A75)
        )
    }
}

@Composable
private fun VideoCanvas(
    area: Modifier,
    source: VideoSource,
    preview: VideoPreview?,
    edits: VideoEdits,
    cropping: Boolean,
    instant: Boolean,
    aligning: Boolean,
    onCropStart: () -> Unit,
    onCrop: (CropRectNorm) -> Unit
) {
    val density = LocalDensity.current
    BoxWithConstraints(area.padding(horizontal = 8.dp, vertical = 4.dp)) {
        // Room for the crop handles to be grabbed at the very edge.
        val margin = with(density) { if (cropping) 14.dp.toPx() else 0f }
        val viewW = constraints.maxWidth.toFloat()
        val viewH = constraints.maxHeight.toFloat()
        val place = VideoGeometry.placement(
            source.size, edits, (viewW - 2 * margin).coerceAtLeast(1f), (viewH - 2 * margin).coerceAtLeast(1f), whole = cropping
        )
        val spec = if (instant) snap<Float>() else editorSpring()
        val scale by animateFloatAsState(place.scale, spec, label = "scale")
        val degrees by animateFloatAsState(place.degrees, spec, label = "degrees")
        val turn by animateFloatAsState(place.turnDegrees, spec, label = "turn")
        val mirror by animateFloatAsState(place.mirror, spec, label = "mirror")
        val shiftX by animateFloatAsState(place.shiftX, spec, label = "shiftX")
        val shiftY by animateFloatAsState(place.shiftY, spec, label = "shiftY")
        val width by animateFloatAsState(place.width, spec, label = "width")
        val height by animateFloatAsState(place.height, spec, label = "height")

        // The video surface keeps one size. Resizing it on every animation frame would make it flicker.
        val base = remember(source) {
            val fit = min(viewW / source.size.width, viewH / source.size.height).takeIf { it > 0f } ?: 1f
            Size(source.size.width * fit, source.size.height * fit)
        }
        Box(
            Modifier.fillMaxSize()
                .semantics {
                    contentDescription = "Video preview"
                    if (!cropping) onClick("Play or pause") { preview?.toggle(); true }
                }
                .pointerInput(cropping, preview) {
                    if (cropping) return@pointerInput
                    awaitEachGesture {
                        awaitFirstDown()
                        if (waitForUpOrCancellation() != null) preview?.toggle()
                    }
                }
                .drawWithContent {
                    val left = (size.width - width) / 2f
                    val top = (size.height - height) / 2f
                    clipRect(left, top, left + width, top + height) { this@drawWithContent.drawContent() }
                },
            contentAlignment = Alignment.Center
        ) {
            Box(
                Modifier.requiredSize(with(density) { base.width.toDp() }, with(density) { base.height.toDp() }).graphicsLayer {
                    rotationZ = degrees
                    scaleX = mirror
                    translationX = shiftX
                    translationY = shiftY
                }
            ) {
                val inner = Modifier.fillMaxSize().graphicsLayer {
                    val zoom = scale * source.size.width / base.width
                    rotationZ = turn
                    scaleX = zoom
                    scaleY = zoom
                }
                val player = preview?.player
                if (player != null) {
                    AndroidView(
                        factory = { TextureView(it) },
                        update = { player.setVideoTextureView(it) },
                        modifier = inner
                    )
                } else Box(inner.background(EditorCardBg))
            }
        }

        if (cropping && viewW > 40f && viewH > 40f) {
            val left = (viewW - place.width) / 2f
            val top = (viewH - place.height) / 2f
            val full = VideoGeometry.oriented(source.size, edits)
            CropOverlay(
                imgRect = Rect(left, top, left + place.width, top + place.height),
                crop = edits.crop, imageWidth = full.width, imageHeight = full.height,
                aspect = edits.aspect, landscape = edits.landscape, aligning = aligning,
                onDragStart = onCropStart, onCrop = onCrop
            )
        }
        AnimatedVisibility(
            preview?.playing != true && !cropping && !instant,
            Modifier.align(Alignment.Center), enter = fadeIn() + scaleIn(initialScale = 0.7f), exit = fadeOut() + scaleOut(targetScale = 1.2f)
        ) {
            Box(Modifier.size(64.dp).background(Color.Black.copy(alpha = 0.42f), CircleShape), contentAlignment = Alignment.Center) {
                Icon(Icons.Rounded.PlayArrow, null, tint = Color.White, modifier = Modifier.size(36.dp))
            }
        }
    }
}

@Composable
private fun ClipPage(
    source: VideoSource,
    edits: VideoEdits,
    checkpoint: () -> Unit,
    onEdit: (VideoEdits) -> Unit,
    onChange: (VideoEdits) -> Unit
) {
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 14.dp).selectableGroup(),
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        VIDEO_SPEEDS.forEach { speed ->
            val on = abs(speed - edits.speed) < 0.001f
            val fill by animateColorAsState(if (on) EditorAccent.copy(alpha = 0.18f) else EditorCardBg, label = "speed")
            Box(
                Modifier.weight(1f).height(44.dp).clip(RoundedCornerShape(14.dp))
                    .selectable(on, role = Role.RadioButton) { onChange(edits.copy(speed = speed)) }
                    .semantics { contentDescription = "Speed ${speed.toString().removeSuffix(".0")}×" }
                    .background(fill).border(1.dp, if (on) EditorAccent.copy(alpha = 0.5f) else EditorHairline, RoundedCornerShape(14.dp)),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    formatSpeed(speed), color = if (on) EditorAccent else Color.White, fontSize = 13.sp, maxLines = 1,
                    fontWeight = if (on) FontWeight.Bold else FontWeight.Medium
                )
            }
        }
    }
    if (source.hasAudio) {
        Row(Modifier.fillMaxWidth().padding(start = 8.dp, end = 14.dp), verticalAlignment = Alignment.CenterVertically) {
            val muted = edits.volume <= 0.005f
            EditorAction(
                if (muted) Icons.AutoMirrored.Rounded.VolumeOff else Icons.AutoMirrored.Rounded.VolumeUp,
                if (muted) "Turn sound on" else "Mute", tint = if (muted) EditorAccent else null
            ) { onChange(edits.copy(volume = if (muted) 1f else 0f)) }
            Box(Modifier.weight(1f)) {
                EditorSlider("Volume", edits.volume, 0f..1f, reset = 1f, compact = true, checkpoint = checkpoint) { onEdit(edits.copy(volume = it)) }
            }
        }
    }
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 18.dp).heightIn(min = 44.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        val hint = when {
            edits.hasSpeed -> "Plays for ${formatClipTime(edits.outputMs)} after the speed change"
            edits.isTrimmed(source.durationMs) -> "Keeps ${formatClipTime(edits.clipMs)} of ${formatClipTime(source.durationMs)}"
            else -> "Drag the ends to trim. Hold still for exact cuts."
        }
        Text(hint, color = EditorMuted, fontSize = 12.sp, lineHeight = 16.sp, modifier = Modifier.weight(1f))
        if (edits.isTrimmed(source.durationMs)) {
            EditorChip("Whole video") { onChange(edits.copy(startMs = 0L, endMs = source.durationMs)) }
        }
    }
}

@Composable
private fun LooksPage(
    edits: VideoEdits,
    looks: List<LookPreset>,
    thumbs: Map<String, Bitmap>,
    sample: Bitmap?,
    chrome: Float,
    checkpoint: () -> Unit,
    onDialing: (Boolean) -> Unit,
    onEdit: (VideoEdits) -> Unit,
    onChange: (VideoEdits) -> Unit
) {
    val active = looks.firstOrNull { it.id == edits.lookId } ?: looks.first()
    if (active.id != VideoEdits.ORIGINAL_LOOK) {
        PrecisionRulerDial(
            label = active.label, value = edits.lookStrength, range = 0f..1f, reset = 1f,
            valueFormatter = { "${(it * 100f).roundToInt()}%" }, checkpoint = checkpoint, onDragStateChange = onDialing
        ) { onEdit(edits.copy(lookStrength = it)) }
    }
    var picked by remember { mutableStateOf("All") }
    val groups = remember(looks) { listOf("All") + looks.drop(1).map { it.category }.distinct() }
    val group = picked.takeIf { it in groups } ?: "All"
    Box(Modifier.graphicsLayer { alpha = chrome }) {
        SubCategoryPillBar(
            items = groups.map { it to (it != "All" && active.id != VideoEdits.ORIGINAL_LOOK && active.category == it) },
            selected = group, labelOf = { it }, onSelect = { picked = it }
        )
    }
    LazyRow(contentPadding = PaddingValues(horizontal = 14.dp, vertical = 4.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        items(looks.filter { it.id == VideoEdits.ORIGINAL_LOOK || group == "All" || it.category == group }, key = { it.id }) { look ->
            LookCard(look, thumbs[look.id] ?: sample, active.id == look.id, Modifier.animateItem()) {
                if (active.id != look.id) onChange(
                    edits.copy(lookId = look.id, lookStrength = if (edits.lookStrength <= 0.01f) 1f else edits.lookStrength)
                )
            }
        }
    }
}

@Composable
private fun CropPage(
    source: VideoSource,
    edits: VideoEdits,
    checkpoint: () -> Unit,
    onDialing: (Boolean) -> Unit,
    onEdit: (VideoEdits) -> Unit,
    onChange: (VideoEdits) -> Unit
) {
    fun shape(aspect: CropAspect, landscape: Boolean) {
        val full = VideoGeometry.oriented(source.size, edits)
        val crop = cropForAspect(aspect, landscape, full.width.toFloat() / full.height)
        onChange(edits.copy(aspect = aspect, landscape = landscape, crop = crop ?: edits.crop))
    }
    PrecisionRulerDial(
        label = "Straighten", value = edits.straighten, range = -45f..45f, step = 0.1f,
        valueFormatter = { String.format(java.util.Locale.US, "%+.1f°", it) },
        checkpoint = checkpoint, onDragStateChange = onDialing
    ) { onEdit(edits.copy(straighten = it)) }
    Row(
        Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally)
    ) {
        EditorChip("Rotate", icon = Icons.Rounded.Rotate90DegreesCw) { onChange(edits.turnedClockwise()) }
        EditorChip("Mirror", edits.mirrored, Icons.Rounded.Flip) { onChange(edits.flipped()) }
        EditorAction(Icons.Rounded.Refresh, "Reset crop and rotation", edits.hasGeometry) {
            onChange(
                edits.copy(
                    turns = 0, mirrored = false, straighten = 0f, crop = CropRectNorm(), aspect = CropAspect.FREE,
                    landscape = source.size.width > source.size.height
                )
            )
        }
    }
    LazyRow(
        Modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 10.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally), verticalAlignment = Alignment.CenterVertically
    ) {
        if (edits.aspect != CropAspect.FREE && edits.aspect != CropAspect.SQUARE) item {
            EditorChip(if (edits.landscape) "Landscape" else "Portrait", true, Icons.Rounded.SwapHoriz) { shape(edits.aspect, !edits.landscape) }
        }
        items(CropAspect.entries) { aspect ->
            EditorChip(aspect.displayLabel(edits.landscape), edits.aspect == aspect) { shape(aspect, edits.landscape) }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun SaveVideoSheet(
    source: VideoSource,
    edits: VideoEdits,
    neutralColor: Boolean,
    private: Boolean,
    onDismiss: () -> Unit,
    onSave: (VideoQuality, VideoSavePlan) -> Unit
) {
    ModalBottomSheet(onDismissRequest = onDismiss, containerColor = EditorPanelBg, shape = EditorDockShape) {
        SaveVideoOptions(source, edits, neutralColor, private, onSave)
    }
}

@Composable
internal fun SaveVideoOptions(
    source: VideoSource,
    edits: VideoEdits,
    neutralColor: Boolean,
    private: Boolean,
    onSave: (VideoQuality, VideoSavePlan) -> Unit
) {
    val full = VideoGeometry.output(source.size, edits)
    val choices = remember(source, edits, neutralColor) {
        VideoQuality.entries.filter { it.shortSide == null || it.shortSide < full.shortSide }
            .map { it to planVideoSave(source.size, source.durationMs, source.bitrate, source.fps, edits, neutralColor, it) }
    }
    var picked by remember { mutableStateOf(VideoQuality.ORIGINAL) }
    val plan = choices.first { it.first == picked }.second
    Column(
        Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 18.dp).padding(bottom = 18.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Text("Save a copy", color = Color.White, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
        Row(Modifier.selectableGroup(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            choices.forEach { (quality, option) ->
                val on = quality == picked
                val shape = RoundedCornerShape(18.dp)
                val outline by animateColorAsState(if (on) EditorAccent else EditorHairline, label = "quality")
                Column(
                    Modifier.weight(1f).clip(shape).selectable(on, role = Role.RadioButton) { picked = quality }
                        .background(if (on) EditorAccent.copy(alpha = 0.12f) else EditorCardBg)
                        .border(if (on) 1.5.dp else 1.dp, outline, shape).padding(horizontal = 12.dp, vertical = 12.dp),
                    verticalArrangement = Arrangement.spacedBy(3.dp)
                ) {
                    Text(quality.label, color = if (on) EditorAccent else Color.White, fontSize = 14.sp, fontWeight = FontWeight.Bold, maxLines = 1)
                    Text("${option.frame.width} × ${option.frame.height}", color = EditorMuted, fontSize = 11.sp, maxLines = 1)
                    Text("about ${formatFileSize(option.estimatedBytes)}", color = EditorMuted, fontSize = 11.sp, maxLines = 1)
                }
            }
        }
        val note = if (plan.copiesStream) {
            if (edits.startMs > 0L) "Saved in seconds without quality loss. It can start a moment earlier than your cut."
            else "Saved in seconds without quality loss."
        } else "Your original stays as it is."
        Text(
            if (private) "$note The copy goes to your normal gallery, outside the locked album." else note,
            color = EditorMuted, fontSize = 12.sp, lineHeight = 17.sp
        )
        EditorPrimaryButton("Save copy", Modifier.fillMaxWidth(), Icons.Rounded.Check) { onSave(picked, plan) }
    }
}

