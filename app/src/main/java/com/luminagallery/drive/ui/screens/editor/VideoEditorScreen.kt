package com.luminagallery.drive.ui.screens.editor

import android.graphics.Bitmap
import android.view.TextureView
import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.*
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.*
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
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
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
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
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
import java.io.IOException
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

private enum class VideoTab(val label: String, val icon: ImageVector) {
    CLIP("Clip", Icons.Rounded.ContentCut),
    ADJUST("Adjust", Icons.Rounded.Tune),
    LOOKS("Looks", Icons.Rounded.Palette),
    CROP("Crop", Icons.Rounded.Crop),
    SOUND("Sound", Icons.Rounded.MusicNote),
    MARKUP("Markup", Icons.Rounded.Draw)
}

/** What can be changed on moving pictures: everything that works pixel by pixel, and the vignette laid on top. */
private val VIDEO_GROUPS = AdjustGroup.entries - AdjustGroup.DETAIL
private val VIDEO_TONES = Tone.entries.filter { it.perPixel || it == Tone.VIGNETTE }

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
    val favorites by container.preferencesManager.favoriteEditorLooksFlow.collectAsStateWithLifecycle(initialValue = emptyList())
    val scope = rememberCoroutineScope()
    val looks = remember(customJson) {
        val saved = decodeCustomPresetsJson(customJson).map { LookPreset(it.id, it.name, "Saved", it.recipe, isCustom = true) }
        // A look that only touches grain or sharpness would do nothing on a video.
        (listOf(BUILT_IN_LOOKS.first()) + saved + BUILT_IN_LOOKS.drop(1))
            .filter { it.id == VideoEdits.ORIGINAL_LOOK || !videoColor(it.recipe).isNeutral || it.recipe.vignette != 0f }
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
                favorites = favorites,
                onFavorite = { id -> scope.launch { container.preferencesManager.toggleFavoriteEditorLook(id) } },
                onMusic = engine::openMusic,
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
    onDismiss: () -> Unit,
    favorites: List<String> = emptyList(),
    onFavorite: (String) -> Unit = {},
    onMusic: suspend (Uri) -> MusicTrack = { throw IOException("Music isn't available here") }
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
    var group by remember { mutableStateOf(AdjustGroup.LIGHT) }
    var dockOpen by remember { mutableStateOf(true) }
    var cropTouch by remember { mutableStateOf(CropTouch.NONE) }
    val markupState = remember { MarkupState() }
    var dialing by remember { mutableStateOf(false) }
    var aligning by remember { mutableStateOf(false) }
    var comparing by remember { mutableStateOf(false) }
    var showSave by remember { mutableStateOf(false) }
    var showDiscard by remember { mutableStateOf(false) }
    var busy by remember { mutableStateOf<String?>(null) }
    var progress by remember { mutableStateOf<Float?>(null) }
    var job by remember { mutableStateOf<Job?>(null) }

    val color = remember(edits.recipe, edits.lookId, edits.lookStrength, looks) { edits.color(looks) }
    val changed = !color.isNeutral || edits.hasGeometry || edits.hasSpeed || edits.hasSound || edits.isTrimmed(source.durationMs) ||
        edits.music != null || edits.markup.isNotEmpty()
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
            tab == VideoTab.MARKUP && edits.markup.any { it.id == markupState.selected } -> markupState.selected = null
            else -> close()
        }
    }
    DisposableEffect(busy != null) {
        // A phone that falls asleep halfway would pause the export.
        view.keepScreenOn = busy != null
        onDispose { view.keepScreenOn = false }
    }

    // Keep the player in step with the edits.
    LaunchedEffect(preview, edits.kept) { preview?.setKept(edits.kept) }
    LaunchedEffect(preview, edits.music, edits.musicVolume, edits.speed) { preview?.setMusic(edits.music, edits.musicVolume) }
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

    // The caption editor brings its own buttons.
    val notTyping by animateFloatAsState(if (markupState.typing != null) 0f else 1f, tween(160), label = "notTyping")
    val topBar: @Composable () -> Unit = {
        Row(
            Modifier.fillMaxWidth().statusBarsPadding().padding(horizontal = 6.dp, vertical = 4.dp).graphicsLayer { alpha = chrome * notTyping },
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

    val pickMusic = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) scope.launch {
            try {
                val track = onMusic(uri)
                change(edits.copy(music = track))
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                snackbar.showSnackbar(e.message ?: "This sound file can't be used")
            }
        }
    }

    val canvas: @Composable (Modifier) -> Unit = { area ->
        VideoCanvas(
            area = area, source = source, preview = preview,
            edits = if (comparing) edits.copy(crop = CropRectNorm(), straighten = 0f, markup = emptyList()) else edits,
            vignette = if (comparing) 0f else color.vignette,
            cropping = tab == VideoTab.CROP && !comparing,
            instant = dialing, aligning = aligning, touch = cropTouch,
            onCropStart = ::checkpoint, onTouch = { cropTouch = it },
            onCrop = { edits = edits.copy(crop = it) },
            markup = markupState, drawing = tab == VideoTab.MARKUP && !comparing,
            onMarkup = { change(edits.copy(markup = it)) }
        )
    }

    val timeline: @Composable () -> Unit = {
        Column(Modifier.graphicsLayer { alpha = chrome }) {
            var resume by remember { mutableStateOf(false) }
            if (tab != VideoTab.CLIP) VideoScrubber(
                parts = edits.parts, positionMs = { preview?.positionMs ?: edits.startMs },
                playing = preview?.playing == true, enabled = busy == null,
                onPlay = { preview?.toggle(); tick() },
                onGrab = { resume = preview?.playing == true; preview?.pause() },
                onMove = { preview?.seek(it) },
                onRelease = { if (resume) preview?.play() }
            ) else VideoTimeline(
                frames = frames, durationMs = source.durationMs, startMs = edits.startMs, endMs = edits.endMs, parts = edits.parts,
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
            area.graphicsLayer { alpha = notTyping }.clip(EditorDockShape).background(EditorPanelBg).border(1.dp, EditorHairline, EditorDockShape).navigationBarsPadding()
        ) {
            Box(Modifier.graphicsLayer { alpha = chrome }) { DockGrip(dockOpen) { dockOpen = it } }
            timeline()
            AnimatedVisibility(
                dockOpen, enter = expandVertically(editorSpring(), expandFrom = Alignment.Top) + fadeIn(tween(180)),
                exit = shrinkVertically(editorSpring(), shrinkTowards = Alignment.Top) + fadeOut(tween(100)),
                modifier = Modifier.weight(1f, fill = false)
            ) { AnimatedContent(
                tab,
                transitionSpec = {
                    (fadeIn(tween(200, delayMillis = 60)) + slideInVertically(editorSpring()) { it / 10 })
                        .togetherWith(fadeOut(tween(90)))
                        .using(SizeTransform(clip = true) { _, _ -> editorSpring() })
                },
                contentAlignment = Alignment.BottomCenter, label = "videoDock"
            ) { page ->
                Column(
                    Modifier.fillMaxWidth().heightIn(max = if (page == VideoTab.ADJUST) limit - 38.dp else limit).verticalScroll(rememberScrollState()).padding(top = 4.dp, bottom = 6.dp),
                    horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    when (page) {
                        VideoTab.CLIP -> ClipPage(source, edits, { preview?.positionMs ?: edits.startMs }, ::change)
                        VideoTab.SOUND -> SoundPage(
                            source, edits, ::checkpoint, { edits = it }, ::change, onPick = { runCatching { pickMusic.launch("audio/*") } }
                        )
                        VideoTab.ADJUST -> {
                            val auto = automatic
                            val on = auto != null && edits.recipe == auto
                            AdjustPanel(
                                recipe = edits.recipe, tones = VIDEO_TONES, groups = VIDEO_GROUPS,
                                group = group,
                                autoOn = on, onAuto = { if (auto != null) change(edits.copy(recipe = if (on) PhotoEditRecipe() else auto)) },
                                histogram = null, checkpoint = ::checkpoint, onDialing = { dialing = it },
                                onChange = { edits = edits.copy(recipe = it) }
                            )
                        }
                        VideoTab.LOOKS -> LooksPanel(
                            looks = looks, thumbs = lookThumbs, fallback = sample, activeId = edits.lookId, strength = edits.lookStrength,
                            favorites = favorites, checkpoint = ::checkpoint, onDialing = { dialing = it }, onFavorite = onFavorite,
                            onStrength = { edits = edits.copy(lookStrength = it) }, onDelete = null
                        ) { look ->
                            change(edits.copy(lookId = look.id, lookStrength = if (edits.lookStrength <= 0.01f) 1f else edits.lookStrength))
                        }
                        VideoTab.CROP -> CropPanel(
                            angle = { edits.straighten }, kinds = listOf(AngleKind.STRAIGHTEN),
                            onAngle = { _, value -> edits = edits.copy(straighten = value) },
                            aspect = edits.aspect, landscape = edits.landscape,
                            onAspect = { aspect, landscape ->
                                val full = VideoGeometry.oriented(source.size, edits)
                                val crop = cropForAspect(aspect, landscape, full.width.toFloat() / full.height)
                                change(edits.copy(aspect = aspect, landscape = landscape, crop = crop ?: edits.crop))
                            },
                            edited = edits.hasGeometry, mirrored = edits.mirrored, checkpoint = ::checkpoint,
                            onDialing = { dialing = it; aligning = it }, onAuto = null,
                            onLeft = { change(edits.turnedCounterclockwise()) }, onRight = { change(edits.turnedClockwise()) },
                            onMirror = { change(edits.flipped()) }, onFlip = null,
                            onReset = { change(edits.unshaped(source.size.width > source.size.height)) }
                        )
                        VideoTab.MARKUP -> Column(
                            Modifier.fillMaxWidth().animateContentSize(editorSpring()), verticalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            MarkupPanel(edits.markup, markupState, offerBlur = false, checkpoint = ::checkpoint) { edits = edits.copy(markup = it) }
                        }
                    }
                }
            } }
            AnimatedVisibility(
                tab == VideoTab.ADJUST && dockOpen, Modifier.graphicsLayer { alpha = chrome },
                enter = expandVertically(editorSpring()) + fadeIn(tween(180)), exit = shrinkVertically(editorSpring()) + fadeOut(tween(100))
            ) {
                AdjustTabs(VIDEO_GROUPS, group, edits.recipe) { group = it }
            }
            EditorTabBar(
                tabs = VideoTab.entries.map { t ->
                    DockTab(
                        t, t.label, t.icon, edited = when (t) {
                            VideoTab.CLIP -> edits.isTrimmed(source.durationMs) || edits.hasSpeed
                            VideoTab.SOUND -> edits.hasSound || edits.music != null
                            VideoTab.MARKUP -> edits.markup.isNotEmpty()
                            VideoTab.ADJUST -> !edits.recipe.isNeutral
                            VideoTab.LOOKS -> edits.lookId != VideoEdits.ORIGINAL_LOOK
                            VideoTab.CROP -> edits.hasGeometry
                        }
                    )
                },
                selected = tab, modifier = Modifier.graphicsLayer { alpha = chrome }
            ) {
                tick()
                dockOpen = it != tab || !dockOpen
                markupState.selected = null
                tab = it
            }
        }
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        BoxWithConstraints(Modifier.fillMaxSize()) {
            val wide = maxWidth > maxHeight * 1.15f && maxWidth >= 600.dp
            val limit = if (wide) maxHeight * 0.5f else maxHeight * 0.4f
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
        CaptionEditor(markupState) { label, id ->
            val next = edits.markup.withCaption(label, id)
            change(edits.copy(markup = next))
            markupState.selected = (id ?: next.lastOrNull()?.id).takeIf { label.text.isNotBlank() }
        }
        busy?.let { title -> EditorBusyOverlay(title, progress) { job?.cancel() } }
        LuminaSnackbarHost(snackbar, Modifier.align(Alignment.TopCenter).statusBarsPadding().padding(top = 60.dp))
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
    vignette: Float,
    cropping: Boolean,
    instant: Boolean,
    aligning: Boolean,
    touch: CropTouch,
    onCropStart: () -> Unit,
    onTouch: (CropTouch) -> Unit,
    onCrop: (CropRectNorm) -> Unit,
    markup: MarkupState,
    drawing: Boolean,
    onMarkup: (List<MarkupItem>) -> Unit
) {
    val density = LocalDensity.current
    BoxWithConstraints(area.padding(horizontal = 8.dp, vertical = 4.dp)) {
        val viewW = constraints.maxWidth.toFloat()
        val viewH = constraints.maxHeight.toFloat()
        val full = VideoGeometry.oriented(source.size, edits)
        val ratio = full.width.toFloat() / full.height
        val view = rememberPictureView(
            PictureView(edits.crop, if (cropping) with(density) { CROP_MARGIN.toPx() } else 0f), touch, edits.turns to edits.mirrored
        )
        val place = VideoGeometry.placement(
            source.size, edits.copy(crop = view.part),
            (viewW - 2 * view.margin).coerceAtLeast(1f), (viewH - 2 * view.margin).coerceAtLeast(1f), whole = false
        )
        val picture = view.rect(viewW, viewH, ratio)
        val visible = if (cropping) picture else edits.crop.inside(picture)

        val degrees by animateFloatAsState(place.degrees, if (instant) snap() else editorSpring(), label = "degrees")
        val turn by animateFloatAsState(place.turnDegrees, editorSpring(), label = "turn")
        val mirror by animateFloatAsState(place.mirror, editorSpring(), label = "mirror")
        // How much of a quarter turn is still to go. The video starts from the size it just had.
        val left = place.turnDegrees - turn
        val turned = (abs(left) / 90f).coerceIn(0f, 1f)
        val before = if (visible.width > 1f && visible.height > 1f) min(viewW / visible.height, viewH / visible.width) else 1f
        val settle = 1f + (before - 1f) * turned
        val away = Math.toRadians(-left.toDouble())
        val shiftX = ((place.shiftX * cos(away) - place.shiftY * sin(away)) * settle).toFloat()
        val shiftY = ((place.shiftX * sin(away) + place.shiftY * cos(away)) * settle).toFloat()
        val width = visible.width + (visible.height * before - visible.width) * turned
        val height = visible.height + (visible.width * before - visible.height) * turned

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
                .pointerInput(cropping, drawing, preview) {
                    if (cropping || drawing) return@pointerInput
                    awaitEachGesture {
                        awaitFirstDown()
                        if (waitForUpOrCancellation() != null) preview?.toggle()
                    }
                }
                .drawWithContent {
                    if (cropping) this@drawWithContent.drawContent()
                    else {
                        val x = (size.width - width) / 2f
                        val y = (size.height - height) / 2f
                        clipRect(x, y, x + width, y + height) { this@drawWithContent.drawContent() }
                    }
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
                    val zoom = place.scale * settle * source.size.width / base.width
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

        if (turned < 0.02f && visible.width > 1f) {
            val shade = remember(vignette, full, edits.crop) {
                vignetteLayer(
                    vignette, ((edits.crop.right - edits.crop.left) * full.width).roundToInt(), ((edits.crop.bottom - edits.crop.top) * full.height).roundToInt()
                )?.asImageBitmap()
            }
            if (shade != null) Canvas(Modifier.fillMaxSize()) {
                val area = edits.crop.inside(picture)
                drawImage(
                    shade, dstOffset = IntOffset(area.left.roundToInt(), area.top.roundToInt()),
                    dstSize = IntSize(area.width.roundToInt(), area.height.roundToInt())
                )
            }
            if (edits.markup.isNotEmpty() || drawing) MarkupLayer(
                edits.markup, markup, picture, visible, zoom = 1f, blurred = null, editable = drawing, onCommit = onMarkup
            )
        }
        if (cropping && viewW > 40f && viewH > 40f) CropOverlay(
            picture = picture, crop = edits.crop, imageWidth = full.width, imageHeight = full.height,
            aspect = edits.aspect, landscape = edits.landscape, aligning = aligning,
            onStart = onCropStart, onTouch = onTouch, onCrop = onCrop
        )
        AnimatedVisibility(
            preview?.playing != true && !cropping && !instant && !drawing,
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
    positionMs: () -> Long,
    onChange: (VideoEdits) -> Unit
) {
    var splitHelp by remember(edits) { mutableStateOf(false) }
    // Changes only when the playhead enters another part, not on every frame.
    val here by remember(edits) { derivedStateOf { edits.partAt(positionMs()) } }
    val part = here
    Row(Modifier.fillMaxWidth().padding(horizontal = 14.dp)) {
        val slot = Modifier.weight(1f)
        ActionTile("Split", Icons.Rounded.ContentCut, slot, description = "Split here") {
            val at = positionMs()
            if (edits.canSplitAt(at)) onChange(edits.splitAt(at)) else splitHelp = true
        }
        if (part != null && !part.kept) {
            ActionTile("Bring back", Icons.Rounded.RestoreFromTrash, slot, active = true, description = "Bring this part back") { onChange(edits.withPart(part, true)) }
        } else {
            ActionTile(
                "Remove part", Icons.Rounded.DeleteOutline, slot, enabled = part != null && edits.parts.count { it.kept } > 1,
                description = "Remove this part"
            ) { if (part != null) onChange(edits.withPart(part, false)) }
        }
        ActionTile(
            "Whole video", Icons.Rounded.Refresh, slot, enabled = edits.isTrimmed(source.durationMs) || edits.splits.isNotEmpty(),
            description = "Use the whole video"
        ) { onChange(edits.copy(startMs = 0L, endMs = source.durationMs, splits = emptyList(), removed = emptySet())) }
    }
    Text("Speed", color = EditorMuted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.fillMaxWidth().padding(start = 18.dp, top = 2.dp))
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
    Text(
        when {
            splitHelp -> "First slide the white line to where you want to cut."
            edits.hasSpeed -> "Plays for ${formatClipTime(edits.outputMs)} after the speed change"
            edits.isTrimmed(source.durationMs) -> "Keeps ${formatClipTime(edits.clipMs)} of ${formatClipTime(source.durationMs)}"
            edits.splits.isNotEmpty() -> "Tap a part in the strip, then remove it."
            else -> "Drag the ends to trim. Split to cut out a piece."
        },
        color = if (splitHelp) EditorAccent else EditorMuted, fontSize = 12.sp, lineHeight = 16.sp, textAlign = TextAlign.Center,
        modifier = Modifier.fillMaxWidth().padding(horizontal = 18.dp, vertical = 6.dp)
    )
}

@Composable
private fun SoundPage(
    source: VideoSource,
    edits: VideoEdits,
    checkpoint: () -> Unit,
    onEdit: (VideoEdits) -> Unit,
    onChange: (VideoEdits) -> Unit,
    onPick: () -> Unit
) {
    @Composable
    fun level(label: String, value: Float, reset: Float, set: (Float) -> VideoEdits) {
        Row(Modifier.fillMaxWidth().padding(start = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            val muted = value <= 0.005f
            EditorAction(
                if (muted) Icons.AutoMirrored.Rounded.VolumeOff else Icons.AutoMirrored.Rounded.VolumeUp,
                if (muted) "Turn ${label.lowercase()} sound on" else "Mute ${label.lowercase()}", tint = if (muted) EditorAccent else null
            ) { onChange(set(if (muted) reset else 0f)) }
            ToneSlider(
                label, value, 0f..1f, Modifier.weight(1f), reset = reset, display = { "${plainPercent(it)}%" }, checkpoint = checkpoint
            ) { onEdit(set(it)) }
        }
    }
    if (source.hasAudio) level("Video", edits.volume, 1f) { edits.copy(volume = it) }
    else Text("This video has no sound of its own.", color = EditorMuted, fontSize = 13.sp, modifier = Modifier.padding(8.dp))
    val music = edits.music
    if (music == null) {
        EditorPrimaryButton("Add music", Modifier.fillMaxWidth().padding(horizontal = 18.dp, vertical = 4.dp), Icons.Rounded.MusicNote, onClick = onPick)
        Text(
            "Pick a song or recording from this phone. It repeats until the video ends.", color = EditorMuted, fontSize = 12.sp,
            lineHeight = 16.sp, textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth().padding(horizontal = 18.dp)
        )
    } else {
        level("Music", edits.musicVolume, 0.7f) { edits.copy(musicVolume = it) }
        val shape = RoundedCornerShape(18.dp)
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 14.dp).clip(shape).background(EditorCardBg).border(1.dp, EditorHairline, shape)
                .padding(start = 14.dp, top = 4.dp, bottom = 4.dp, end = 4.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Icon(Icons.Rounded.MusicNote, null, tint = EditorAccent, modifier = Modifier.size(20.dp))
            Column(Modifier.weight(1f)) {
                Text(music.name, color = Color.White, fontSize = 14.sp, fontWeight = FontWeight.SemiBold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(
                    formatClipTime(music.durationMs) + if (music.durationMs < edits.outputMs) " · repeats" else "",
                    color = EditorMuted, fontSize = 12.sp
                )
            }
            EditorAction(Icons.Rounded.SwapHoriz, "Choose other music", onClick = onPick)
            EditorAction(Icons.Rounded.Close, "Remove music") { onChange(edits.copy(music = null)) }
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

