package com.luminagallery.drive.ui.screens.editor

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path as AndroidPath
import android.graphics.RectF
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Canvas as ComposeCanvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Redo
import androidx.compose.material.icons.automirrored.rounded.Undo
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.data.repository.ai.AiCreativeBitmapRenderer
import com.luminagallery.drive.data.repository.ai.DepthSubjectEngine
import com.luminagallery.drive.data.repository.ai.GlassPoint
import com.luminagallery.drive.data.repository.ai.GlassSelection
import com.luminagallery.drive.data.repository.ai.ReflectionField
import com.luminagallery.drive.ui.components.LuminaDialogActionRow
import com.luminagallery.drive.ui.components.LuminaHyperModalDialog
import com.luminagallery.drive.ui.components.LuminaSnackbarHost
import com.luminagallery.drive.ui.components.SecureWindowEffect
import com.luminagallery.drive.ui.components.findActivity
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

private enum class EditorTab(val label: String, val icon: ImageVector) {
    ADJUST("Adjust", Icons.Rounded.Tune),
    CROP("Crop", Icons.Rounded.Crop),
    FILTERS("Looks", Icons.Rounded.Palette),
    RETOUCH("Retouch", Icons.Rounded.Healing),
    MARKUP("Markup", Icons.Rounded.Draw)
}

private enum class AdjustSubCategory(val label: String) {
    LIGHT("Light"),
    COLOR("Color"),
    HSL("HSL"),
    CURVE("Curve"),
    GRADE("Grade"),
    DETAIL("Detail")
}

private enum class LightTool(
    val label: String,
    val icon: ImageVector,
    val range: ClosedFloatingPointRange<Float>,
    val step: Float
) {
    EXPOSURE("Exposure", Icons.Rounded.Exposure, -2f..2f, 0.05f),
    CONTRAST("Contrast", Icons.Rounded.Contrast, -1f..1f, 0.01f),
    HIGHLIGHTS("Highlights", Icons.Rounded.Brightness7, -1f..1f, 0.01f),
    SHADOWS("Shadows", Icons.Rounded.Brightness4, -1f..1f, 0.01f),
    WHITES("Whites", Icons.Rounded.BrightnessHigh, -1f..1f, 0.01f),
    BLACKS("Blacks", Icons.Rounded.Brightness2, -1f..1f, 0.01f)
}

private enum class ColorTool(val label: String, val icon: ImageVector) {
    TEMP("Temp", Icons.Rounded.WbSunny),
    TINT("Tint", Icons.Rounded.Tonality),
    VIBRANCE("Vibrance", Icons.Rounded.AutoFixHigh),
    SATURATION("Saturation", Icons.Rounded.Palette)
}

private enum class DetailTool(
    val label: String,
    val icon: ImageVector,
    val range: ClosedFloatingPointRange<Float>
) {
    CLARITY("Clarity", Icons.Rounded.Details, -1f..1f),
    SHARPEN("Sharpen", Icons.Rounded.CenterFocusStrong, 0f..1f),
    DEHAZE("Dehaze", Icons.Rounded.WbCloudy, -1f..1f),
    VIGNETTE("Vignette", Icons.Rounded.Vignette, -1f..1f),
    GRAIN("Grain", Icons.Rounded.Grain, 0f..1f),
    FADE("Fade", Icons.Rounded.Gradient, 0f..1f)
}

private enum class GeometryTool(
    val label: String,
    val range: ClosedFloatingPointRange<Float>,
    val step: Float
) {
    STRAIGHTEN("Straighten", -45f..45f, 0.1f),
    PERSPECTIVE_V("Vertical", -30f..30f, 0.2f),
    PERSPECTIVE_H("Horizontal", -30f..30f, 0.2f)
}

private enum class RetouchTool(val title: String, val icon: ImageVector, val mode: RetouchMode? = null) {
    GLASS("Reflections", Icons.Rounded.AutoAwesome),
    SPOT("Heal", Icons.Rounded.Healing, RetouchMode.HEAL),
    GLARE("Glare", Icons.Rounded.WbSunny, RetouchMode.GLARE),
    BLUR("Blur", Icons.Rounded.BlurOn),
    POP("Color pop", Icons.Rounded.Palette)
}

private enum class MarkupTool(val label: String, val icon: ImageVector) {
    PEN("Pen", Icons.Rounded.Draw),
    HIGHLIGHTER("Marker", Icons.Rounded.Brush),
    MOSAIC("Mosaic", Icons.Rounded.BlurOn),
    TEXT("Text", Icons.Rounded.TextFields)
}

private data class MarkupStroke(
    val tool: MarkupTool,
    val colorArgb: Int,
    val widthNorm: Float,
    val points: List<Offset>
)

private data class MarkupTextOverlay(
    val id: Long,
    val text: String,
    val colorArgb: Int,
    val normX: Float,
    val normY: Float
)

private data class EditorSnapshot(
    val rotationDeg: Int = 0,
    val straightenDeg: Float = 0f,
    val perspectiveV: Float = 0f,
    val perspectiveH: Float = 0f,
    val flipH: Boolean = false,
    val flipV: Boolean = false,
    val crop: CropRectNorm = CropRectNorm(),
    val activeAspect: CropAspect = CropAspect.FREE,
    val aspectLandscape: Boolean = false,
    val activeLookId: String = "original",
    val lookStrength: Float = 1f,
    val recipe: PhotoEditRecipe = PhotoEditRecipe(),
    val local: LocalEdits = LocalEdits(),
    val strokes: List<MarkupStroke> = emptyList(),
    val texts: List<MarkupTextOverlay> = emptyList(),
    val portraitBlur: Float = 0f,
    val portraitColorPop: Float = 0f,
    val portraitFocusX: Float = 0.5f,
    val portraitFocusY: Float = 0.45f
)

@OptIn(ExperimentalFoundationApi::class)
@Composable
fun PhotoEditorScreen(
    itemId: String,
    sourceUri: String,
    displayName: String,
    isLocal: Boolean,
    onSavedAndClose: (String) -> Unit,
    onDismiss: () -> Unit,
    isLocked: Boolean = false
) {
    val context = LocalContext.current
    val view = LocalView.current
    val density = LocalDensity.current
    val container = LocalAppContainer.current
    val haptic = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }

    val lockedAlbumIds by container.galleryExtrasRepository.lockedAlbumIdsFlow
        .collectAsStateWithLifecycle(initialValue = container.galleryExtrasRepository.latestLockedAlbumIds)
    var itemInLockedAlbum by remember(itemId) { mutableStateOf(false) }
    LaunchedEffect(itemId, lockedAlbumIds, isLocal) {
        if (lockedAlbumIds.isEmpty()) {
            itemInLockedAlbum = false
            return@LaunchedEffect
        }
        itemInLockedAlbum = withContext(Dispatchers.IO) {
            val expandedLocked = container.galleryRepository.expandBlockedFolderIds(lockedAlbumIds)
            if (isLocal) {
                val media = container.localMediaRepository.getCachedAllMedia().firstOrNull { it.id == itemId }
                media?.parentId != null && media.parentId in expandedLocked
            } else {
                val item = container.galleryRepository.getItemById(itemId)
                item?.parentId != null && item.parentId in expandedLocked
            }
        }
    }
    val shouldSecureWindow = isLocked || itemInLockedAlbum || sourceUri.startsWith("file://")
    SecureWindowEffect(enabled = shouldSecureWindow)

    DisposableEffect(view) {
        val window = context.findActivity()?.window
        val controller = window?.let { WindowCompat.getInsetsController(it, view) }
        val prevLightStatus = controller?.isAppearanceLightStatusBars
        val prevLightNav = controller?.isAppearanceLightNavigationBars
        controller?.isAppearanceLightStatusBars = false
        controller?.isAppearanceLightNavigationBars = false
        onDispose {
            if (prevLightStatus != null) controller.isAppearanceLightStatusBars = prevLightStatus
            if (prevLightNav != null) controller.isAppearanceLightNavigationBars = prevLightNav
        }
    }

    val copiedRecipeJson by container.preferencesManager.copiedEditorRecipeJsonFlow
        .collectAsStateWithLifecycle(initialValue = "")
    val customPresetsJson by container.preferencesManager.customEditorPresetsJsonFlow
        .collectAsStateWithLifecycle(initialValue = "")

    val customPresets = remember(customPresetsJson) { decodeCustomPresetsJson(customPresetsJson) }
    val allLooks = remember(customPresets) {
        val customLooks = customPresets.map {
            LookPreset(id = it.id, label = it.name, category = "Saved", recipe = it.recipe, isCustom = true)
        }
        listOf(BUILT_IN_LOOKS.first()) + customLooks + BUILT_IN_LOOKS.drop(1)
    }

    var sourceBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var cachedDriveSourceFile by remember { mutableStateOf<File?>(null) }
    var loadError by remember { mutableStateOf<String?>(null) }
    var isSaving by remember { mutableStateOf(false) }
    var isComparingOriginal by remember { mutableStateOf(false) }
    var isSplitComparing by remember { mutableStateOf(false) }
    var showHistogram by remember { mutableStateOf(true) }
    var showClippingOverlay by remember { mutableStateOf(false) }
    var showOverflowMenu by remember { mutableStateOf(false) }
    var showDiscardDialog by remember { mutableStateOf(false) }
    var showSavePresetDialog by remember { mutableStateOf(false) }
    var presetPendingDelete by remember { mutableStateOf<SavedCustomPreset?>(null) }

    var activeTab by remember { mutableStateOf(EditorTab.ADJUST) }
    var adjustSubCategory by remember { mutableStateOf(AdjustSubCategory.LIGHT) }
    var activeLightTool by remember { mutableStateOf(LightTool.EXPOSURE) }
    var activeColorTool by remember { mutableStateOf(ColorTool.TEMP) }
    var activeDetailTool by remember { mutableStateOf(DetailTool.CLARITY) }
    var activeGeometryTool by remember { mutableStateOf(GeometryTool.STRAIGHTEN) }
    var isGeometryDialDragging by remember { mutableStateOf(false) }

    var activeAspect by remember { mutableStateOf(CropAspect.FREE) }
    var aspectLandscape by remember { mutableStateOf(false) }
    var activeLookId by remember { mutableStateOf("original") }
    var lookStrength by remember { mutableFloatStateOf(1f) }

    // Transform state
    var rotationDeg by remember { mutableIntStateOf(0) }
    var straightenDeg by remember { mutableFloatStateOf(0f) }
    var perspectiveV by remember { mutableFloatStateOf(0f) }
    var perspectiveH by remember { mutableFloatStateOf(0f) }
    var flipH by remember { mutableStateOf(false) }
    var flipV by remember { mutableStateOf(false) }
    var crop by remember { mutableStateOf(CropRectNorm()) }

    // Full Lightroom-grade non-destructive color-science recipe
    var editRecipe by remember { mutableStateOf(PhotoEditRecipe()) }

    // Interactive Darkroom Canvas Zoom & Pan state
    var canvasScale by remember { mutableFloatStateOf(1f) }
    var canvasOffset by remember { mutableStateOf(Offset.Zero) }

    // Markup studio state
    var activeMarkupTool by remember { mutableStateOf(MarkupTool.PEN) }
    var markupColor by remember { mutableStateOf(Color.White) }
    var markupBrushNorm by remember { mutableFloatStateOf(0.015f) }
    var markupStrokes by remember { mutableStateOf<List<MarkupStroke>>(emptyList()) }
    var activeStrokePoints by remember { mutableStateOf<List<Offset>>(emptyList()) }
    var markupTexts by remember { mutableStateOf<List<MarkupTextOverlay>>(emptyList()) }
    var showAddTextDialog by remember { mutableStateOf(false) }

    // Retouch & Depth Portrait AI state
    var portraitBlur by remember { mutableFloatStateOf(0f) }
    var portraitColorPop by remember { mutableFloatStateOf(0f) }
    var portraitFocusX by remember { mutableFloatStateOf(0.5f) }
    var portraitFocusY by remember { mutableFloatStateOf(0.45f) }
    var localEdits by remember { mutableStateOf(LocalEdits()) }
    var retouchTool by remember { mutableStateOf(RetouchTool.SPOT) }
    var spotSize by remember { mutableFloatStateOf(.035f) }
    var glareSize by remember { mutableFloatStateOf(.16f) }
    var spotStrength by remember { mutableFloatStateOf(1f) }
    var glareStrength by remember { mutableFloatStateOf(.70f) }
    val useGlass = activeTab == EditorTab.RETOUCH && retouchTool == RetouchTool.GLASS
    val useDepth = activeTab == EditorTab.RETOUCH && (retouchTool == RetouchTool.BLUR || retouchTool == RetouchTool.POP)
    var reflection by remember(sourceBitmap) { mutableStateOf<ReflectionField?>(null) }
    var glassMode by remember(useGlass) { mutableStateOf(GlassMode.VIEW) }
    var glassSize by remember { mutableFloatStateOf(.12f) }
    val hasGlass = localEdits.glass.amount > 0f
    val hasDepth = portraitBlur > 0f || portraitColorPop > 0f
    val depthAvailable = remember { container.smartRecognitionManager.isDepthPortraitAiAvailable }

    // Reset zoom cleanly when entering Crop, Markup, or Compare mode
    LaunchedEffect(activeTab, isSplitComparing) {
        if (activeTab == EditorTab.CROP || activeTab == EditorTab.MARKUP || isSplitComparing) {
            canvasScale = 1f
            canvasOffset = Offset.Zero
        }
    }

    val activeLook = remember(allLooks, activeLookId) {
        allLooks.firstOrNull { it.id == activeLookId } ?: BUILT_IN_LOOKS.first()
    }
    val effectiveRecipe = remember(editRecipe, activeLook, lookStrength) {
        val s = if (activeLook.id == "original") 0f else lookStrength
        editRecipe.combineWithLook(activeLook.recipe, s)
    }

    // Undo / Redo history stack (up to 40 snapshots)
    var undoStack by remember { mutableStateOf<List<EditorSnapshot>>(emptyList()) }
    var redoStack by remember { mutableStateOf<List<EditorSnapshot>>(emptyList()) }

    fun captureSnapshot(): EditorSnapshot = EditorSnapshot(
        rotationDeg = rotationDeg,
        straightenDeg = straightenDeg,
        perspectiveV = perspectiveV,
        perspectiveH = perspectiveH,
        flipH = flipH,
        flipV = flipV,
        crop = crop,
        activeAspect = activeAspect,
        aspectLandscape = aspectLandscape,
        activeLookId = activeLookId,
        lookStrength = lookStrength,
        recipe = editRecipe,
        local = localEdits,
        strokes = markupStrokes,
        texts = markupTexts,
        portraitBlur = portraitBlur,
        portraitColorPop = portraitColorPop,
        portraitFocusX = portraitFocusX,
        portraitFocusY = portraitFocusY
    )

    fun restoreSnapshot(snap: EditorSnapshot) {
        rotationDeg = snap.rotationDeg
        straightenDeg = snap.straightenDeg
        perspectiveV = snap.perspectiveV
        perspectiveH = snap.perspectiveH
        flipH = snap.flipH
        flipV = snap.flipV
        crop = snap.crop
        activeAspect = snap.activeAspect
        aspectLandscape = snap.aspectLandscape
        activeLookId = snap.activeLookId
        lookStrength = snap.lookStrength
        editRecipe = snap.recipe
        localEdits = snap.local
        markupStrokes = snap.strokes
        markupTexts = snap.texts
        portraitBlur = snap.portraitBlur
        portraitColorPop = snap.portraitColorPop
        portraitFocusX = snap.portraitFocusX
        portraitFocusY = snap.portraitFocusY
    }

    fun pushUndoCheckpoint() {
        val snap = captureSnapshot()
        if (undoStack.lastOrNull() != snap) {
            undoStack = (undoStack + snap).takeLast(40)
            redoStack = emptyList()
        }
    }

    fun performUndo() {
        val prev = undoStack.lastOrNull() ?: return
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        redoStack = (redoStack + captureSnapshot()).takeLast(40)
        undoStack = undoStack.dropLast(1)
        restoreSnapshot(prev)
    }

    fun performRedo() {
        val next = redoStack.lastOrNull() ?: return
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        undoStack = (undoStack + captureSnapshot()).takeLast(40)
        redoStack = redoStack.dropLast(1)
        restoreSnapshot(next)
    }

    val isCropped = crop.isCropped
    val adjusted = !editRecipe.isNeutral || localEdits.shadows != 0f || localEdits.highlights != 0f
    val cropped = rotationDeg != 0 || abs(straightenDeg) >= 0.05f ||
        abs(perspectiveV) >= 0.05f || abs(perspectiveH) >= 0.05f || flipH || flipV || isCropped
    val filtered = activeLook.id != "original" && lookStrength > 0.005f
    val retouched = localEdits.spots.isNotEmpty() || hasDepth || hasGlass
    val marked = markupStrokes.isNotEmpty() || markupTexts.isNotEmpty()
    val hasAnyEdits = adjusted || cropped || filtered || retouched || marked

    fun requestClose() {
        if (isSaving) return
        if (hasAnyEdits) showDiscardDialog = true else onDismiss()
    }

    BackHandler {
        when {
            isSplitComparing -> isSplitComparing = false
            useGlass && !isSaving -> retouchTool = RetouchTool.SPOT
            else -> requestClose()
        }
    }

    // Load preview bitmap once (2200px preview; full-res re-decoded on Save)
    LaunchedEffect(itemId, sourceUri, isLocal) {
        withContext(Dispatchers.IO) {
            runCatching {
                val offlinePath = container.offlineMediaManager.getOfflineFilePath(itemId)
                when {
                    !offlinePath.isNullOrBlank() && File(offlinePath).exists() -> {
                        decodeEditorBitmap(File(offlinePath), maxPx = 2200)
                    }
                    isLocal && sourceUri.isNotBlank() -> {
                        decodeEditorBitmap(context, Uri.parse(sourceUri), maxPx = 2200)
                    }
                    else -> {
                        val tmp = File(context.cacheDir, "edit_src_${itemId.hashCode()}_${System.currentTimeMillis()}.jpg")
                        container.driveApiService.downloadFile(itemId).use { body ->
                            tmp.outputStream().use { out -> body.byteStream().copyTo(out) }
                        }
                        cachedDriveSourceFile = tmp
                        decodeEditorBitmap(tmp, maxPx = 2200)
                    }
                }
            }.onSuccess { bmp ->
                if (bmp != null) sourceBitmap = bmp else loadError = "Unable to decode photo"
            }.onFailure { err ->
                loadError = err.localizedMessage ?: "Failed to load photo"
            }
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            cachedDriveSourceFile?.let { runCatching { it.delete() } }
            cachedDriveSourceFile = null
        }
    }

    val base = sourceBitmap
    val transformedBitmap = key(base, rotationDeg, flipH, flipV) {
        if (base == null || (rotationDeg == 0 && !flipH && !flipV)) base
        else produceState<Bitmap?>(null) {
            val rotation = rotationDeg
            val h = flipH
            val v = flipV
            value = withContext(Dispatchers.Default) { applyRotateFlip(base, rotation, h, v) }
        }.value
    }

    val filterPreviewThumb = produceState<Bitmap?>(null, base) {
        value = withContext(Dispatchers.Default) { base?.limitEditorSize(128) }
    }.value

    // Real engine-rendered thumbnails for every curated & custom Look preset
    val lookThumbnails by produceState<Map<String, Bitmap>>(emptyMap(), filterPreviewThumb, allLooks) {
        val thumb = filterPreviewThumb
        if (thumb == null) {
            value = emptyMap()
            return@produceState
        }
        value = withContext(Dispatchers.Default) {
            buildMap {
                for (preset in allLooks) {
                    if (preset.id == "original" || preset.recipe.isNeutral) {
                        put(preset.id, thumb)
                    } else {
                        val (rendered, _) = PhotoColorEngine.renderBitmap(thumb, preset.recipe)
                        put(preset.id, rendered)
                    }
                }
            }
        }
    }

    val automatic = produceState<PhotoEditRecipe?>(null, base) {
        value = withContext(Dispatchers.Default) {
            val small = base?.limitEditorSize(192) ?: return@withContext null
            try {
                val px = IntArray(small.width * small.height)
                small.getPixels(px, 0, small.width, 0, 0, small.width, small.height)
                suggestProAutoTone(px)
            } finally {
                if (small !== base) small.recycle()
            }
        }
    }.value

    // Depth Portrait AI map
    var portraitDepthMap by remember(transformedBitmap) { mutableStateOf<DepthSubjectEngine.DepthMap?>(null) }
    var depthFailed by remember(transformedBitmap) { mutableStateOf(false) }
    val needsDepth = depthAvailable && (useDepth || hasDepth)
    LaunchedEffect(transformedBitmap, needsDepth) {
        if (transformedBitmap != null && needsDepth && portraitDepthMap == null) {
            depthFailed = false
            portraitDepthMap = container.smartRecognitionManager.computeDepthMapForEditor(transformedBitmap)
            depthFailed = portraitDepthMap == null
        }
    }

    var orientedField by remember(reflection, rotationDeg, flipH, flipV) { mutableStateOf<ReflectionField?>(null) }
    LaunchedEffect(reflection, rotationDeg, flipH, flipV) {
        val prediction = reflection ?: return@LaunchedEffect
        val rotation = rotationDeg
        val horizontal = flipH
        val vertical = flipV
        orientedField = withContext(Dispatchers.Default) { prediction.oriented(rotation, horizontal, vertical) }
    }
    val working = localPreview(transformedBitmap, localEdits, orientedField)
    val depth = portraitDepthMap
    var portraitPreview by remember(transformedBitmap) { mutableStateOf<Bitmap?>(null) }
    LaunchedEffect(working, depth, portraitBlur, portraitColorPop, portraitFocusX, portraitFocusY) {
        if (working == null || depth == null || !hasDepth) {
            portraitPreview = null
        } else {
            val x = portraitFocusX
            val y = portraitFocusY
            val blur = portraitBlur
            val pop = portraitColorPop
            kotlinx.coroutines.delay(45)
            portraitPreview = withContext(Dispatchers.Default) {
                val small = working.limitEditorSize(1080)
                try {
                    AiCreativeBitmapRenderer.renderDepthPortraitEffect(small, depth, x, y, blur, pop)
                } finally {
                    if (small !== working) small.recycle()
                }
            }
        }
    }

    val preGradeBitmap = if (hasDepth) portraitPreview ?: working ?: transformedBitmap else working ?: transformedBitmap
    val (gradedBitmap, liveHistogram) = gradedPreview(
        source = preGradeBitmap,
        recipe = if (isComparingOriginal) PhotoEditRecipe() else effectiveRecipe,
        showClipping = showClippingOverlay && !isComparingOriginal && !isSplitComparing
    )

    // Precomputed pixelated mosaic preview bitmap for Markup
    val hasMosaicStrokes = activeMarkupTool == MarkupTool.MOSAIC ||
        markupStrokes.any { it.tool == MarkupTool.MOSAIC }
    val mosaicPreviewBitmap = remember(transformedBitmap, hasMosaicStrokes) {
        val bmp = transformedBitmap ?: return@remember null
        if (!hasMosaicStrokes) return@remember null
        val blockScale = (min(bmp.width, bmp.height) / 36).coerceIn(10, 48)
        val tinyW = (bmp.width / blockScale).coerceAtLeast(4)
        val tinyH = (bmp.height / blockScale).coerceAtLeast(4)
        Bitmap.createScaledBitmap(bmp, tinyW, tinyH, true)
    }

    fun applyAspectRatio(aspect: CropAspect, landscape: Boolean = aspectLandscape) {
        activeAspect = aspect
        aspectLandscape = landscape
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        val bmp = transformedBitmap ?: return
        val imgRatio = bmp.width.toFloat() / bmp.height.toFloat().coerceAtLeast(1f)
        val targetRatio = aspect.effectiveRatio(imgRatio, landscape) ?: return
        val normRatio = targetRatio / imgRatio
        crop = if (normRatio >= 1f) {
            val h = (1f / normRatio).coerceIn(0.15f, 1f)
            val top = (1f - h) / 2f
            CropRectNorm(0f, top, 1f, 1f - top)
        } else {
            val w = normRatio.coerceIn(0.15f, 1f)
            val left = (1f - w) / 2f
            CropRectNorm(left, 0f, 1f - left, 1f)
        }
    }

    fun remapTouchPoints(transform: (Float, Float) -> Pair<Float, Float>) {
        val selection = localEdits.glass
        localEdits = localEdits.copy(glass = selection.copy(strokes = selection.strokes.map { stroke ->
            stroke.copy(points = stroke.points.map { point ->
                val (x, y) = transform(point.x, point.y)
                GlassPoint(x, y)
            })
        }))
        localEdits = localEdits.copy(spots = localEdits.spots.map {
            val (x, y) = transform(it.x, it.y)
            it.copy(x = x, y = y)
        })
        val (x, y) = transform(portraitFocusX, portraitFocusY)
        portraitFocusX = x
        portraitFocusY = y
    }

    fun rotateViewCw90() {
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        val oldH = flipH
        flipH = flipV
        flipV = oldH
        rotationDeg = (rotationDeg + 90) % 360
        aspectLandscape = !aspectLandscape
        remapTouchPoints { x, y -> (1f - y) to x }
        crop = CropRectNorm(
            left = (1f - crop.bottom).coerceIn(0f, 1f),
            top = crop.left.coerceIn(0f, 1f),
            right = (1f - crop.top).coerceIn(0f, 1f),
            bottom = crop.right.coerceIn(0f, 1f)
        )
        markupStrokes = markupStrokes.map { s -> s.copy(points = s.points.map { p -> Offset(1f - p.y, p.x) }) }
        markupTexts = markupTexts.map { t -> t.copy(normX = 1f - t.normY, normY = t.normX) }
    }

    fun rotateViewCcw90() {
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        val oldH = flipH
        flipH = flipV
        flipV = oldH
        rotationDeg = (rotationDeg + 270) % 360
        aspectLandscape = !aspectLandscape
        remapTouchPoints { x, y -> y to (1f - x) }
        crop = CropRectNorm(
            left = crop.top.coerceIn(0f, 1f),
            top = (1f - crop.right).coerceIn(0f, 1f),
            right = crop.bottom.coerceIn(0f, 1f),
            bottom = (1f - crop.left).coerceIn(0f, 1f)
        )
        markupStrokes = markupStrokes.map { s -> s.copy(points = s.points.map { p -> Offset(p.y, 1f - p.x) }) }
        markupTexts = markupTexts.map { t -> t.copy(normX = t.normY, normY = 1f - t.normX) }
    }

    fun toggleFlipH() {
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        flipH = !flipH
        straightenDeg = -straightenDeg
        perspectiveH = -perspectiveH
        remapTouchPoints { x, y -> (1f - x) to y }
        crop = crop.copy(
            left = (1f - crop.right).coerceIn(0f, 1f),
            right = (1f - crop.left).coerceIn(0f, 1f)
        )
        markupStrokes = markupStrokes.map { s -> s.copy(points = s.points.map { p -> Offset(1f - p.x, p.y) }) }
        markupTexts = markupTexts.map { t -> t.copy(normX = 1f - t.normX) }
    }

    fun toggleFlipV() {
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        flipV = !flipV
        straightenDeg = -straightenDeg
        perspectiveV = -perspectiveV
        remapTouchPoints { x, y -> x to (1f - y) }
        crop = crop.copy(
            top = (1f - crop.bottom).coerceIn(0f, 1f),
            bottom = (1f - crop.top).coerceIn(0f, 1f)
        )
        markupStrokes = markupStrokes.map { s -> s.copy(points = s.points.map { p -> Offset(p.x, 1f - p.y) }) }
        markupTexts = markupTexts.map { t -> t.copy(normY = 1f - t.normY) }
    }

    fun resetCropOnly() {
        crop = CropRectNorm()
        activeAspect = CropAspect.FREE
        aspectLandscape = false
    }

    fun resetAll() {
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
        restoreSnapshot(EditorSnapshot())
        isSplitComparing = false
        showClippingOverlay = false
    }

    val autoApplied = automatic != null &&
        abs(editRecipe.exposure - automatic.exposure) < 0.01f &&
        abs(editRecipe.contrast - automatic.contrast) < 0.01f &&
        abs(editRecipe.shadows - automatic.shadows) < 0.01f &&
        abs(editRecipe.highlights - automatic.highlights) < 0.01f

    fun enhance() {
        val suggestion = automatic ?: return
        if (autoApplied) return
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
        editRecipe = editRecipe.copy(
            exposure = suggestion.exposure,
            contrast = suggestion.contrast,
            highlights = suggestion.highlights,
            shadows = suggestion.shadows,
            whites = suggestion.whites,
            blacks = suggestion.blacks,
            temperature = suggestion.temperature,
            tint = suggestion.tint,
            vibrance = suggestion.vibrance
        )
    }

    fun lightValue(tool: LightTool): Float = when (tool) {
        LightTool.EXPOSURE -> editRecipe.exposure
        LightTool.CONTRAST -> editRecipe.contrast
        LightTool.HIGHLIGHTS -> editRecipe.highlights
        LightTool.SHADOWS -> editRecipe.shadows
        LightTool.WHITES -> editRecipe.whites
        LightTool.BLACKS -> editRecipe.blacks
    }

    fun setLightValue(tool: LightTool, v: Float) {
        editRecipe = when (tool) {
            LightTool.EXPOSURE -> editRecipe.copy(exposure = v.coerceIn(-2f, 2f))
            LightTool.CONTRAST -> editRecipe.copy(contrast = v.coerceIn(-1f, 1f))
            LightTool.HIGHLIGHTS -> editRecipe.copy(highlights = v.coerceIn(-1f, 1f))
            LightTool.SHADOWS -> editRecipe.copy(shadows = v.coerceIn(-1f, 1f))
            LightTool.WHITES -> editRecipe.copy(whites = v.coerceIn(-1f, 1f))
            LightTool.BLACKS -> editRecipe.copy(blacks = v.coerceIn(-1f, 1f))
        }
    }

    fun colorValue(tool: ColorTool): Float = when (tool) {
        ColorTool.TEMP -> editRecipe.temperature
        ColorTool.TINT -> editRecipe.tint
        ColorTool.VIBRANCE -> editRecipe.vibrance
        ColorTool.SATURATION -> editRecipe.saturation
    }

    fun setColorValue(tool: ColorTool, v: Float) {
        val c = v.coerceIn(-1f, 1f)
        editRecipe = when (tool) {
            ColorTool.TEMP -> editRecipe.copy(temperature = c)
            ColorTool.TINT -> editRecipe.copy(tint = c)
            ColorTool.VIBRANCE -> editRecipe.copy(vibrance = c)
            ColorTool.SATURATION -> editRecipe.copy(saturation = c)
        }
    }

    fun detailValue(tool: DetailTool): Float = when (tool) {
        DetailTool.CLARITY -> editRecipe.clarity
        DetailTool.SHARPEN -> editRecipe.sharpen
        DetailTool.DEHAZE -> editRecipe.dehaze
        DetailTool.VIGNETTE -> editRecipe.vignette
        DetailTool.GRAIN -> editRecipe.grain
        DetailTool.FADE -> editRecipe.fade
    }

    fun setDetailValue(tool: DetailTool, v: Float) {
        editRecipe = when (tool) {
            DetailTool.CLARITY -> editRecipe.copy(clarity = v.coerceIn(-1f, 1f))
            DetailTool.SHARPEN -> editRecipe.copy(sharpen = v.coerceIn(0f, 1f))
            DetailTool.DEHAZE -> editRecipe.copy(dehaze = v.coerceIn(-1f, 1f))
            DetailTool.VIGNETTE -> editRecipe.copy(vignette = v.coerceIn(-1f, 1f))
            DetailTool.GRAIN -> editRecipe.copy(grain = v.coerceIn(0f, 1f))
            DetailTool.FADE -> editRecipe.copy(fade = v.coerceIn(0f, 1f))
        }
    }

    fun saveCopy() {
        if (transformedBitmap == null || isSaving) return
        isSaving = true
        val finalRecipe = effectiveRecipe
        val finalRotation = rotationDeg
        val finalFlipH = flipH
        val finalFlipV = flipV
        val finalStraighten = straightenDeg
        val finalPerspV = perspectiveV
        val finalPerspH = perspectiveH
        val finalStrokes = markupStrokes
        val finalTexts = markupTexts
        val finalCrop = crop
        val finalPortraitBlur = portraitBlur
        val finalPortraitColorPop = portraitColorPop
        val finalFocusX = portraitFocusX
        val finalFocusY = portraitFocusY
        val cachedDepthForExport = portraitDepthMap
        val fallbackPreviewBmp = transformedBitmap
        val finalEdits = localEdits
        val finalField = orientedField
        val driveFile = cachedDriveSourceFile

        scope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val offlinePath = container.offlineMediaManager.getOfflineFilePath(itemId)
                    val offlineFile = offlinePath?.takeIf { it.isNotBlank() }?.let { File(it) }?.takeIf { it.exists() }
                    val parsedLocalUri = if (isLocal && sourceUri.isNotBlank()) Uri.parse(sourceUri) else null
                    val originalExif = readOriginalExifSnapshot(
                        context = context,
                        localUri = parsedLocalUri,
                        file = offlineFile ?: driveFile
                    )

                    val hiResRaw = when {
                        offlineFile != null -> decodeEditorBitmap(offlineFile, maxPx = 6000, mutable = finalEdits.active)
                        parsedLocalUri != null -> decodeEditorBitmap(context, parsedLocalUri, maxPx = 6000, mutable = finalEdits.active)
                        driveFile?.exists() == true -> decodeEditorBitmap(driveFile, maxPx = 6000, mutable = finalEdits.active)
                        else -> null
                    }
                    val hiResTransformed = if (hiResRaw != null) {
                        if (finalRotation == 0 && !finalFlipH && !finalFlipV) {
                            hiResRaw
                        } else {
                            applyRotateFlip(hiResRaw, finalRotation, finalFlipH, finalFlipV).also {
                                if (it !== hiResRaw) hiResRaw.recycle()
                            }
                        }
                    } else null

                    val raw = hiResTransformed ?: fallbackPreviewBmp
                    val retouchBmp = finalEdits.render(raw, owned = hiResTransformed != null, field = finalField)
                    if (raw !== retouchBmp && hiResTransformed != null) raw.recycle()

                    val depthBmp = if (finalPortraitBlur > 0f || finalPortraitColorPop > 0f) {
                        val map = cachedDepthForExport ?: throw IOException("Depth preview is unavailable")
                        AiCreativeBitmapRenderer.renderDepthPortraitEffect(
                            retouchBmp, map, finalFocusX, finalFocusY, finalPortraitBlur, finalPortraitColorPop
                        ).also { if (retouchBmp !== fallbackPreviewBmp) retouchBmp.recycle() }
                    } else retouchBmp

                    val (bmp, _) = PhotoColorEngine.renderBitmap(
                        source = depthBmp,
                        recipe = finalRecipe,
                        owned = depthBmp !== fallbackPreviewBmp,
                        showClippingOverlay = false
                    )
                    if (bmp !== depthBmp && depthBmp !== fallbackPreviewBmp) {
                        depthBmp.recycle()
                    }

                    try {
                        val leftPx = (finalCrop.left * bmp.width).roundToInt().coerceIn(0, bmp.width - 1)
                        val topPx = (finalCrop.top * bmp.height).roundToInt().coerceIn(0, bmp.height - 1)
                        val wPx = ((finalCrop.right - finalCrop.left) * bmp.width).roundToInt().coerceIn(1, bmp.width - leftPx)
                        val hPx = ((finalCrop.bottom - finalCrop.top) * bmp.height).roundToInt().coerceIn(1, bmp.height - topPx)
                        val outBmp = Bitmap.createBitmap(wPx, hPx, Bitmap.Config.ARGB_8888)
                        val fullCanvas = Canvas(outBmp)
                        fullCanvas.translate(-leftPx.toFloat(), -topPx.toFloat())
                        val drawPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

                        val hasGeom = abs(finalStraighten) >= 0.05f ||
                            abs(finalPerspV) >= 0.05f || abs(finalPerspH) >= 0.05f
                        if (hasGeom) {
                            val geom = buildGeometryMatrix(
                                width = bmp.width.toFloat(),
                                height = bmp.height.toFloat(),
                                straightenDeg = finalStraighten,
                                perspectiveV = finalPerspV,
                                perspectiveH = finalPerspH
                            )
                            fullCanvas.drawBitmap(bmp, geom, drawPaint)
                        } else {
                            fullCanvas.drawBitmap(bmp, 0f, 0f, drawPaint)
                        }

                        // Bake Markup strokes & Text overlays
                        if (finalStrokes.isNotEmpty() || finalTexts.isNotEmpty()) {
                            val hasMosaic = finalStrokes.any { it.tool == MarkupTool.MOSAIC }
                            val mosaicBmp = if (hasMosaic) {
                                val blockScale = (min(bmp.width, bmp.height) / 36).coerceIn(12, 80)
                                val tinyW = (wPx / blockScale).coerceAtLeast(1)
                                val tinyH = (hPx / blockScale).coerceAtLeast(1)
                                Bitmap.createScaledBitmap(outBmp, tinyW, tinyH, true)
                            } else null

                            try {
                                val baseMin = min(bmp.width, bmp.height).toFloat()
                                for (stroke in finalStrokes) {
                                    if (stroke.points.isEmpty()) continue
                                    val path = AndroidPath()
                                    val first = stroke.points.first()
                                    path.moveTo(first.x * bmp.width, first.y * bmp.height)
                                    for (pt in stroke.points.drop(1)) {
                                        path.lineTo(pt.x * bmp.width, pt.y * bmp.height)
                                    }
                                    val strokePx = (stroke.widthNorm * baseMin).coerceAtLeast(4f)
                                    if (stroke.tool == MarkupTool.MOSAIC && mosaicBmp != null) {
                                        val mosaicPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                                            style = Paint.Style.STROKE
                                            strokeWidth = strokePx * 2.2f
                                            strokeCap = Paint.Cap.ROUND
                                            strokeJoin = Paint.Join.ROUND
                                            shader = android.graphics.BitmapShader(
                                                mosaicBmp,
                                                android.graphics.Shader.TileMode.CLAMP,
                                                android.graphics.Shader.TileMode.CLAMP
                                            ).apply {
                                                setLocalMatrix(Matrix().apply {
                                                    setScale(wPx.toFloat() / mosaicBmp.width, hPx.toFloat() / mosaicBmp.height)
                                                    postTranslate(leftPx.toFloat(), topPx.toFloat())
                                                })
                                            }
                                        }
                                        fullCanvas.drawPath(path, mosaicPaint)
                                    } else {
                                        val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                                            style = Paint.Style.STROKE
                                            color = stroke.colorArgb
                                            alpha = if (stroke.tool == MarkupTool.HIGHLIGHTER) 115 else 255
                                            strokeWidth = if (stroke.tool == MarkupTool.HIGHLIGHTER) strokePx * 2.1f else strokePx
                                            strokeCap = Paint.Cap.ROUND
                                            strokeJoin = Paint.Join.ROUND
                                        }
                                        fullCanvas.drawPath(path, strokePaint)
                                    }
                                }

                                val pillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                                    color = android.graphics.Color.argb(110, 0, 0, 0)
                                    style = Paint.Style.FILL
                                }
                                for (item in finalTexts) {
                                    val textSizePx = (baseMin * 0.055f).coerceIn(24f, 260f)
                                    val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                                        color = item.colorArgb
                                        textSize = textSizePx
                                        textAlign = Paint.Align.CENTER
                                        isFakeBoldText = true
                                    }
                                    val centerX = item.normX * bmp.width
                                    val centerY = item.normY * bmp.height
                                    val fm = textPaint.fontMetrics
                                    val textW = textPaint.measureText(item.text)
                                    val textH = fm.descent - fm.ascent
                                    val padH = textSizePx * 0.42f
                                    val padV = textSizePx * 0.20f
                                    val cornerR = textSizePx * 0.36f
                                    val pillRect = RectF(
                                        centerX - textW / 2f - padH,
                                        centerY - textH / 2f - padV,
                                        centerX + textW / 2f + padH,
                                        centerY + textH / 2f + padV
                                    )
                                    fullCanvas.drawRoundRect(pillRect, cornerR, cornerR, pillPaint)
                                    val baselineY = centerY - (fm.ascent + fm.descent) / 2f
                                    fullCanvas.drawText(item.text, centerX, baselineY, textPaint)
                                }
                            } finally {
                                if (mosaicBmp !== outBmp) mosaicBmp?.recycle()
                            }
                        }

                        try {
                            val stem = displayName.substringBeforeLast('.').take(70).ifBlank { "photo" }
                            val outName = "${stem}_edited_${System.currentTimeMillis() % 100000}.jpg"
                            saveBitmapToMediaStore(context, outBmp, outName, originalExif)
                            outName
                        } finally {
                            outBmp.recycle()
                        }
                    } finally {
                        if (bmp !== fallbackPreviewBmp) bmp.recycle()
                    }
                }
            }
            isSaving = false
            result.onSuccess { savedName ->
                container.localMediaRepository.notifyPermissionChanged()
                onSavedAndClose("Saved edited copy: $savedName")
            }.onFailure { err ->
                snackbarHostState.showSnackbar(err.localizedMessage ?: "Failed to save edited photo")
            }
        }
    }

    val accentColor = EditorAccent
    val copiedRecipeAvailable = remember(copiedRecipeJson) { decodeRecipeJson(copiedRecipeJson) != null }
    val geomPaint = remember { Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG) }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
    ) {
        BoxWithConstraints(Modifier.fillMaxSize()) {
            val panelLimit = maxHeight * 0.44f
            val iconSave = maxWidth < 350.dp || density.fontScale > 1.25f

            Column(modifier = Modifier.fillMaxSize()) {
                val canSave = hasAnyEdits && transformedBitmap != null && !isSaving &&
                    (!hasDepth || depth != null) && (!hasGlass || orientedField != null)

                // 1. Sleek Top Darkroom Bar
                Row(
                    Modifier
                        .fillMaxWidth()
                        .statusBarsPadding()
                        .padding(horizontal = 4.dp, vertical = 2.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    EditorAction(Icons.Rounded.Close, "Cancel", !isSaving, onClick = ::requestClose)
                    EditorAction(Icons.AutoMirrored.Rounded.Undo, "Undo", undoStack.isNotEmpty(), onClick = ::performUndo)
                    EditorAction(Icons.AutoMirrored.Rounded.Redo, "Redo", redoStack.isNotEmpty(), onClick = ::performRedo)

                    Spacer(Modifier.weight(1f))

                    EditorAction(
                        icon = Icons.Rounded.Equalizer,
                        label = if (showHistogram) "Hide histogram" else "Show histogram",
                        tint = if (showHistogram) accentColor else Color.White.copy(alpha = 0.72f)
                    ) {
                        showHistogram = !showHistogram
                    }

                    // Tap to toggle Split-Screen Compare; Long-press to flash Original
                    Box(
                        modifier = Modifier
                            .size(44.dp)
                            .clip(CircleShape)
                            .combinedClickable(
                                enabled = hasAnyEdits || isSplitComparing,
                                onClick = {
                                    isSplitComparing = !isSplitComparing
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                },
                                onLongClick = {
                                    scope.launch {
                                        isComparingOriginal = true
                                        kotlinx.coroutines.delay(1500)
                                        isComparingOriginal = false
                                    }
                                }
                            ),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Compare,
                            contentDescription = "Split compare or hold for original",
                            tint = when {
                                isSplitComparing || isComparingOriginal -> accentColor
                                hasAnyEdits -> Color.White
                                else -> Color(0xFF626A75)
                            },
                            modifier = Modifier.size(21.dp)
                        )
                    }

                    Box {
                        EditorAction(Icons.Rounded.MoreVert, "More edit actions") {
                            showOverflowMenu = true
                        }
                        DropdownMenu(
                            expanded = showOverflowMenu,
                            onDismissRequest = { showOverflowMenu = false },
                            modifier = Modifier.background(Color(0xFF1A1F27))
                        ) {
                            DropdownMenuItem(
                                text = { Text("Copy edits", color = if (!effectiveRecipe.isNeutral) Color.White else EditorMuted) },
                                leadingIcon = { Icon(Icons.Rounded.ContentCopy, null, tint = accentColor) },
                                enabled = !effectiveRecipe.isNeutral,
                                onClick = {
                                    showOverflowMenu = false
                                    val encoded = encodeRecipeJson(effectiveRecipe)
                                    scope.launch {
                                        container.preferencesManager.setCopiedEditorRecipeJson(encoded)
                                        snackbarHostState.showSnackbar("Edits copied")
                                    }
                                }
                            )
                            DropdownMenuItem(
                                text = { Text("Paste edits", color = if (copiedRecipeAvailable) Color.White else EditorMuted) },
                                leadingIcon = { Icon(Icons.Rounded.ContentPaste, null, tint = accentColor) },
                                enabled = copiedRecipeAvailable,
                                onClick = {
                                    showOverflowMenu = false
                                    val copied = decodeRecipeJson(copiedRecipeJson)
                                    if (copied != null) {
                                        pushUndoCheckpoint()
                                        editRecipe = copied
                                        activeLookId = "original"
                                        lookStrength = 1f
                                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                                        scope.launch { snackbarHostState.showSnackbar("Edits pasted") }
                                    }
                                }
                            )
                            DropdownMenuItem(
                                text = { Text("Save as preset", color = if (!effectiveRecipe.isNeutral) Color.White else EditorMuted) },
                                leadingIcon = { Icon(Icons.Rounded.BookmarkAdd, null, tint = accentColor) },
                                enabled = !effectiveRecipe.isNeutral,
                                onClick = {
                                    showOverflowMenu = false
                                    showSavePresetDialog = true
                                }
                            )
                            DropdownMenuItem(
                                text = {
                                    Text(
                                        if (showClippingOverlay) "Hide clipping warnings" else "Show clipping warnings",
                                        color = Color.White
                                    )
                                },
                                leadingIcon = {
                                    Icon(
                                        Icons.Rounded.WarningAmber,
                                        null,
                                        tint = if (showClippingOverlay) EditorWarmAmber else Color.White.copy(alpha = 0.72f)
                                    )
                                },
                                onClick = {
                                    showOverflowMenu = false
                                    showClippingOverlay = !showClippingOverlay
                                }
                            )
                            HorizontalDivider(color = Color.White.copy(alpha = 0.08f))
                            DropdownMenuItem(
                                text = { Text("Reset all edits", color = if (hasAnyEdits) Color(0xFFFF7A7A) else EditorMuted) },
                                leadingIcon = { Icon(Icons.Rounded.Refresh, null, tint = if (hasAnyEdits) Color(0xFFFF7A7A) else EditorMuted) },
                                enabled = hasAnyEdits,
                                onClick = {
                                    showOverflowMenu = false
                                    resetAll()
                                }
                            )
                        }
                    }

                    Box(
                        Modifier
                            .height(40.dp)
                            .clip(CircleShape)
                            .clickable(enabled = canSave, role = Role.Button, onClick = ::saveCopy)
                            .padding(vertical = 2.dp)
                            .background(if (canSave) accentColor else EditorSurface, CircleShape)
                            .padding(horizontal = 13.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        val ink = if (canSave) EditorSurface else EditorMuted
                        if (iconSave) {
                            Icon(Icons.Rounded.Save, "Save copy", tint = ink, modifier = Modifier.size(19.dp))
                        } else {
                            Text("Save copy", color = ink, maxLines = 1, fontSize = 13.sp, fontWeight = FontWeight.Bold)
                        }
                    }
                }

                // 2. Full-Bleed Darkroom Canvas with Zoom/Pan, Live Histogram & Overlays
                var viewportSize by remember { mutableStateOf(IntSize.Zero) }
                val zoomAllowed = !isComparingOriginal && !isSplitComparing &&
                    (activeTab == EditorTab.ADJUST || activeTab == EditorTab.FILTERS)

                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                        .onSizeChanged { viewportSize = it }
                        .pointerInput(zoomAllowed) {
                            if (!zoomAllowed) return@pointerInput
                            detectTransformGestures { _, pan, zoom, _ ->
                                val nextScale = (canvasScale * zoom).coerceIn(1f, 5f)
                                if (nextScale <= 1.01f) {
                                    canvasScale = 1f
                                    canvasOffset = Offset.Zero
                                } else {
                                    val maxX = viewportSize.width * (nextScale - 1f) * 0.5f
                                    val maxY = viewportSize.height * (nextScale - 1f) * 0.5f
                                    canvasScale = nextScale
                                    canvasOffset = Offset(
                                        (canvasOffset.x + pan.x).coerceIn(-maxX, maxX),
                                        (canvasOffset.y + pan.y).coerceIn(-maxY, maxY)
                                    )
                                }
                            }
                        }
                        .pointerInput(zoomAllowed, hasAnyEdits) {
                            if (!zoomAllowed) return@pointerInput
                            detectTapGestures(
                                onDoubleTap = {
                                    if (canvasScale > 1.05f) {
                                        canvasScale = 1f
                                        canvasOffset = Offset.Zero
                                    } else {
                                        canvasScale = 2.5f
                                        canvasOffset = Offset.Zero
                                    }
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                },
                                onLongPress = {
                                    if (hasAnyEdits && canvasScale <= 1.02f) {
                                        isComparingOriginal = true
                                    }
                                }
                            )
                        }
                        .pointerInput(isComparingOriginal) {
                            if (isComparingOriginal) {
                                awaitEachGesture {
                                    val down = awaitFirstDown(requireUnconsumed = false)
                                    while (down.pressed) {
                                        val ev = awaitPointerEvent()
                                        if (ev.changes.none { it.pressed }) break
                                    }
                                    isComparingOriginal = false
                                }
                            }
                        },
                    contentAlignment = Alignment.Center
                ) {
                    when {
                        loadError != null -> {
                            Text(loadError.orEmpty(), color = Color.White.copy(alpha = 0.75f))
                        }
                        transformedBitmap == null -> {
                            CircularProgressIndicator(color = Color.White, strokeWidth = 2.5.dp)
                        }
                        else -> {
                            val activeBmp = when {
                                isComparingOriginal -> base ?: transformedBitmap
                                else -> gradedBitmap ?: preGradeBitmap ?: transformedBitmap
                            }
                            val imgRect = remember(viewportSize, activeBmp.width, activeBmp.height) {
                                computeFittedRect(viewportSize, activeBmp.width, activeBmp.height)
                            }
                            val liveStraighten = if (isComparingOriginal) 0f else straightenDeg
                            val livePerspV = if (isComparingOriginal) 0f else perspectiveV
                            val livePerspH = if (isComparingOriginal) 0f else perspectiveH
                            val hasPerspective = abs(livePerspV) >= 0.05f || abs(livePerspH) >= 0.05f
                            val liveFillScale = remember(liveStraighten, livePerspV, livePerspH, activeBmp.width, activeBmp.height) {
                                computeCombinedFillScale(
                                    activeBmp.width.toFloat(),
                                    activeBmp.height.toFloat(),
                                    liveStraighten,
                                    livePerspV,
                                    livePerspH
                                )
                            }
                            val textMeasurer = rememberTextMeasurer()

                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .graphicsLayer {
                                        clip = true
                                        scaleX = canvasScale
                                        scaleY = canvasScale
                                        translationX = canvasOffset.x
                                        translationY = canvasOffset.y
                                    }
                            ) {
                                if (imgRect.width > 1f && imgRect.height > 1f) {
                                    Box(
                                        modifier = Modifier
                                            .offset { IntOffset(imgRect.left.roundToInt(), imgRect.top.roundToInt()) }
                                            .size(
                                                width = with(density) { imgRect.width.toDp() },
                                                height = with(density) { imgRect.height.toDp() }
                                            )
                                            .clipToBounds()
                                    ) {
                                        if (!hasPerspective) {
                                            Image(
                                                bitmap = activeBmp.asImageBitmap(),
                                                contentDescription = displayName,
                                                contentScale = ContentScale.FillBounds,
                                                modifier = Modifier
                                                    .fillMaxSize()
                                                    .graphicsLayer {
                                                        rotationZ = liveStraighten
                                                        scaleX = liveFillScale
                                                        scaleY = liveFillScale
                                                    }
                                            )
                                        } else {
                                            ComposeCanvas(Modifier.fillMaxSize()) {
                                                drawIntoCanvas { canvas ->
                                                    val geom = buildGeometryMatrix(
                                                        width = activeBmp.width.toFloat(),
                                                        height = activeBmp.height.toFloat(),
                                                        straightenDeg = liveStraighten,
                                                        perspectiveV = livePerspV,
                                                        perspectiveH = livePerspH
                                                    )
                                                    geom.postScale(
                                                        size.width / activeBmp.width.toFloat().coerceAtLeast(1f),
                                                        size.height / activeBmp.height.toFloat().coerceAtLeast(1f)
                                                    )
                                                    canvas.nativeCanvas.drawBitmap(activeBmp, geom, geomPaint)
                                                }
                                            }
                                        }
                                    }
                                }

                                // Split-screen Compare Overlay
                                if (isSplitComparing && !isComparingOriginal && imgRect.width > 10f && imgRect.height > 10f) {
                                    SplitCompareOverlay(
                                        original = transformedBitmap,
                                        imgRect = imgRect,
                                        straightenDeg = liveStraighten,
                                        perspectiveV = livePerspV,
                                        perspectiveH = livePerspH
                                    )
                                }

                                // Spot Heal & Glare Overlay
                                val mode = retouchTool.mode
                                if (!isComparingOriginal && !isSplitComparing && activeTab == EditorTab.RETOUCH &&
                                    mode != null && imgRect.width > 10f && imgRect.height > 10f
                                ) {
                                    val size = if (mode == RetouchMode.HEAL) spotSize else glareSize
                                    val strength = if (mode == RetouchMode.HEAL) spotStrength else glareStrength
                                    val allowed = Rect(
                                        imgRect.left + crop.left * imgRect.width,
                                        imgRect.top + crop.top * imgRect.height,
                                        imgRect.left + crop.right * imgRect.width,
                                        imgRect.top + crop.bottom * imgRect.height
                                    )
                                    SpotOverlay(activeBmp, imgRect, allowed, liveStraighten, null, size) { rx, ry ->
                                        val (x, y) = if (hasPerspective) {
                                            mapViewportToPhotoPoint(
                                                normX = rx,
                                                normY = ry,
                                                width = imgRect.width,
                                                height = imgRect.height,
                                                straightenDeg = liveStraighten,
                                                perspectiveV = livePerspV,
                                                perspectiveH = livePerspH
                                            )
                                        } else rx to ry
                                        pushUndoCheckpoint()
                                        localEdits = localEdits.copy(spots = localEdits.spots + Spot(mode, x, y, size, strength))
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    }
                                }

                                // Depth Portrait AI Focus Ring Overlay
                                if (!isComparingOriginal && !isSplitComparing && useDepth && depth != null &&
                                    imgRect.width > 10f && imgRect.height > 10f
                                ) {
                                    ComposeCanvas(
                                        modifier = Modifier
                                            .fillMaxSize()
                                            .pointerInput(imgRect, liveStraighten, livePerspV, livePerspH, retouchTool) {
                                                detectTapGestures { tap ->
                                                    if (tap.x in imgRect.left..imgRect.right && tap.y in imgRect.top..imgRect.bottom) {
                                                        pushUndoCheckpoint()
                                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        val (x, y) = mapViewportToPhotoPoint(
                                                            normX = (tap.x - imgRect.left) / imgRect.width,
                                                            normY = (tap.y - imgRect.top) / imgRect.height,
                                                            width = imgRect.width,
                                                            height = imgRect.height,
                                                            straightenDeg = liveStraighten,
                                                            perspectiveV = livePerspV,
                                                            perspectiveH = livePerspH
                                                        )
                                                        portraitFocusX = x
                                                        portraitFocusY = y
                                                        if (portraitBlur == 0f && portraitColorPop == 0f) {
                                                            if (retouchTool == RetouchTool.BLUR) portraitBlur = .55f else portraitColorPop = .9f
                                                        }
                                                    }
                                                }
                                            }
                                    ) {
                                        val dx = (portraitFocusX - .5f) * imgRect.width * liveFillScale
                                        val dy = (portraitFocusY - .5f) * imgRect.height * liveFillScale
                                        val rad = Math.toRadians(liveStraighten.toDouble())
                                        val fx = imgRect.center.x + (dx * cos(rad) - dy * sin(rad)).toFloat()
                                        val fy = imgRect.center.y + (dx * sin(rad) + dy * cos(rad)).toFloat()
                                        val ringR = 26.dp.toPx()
                                        drawCircle(
                                            color = Color.Black.copy(alpha = 0.35f),
                                            radius = ringR + 2.dp.toPx(),
                                            center = Offset(fx, fy),
                                            style = Stroke(width = 2.5.dp.toPx())
                                        )
                                        drawCircle(
                                            color = accentColor,
                                            radius = ringR,
                                            center = Offset(fx, fy),
                                            style = Stroke(width = 2.dp.toPx())
                                        )
                                        drawCircle(
                                            color = accentColor,
                                            radius = 3.dp.toPx(),
                                            center = Offset(fx, fy)
                                        )
                                    }
                                }

                                // Live Markup Layer
                                if (!isComparingOriginal &&
                                    (markupStrokes.isNotEmpty() || activeStrokePoints.isNotEmpty() || markupTexts.isNotEmpty() || activeTab == EditorTab.MARKUP) &&
                                    imgRect.width > 10f && imgRect.height > 10f
                                ) {
                                    val latestMarkupTool by rememberUpdatedState(activeMarkupTool)
                                    val latestMarkupColor by rememberUpdatedState(markupColor)
                                    val latestBrushNorm by rememberUpdatedState(markupBrushNorm)
                                    val latestTexts by rememberUpdatedState(markupTexts)
                                    val latestStrokes by rememberUpdatedState(markupStrokes)

                                    ComposeCanvas(
                                        modifier = Modifier
                                            .fillMaxSize()
                                            .then(
                                                if (activeTab == EditorTab.MARKUP) {
                                                    Modifier.pointerInput(imgRect) {
                                                        var activeDragTextId: Long? = null
                                                        detectDragGestures(
                                                            onDragStart = { pos ->
                                                                if (pos.x !in imgRect.left..imgRect.right || pos.y !in imgRect.top..imgRect.bottom) return@detectDragGestures
                                                                val nx = ((pos.x - imgRect.left) / imgRect.width).coerceIn(0f, 1f)
                                                                val ny = ((pos.y - imgRect.top) / imgRect.height).coerceIn(0f, 1f)
                                                                val hitText = latestTexts.lastOrNull { t ->
                                                                    abs(t.normX - nx) < 0.16f && abs(t.normY - ny) < 0.09f
                                                                }
                                                                if (hitText != null) {
                                                                    pushUndoCheckpoint()
                                                                    activeDragTextId = hitText.id
                                                                } else if (latestMarkupTool != MarkupTool.TEXT) {
                                                                    activeStrokePoints = listOf(Offset(nx, ny))
                                                                }
                                                            },
                                                            onDragEnd = {
                                                                if (activeDragTextId != null) {
                                                                    activeDragTextId = null
                                                                } else if (activeStrokePoints.isNotEmpty()) {
                                                                    pushUndoCheckpoint()
                                                                    markupStrokes = latestStrokes + MarkupStroke(
                                                                        tool = latestMarkupTool,
                                                                        colorArgb = latestMarkupColor.toArgb(),
                                                                        widthNorm = latestBrushNorm,
                                                                        points = activeStrokePoints
                                                                    )
                                                                    activeStrokePoints = emptyList()
                                                                }
                                                            },
                                                            onDragCancel = {
                                                                activeDragTextId = null
                                                                activeStrokePoints = emptyList()
                                                            },
                                                            onDrag = { change, drag ->
                                                                change.consume()
                                                                val textId = activeDragTextId
                                                                if (textId != null) {
                                                                    val dx = drag.x / imgRect.width
                                                                    val dy = drag.y / imgRect.height
                                                                    markupTexts = latestTexts.map { t ->
                                                                        if (t.id == textId) {
                                                                            t.copy(
                                                                                normX = (t.normX + dx).coerceIn(0.05f, 0.95f),
                                                                                normY = (t.normY + dy).coerceIn(0.05f, 0.95f)
                                                                            )
                                                                        } else t
                                                                    }
                                                                } else if (latestMarkupTool != MarkupTool.TEXT) {
                                                                    val pos = change.position
                                                                    val nx = ((pos.x - imgRect.left) / imgRect.width).coerceIn(0f, 1f)
                                                                    val ny = ((pos.y - imgRect.top) / imgRect.height).coerceIn(0f, 1f)
                                                                    activeStrokePoints = activeStrokePoints + Offset(nx, ny)
                                                                }
                                                            }
                                                        )
                                                    }
                                                } else Modifier
                                            )
                                    ) {
                                        val baseMin = min(imgRect.width, imgRect.height)
                                        val strokesToDraw = if (activeStrokePoints.isNotEmpty()) {
                                            markupStrokes + MarkupStroke(
                                                tool = activeMarkupTool,
                                                colorArgb = markupColor.toArgb(),
                                                widthNorm = markupBrushNorm,
                                                points = activeStrokePoints
                                            )
                                        } else markupStrokes

                                        for (stroke in strokesToDraw) {
                                            if (stroke.points.isEmpty()) continue
                                            val widthPx = (stroke.widthNorm * baseMin).coerceAtLeast(3f)
                                            if (stroke.tool == MarkupTool.MOSAIC && mosaicPreviewBitmap != null) {
                                                drawIntoCanvas { canvas ->
                                                    val androidPath = AndroidPath().apply {
                                                        val p0 = stroke.points.first()
                                                        moveTo(imgRect.left + p0.x * imgRect.width, imgRect.top + p0.y * imgRect.height)
                                                        for (pt in stroke.points.drop(1)) {
                                                            lineTo(imgRect.left + pt.x * imgRect.width, imgRect.top + pt.y * imgRect.height)
                                                        }
                                                    }
                                                    val shaderMatrix = Matrix().apply {
                                                        setScale(
                                                            imgRect.width / mosaicPreviewBitmap.width.toFloat().coerceAtLeast(1f),
                                                            imgRect.height / mosaicPreviewBitmap.height.toFloat().coerceAtLeast(1f)
                                                        )
                                                        postTranslate(imgRect.left, imgRect.top)
                                                    }
                                                    val shader = android.graphics.BitmapShader(
                                                        mosaicPreviewBitmap,
                                                        android.graphics.Shader.TileMode.CLAMP,
                                                        android.graphics.Shader.TileMode.CLAMP
                                                    ).apply { setLocalMatrix(shaderMatrix) }
                                                    val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                                                        style = Paint.Style.STROKE
                                                        strokeWidth = widthPx * 2.2f
                                                        strokeCap = Paint.Cap.ROUND
                                                        strokeJoin = Paint.Join.ROUND
                                                        this.shader = shader
                                                    }
                                                    canvas.nativeCanvas.drawPath(androidPath, paint)
                                                }
                                            } else {
                                                val path = Path().apply {
                                                    val p0 = stroke.points.first()
                                                    moveTo(imgRect.left + p0.x * imgRect.width, imgRect.top + p0.y * imgRect.height)
                                                    for (pt in stroke.points.drop(1)) {
                                                        lineTo(imgRect.left + pt.x * imgRect.width, imgRect.top + pt.y * imgRect.height)
                                                    }
                                                }
                                                when (stroke.tool) {
                                                    MarkupTool.HIGHLIGHTER -> {
                                                        drawPath(
                                                            path = path,
                                                            color = Color(stroke.colorArgb).copy(alpha = 0.45f),
                                                            style = Stroke(width = widthPx * 2.1f, cap = StrokeCap.Round, join = StrokeJoin.Round)
                                                        )
                                                    }
                                                    else -> {
                                                        drawPath(
                                                            path = path,
                                                            color = Color(stroke.colorArgb),
                                                            style = Stroke(width = widthPx, cap = StrokeCap.Round, join = StrokeJoin.Round)
                                                        )
                                                    }
                                                }
                                            }
                                        }

                                        val textPx = (baseMin * 0.055f).coerceIn(14f, 64f)
                                        val textSp = with(density) { textPx.toSp() }
                                        val padH = textPx * 0.42f
                                        val padV = textPx * 0.20f
                                        val cornerR = textPx * 0.36f
                                        for (t in markupTexts) {
                                            val measured = textMeasurer.measure(
                                                text = t.text,
                                                style = TextStyle(color = Color(t.colorArgb), fontSize = textSp, fontWeight = FontWeight.Bold)
                                            )
                                            val cx = imgRect.left + t.normX * imgRect.width - measured.size.width / 2f
                                            val cy = imgRect.top + t.normY * imgRect.height - measured.size.height / 2f
                                            drawRoundRect(
                                                color = Color.Black.copy(alpha = 0.43f),
                                                topLeft = Offset(cx - padH, cy - padV),
                                                size = Size(measured.size.width + padH * 2f, measured.size.height + padV * 2f),
                                                cornerRadius = CornerRadius(cornerR, cornerR)
                                            )
                                            drawText(textLayoutResult = measured, topLeft = Offset(cx, cy))
                                        }
                                    }
                                }

                                // Reflection Removal Overlay
                                if (useGlass && !isComparingOriginal && !isSplitComparing && reflection != null &&
                                    glassMode != GlassMode.VIEW && imgRect.width > 10f && imgRect.height > 10f
                                ) {
                                    val cropRect = Rect(
                                        imgRect.left + crop.left * imgRect.width,
                                        imgRect.top + crop.top * imgRect.height,
                                        imgRect.left + crop.right * imgRect.width,
                                        imgRect.top + crop.bottom * imgRect.height
                                    )
                                    GlassOverlay(transformedBitmap, imgRect, cropRect, liveStraighten, glassMode, glassSize) { stroke ->
                                        val current = localEdits.glass
                                        if (!stroke.restore || current.amount > 0f) {
                                            pushUndoCheckpoint()
                                            val next = current.paint(stroke)
                                            localEdits = localEdits.copy(glass = next.copy(amount = next.amount.takeIf { it > 0f } ?: 1f))
                                        }
                                    }
                                }

                                // Non-interactive darkened crop mask on non-Crop tabs
                                if (!isComparingOriginal && activeTab != EditorTab.CROP && isCropped &&
                                    imgRect.width > 10f && imgRect.height > 10f
                                ) {
                                    ComposeCanvas(modifier = Modifier.fillMaxSize()) {
                                        val l = imgRect.left + crop.left * imgRect.width
                                        val t = imgRect.top + crop.top * imgRect.height
                                        val r = imgRect.left + crop.right * imgRect.width
                                        val b = imgRect.top + crop.bottom * imgRect.height
                                        val scrim = Color.Black.copy(alpha = 0.72f)
                                        drawRect(scrim, Offset(imgRect.left, imgRect.top), Size(imgRect.width, (t - imgRect.top).coerceAtLeast(0f)))
                                        drawRect(scrim, Offset(imgRect.left, b), Size(imgRect.width, (imgRect.bottom - b).coerceAtLeast(0f)))
                                        drawRect(scrim, Offset(imgRect.left, t), Size((l - imgRect.left).coerceAtLeast(0f), (b - t).coerceAtLeast(0f)))
                                        drawRect(scrim, Offset(r, t), Size((imgRect.right - r).coerceAtLeast(0f), (b - t).coerceAtLeast(0f)))
                                        drawRect(
                                            color = Color.White.copy(alpha = 0.25f),
                                            topLeft = Offset(l, t),
                                            size = Size((r - l).coerceAtLeast(0f), (b - t).coerceAtLeast(0f)),
                                            style = Stroke(width = 0.8.dp.toPx())
                                        )
                                    }
                                }
                            }

                            // Floating Live RGB Histogram HUD + Clipping Toggle
                            val hist = liveHistogram
                            if (showHistogram && hist != null && !isComparingOriginal && activeTab != EditorTab.CROP) {
                                Column(
                                    modifier = Modifier
                                        .align(Alignment.TopStart)
                                        .padding(6.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp)
                                ) {
                                    CompactHistogramCard(
                                        histogram = hist,
                                        clippingEnabled = showClippingOverlay,
                                        onToggleClipping = {
                                            showClippingOverlay = !showClippingOverlay
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        }
                                    )
                                    if (showClippingOverlay) {
                                        Text(
                                            text = "CLIPPING",
                                            color = EditorWarmAmber,
                                            fontSize = 9.sp,
                                            fontWeight = FontWeight.Bold,
                                            letterSpacing = 0.8.sp,
                                            modifier = Modifier
                                                .background(Color.Black.copy(alpha = 0.72f), CircleShape)
                                                .padding(horizontal = 7.dp, vertical = 2.dp)
                                        )
                                    }
                                }
                            }

                            // Zoom Reset Pill
                            if (canvasScale > 1.05f && zoomAllowed) {
                                val zoomLabel = String.format(java.util.Locale.US, "%.1f× · Reset", canvasScale)
                                Box(
                                    modifier = Modifier
                                        .align(Alignment.TopEnd)
                                        .padding(6.dp)
                                        .clip(CircleShape)
                                        .background(Color.Black.copy(alpha = 0.70f))
                                        .border(0.8.dp, accentColor.copy(alpha = 0.45f), CircleShape)
                                        .clickable {
                                            canvasScale = 1f
                                            canvasOffset = Offset.Zero
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        }
                                        .padding(horizontal = 10.dp, vertical = 5.dp)
                                ) {
                                    Text(zoomLabel, color = accentColor, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                                }
                            }

                            // Floating "ORIGINAL" pill badge when comparing
                            androidx.compose.animation.AnimatedVisibility(
                                visible = isComparingOriginal,
                                enter = fadeIn(tween(100)),
                                exit = fadeOut(tween(150)),
                                modifier = Modifier
                                    .align(Alignment.TopCenter)
                                    .padding(top = 8.dp)
                            ) {
                                Surface(
                                    shape = RoundedCornerShape(50),
                                    color = Color.Black.copy(alpha = 0.72f),
                                    modifier = Modifier.border(0.8.dp, Color.White.copy(alpha = 0.24f), RoundedCornerShape(50))
                                ) {
                                    Text(
                                        text = "ORIGINAL",
                                        color = Color.White,
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.Bold,
                                        letterSpacing = 1.sp,
                                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
                                    )
                                }
                            }

                            // 8-Handle Crop Overlay + 9x9 Alignment Grid during Tilt/Perspective drags
                            if (!isComparingOriginal && activeTab == EditorTab.CROP && imgRect.width > 10f && imgRect.height > 10f) {
                                var activeHandle by remember { mutableStateOf<CropHandle?>(null) }
                                val gridAlpha by animateFloatAsState(
                                    targetValue = if (activeHandle != null || isGeometryDialDragging) 0.56f else 0.18f,
                                    animationSpec = tween(160),
                                    label = "cropGridAlpha"
                                )
                                val hitRadiusPx = with(density) { 26.dp.toPx() }
                                val imgRatio = activeBmp.width.toFloat() / activeBmp.height.toFloat().coerceAtLeast(1f)
                                val latestCrop by rememberUpdatedState(crop)

                                Box(Modifier.fillMaxSize()) {
                                    ComposeCanvas(
                                        modifier = Modifier
                                            .fillMaxSize()
                                            .pointerInput(imgRect, activeAspect, aspectLandscape, imgRatio, hitRadiusPx) {
                                                val normRatio = activeAspect.effectiveRatio(imgRatio, aspectLandscape)?.let { it / imgRatio }
                                                detectDragGestures(
                                                    onDragStart = { pos ->
                                                        val c = latestCrop
                                                        val l = imgRect.left + c.left * imgRect.width
                                                        val t = imgRect.top + c.top * imgRect.height
                                                        val r = imgRect.left + c.right * imgRect.width
                                                        val b = imgRect.top + c.bottom * imgRect.height
                                                        val midX = (l + r) * 0.5f
                                                        val midY = (t + b) * 0.5f
                                                        activeHandle = when {
                                                            (pos - Offset(l, t)).getDistance() < hitRadiusPx -> CropHandle.TOP_LEFT
                                                            (pos - Offset(r, t)).getDistance() < hitRadiusPx -> CropHandle.TOP_RIGHT
                                                            (pos - Offset(l, b)).getDistance() < hitRadiusPx -> CropHandle.BOTTOM_LEFT
                                                            (pos - Offset(r, b)).getDistance() < hitRadiusPx -> CropHandle.BOTTOM_RIGHT
                                                            (pos - Offset(midX, t)).getDistance() < hitRadiusPx -> CropHandle.TOP
                                                            (pos - Offset(midX, b)).getDistance() < hitRadiusPx -> CropHandle.BOTTOM
                                                            (pos - Offset(l, midY)).getDistance() < hitRadiusPx -> CropHandle.LEFT
                                                            (pos - Offset(r, midY)).getDistance() < hitRadiusPx -> CropHandle.RIGHT
                                                            pos.x in l..r && pos.y in t..b -> CropHandle.MOVE
                                                            else -> null
                                                        }
                                                        if (activeHandle != null) pushUndoCheckpoint()
                                                    },
                                                    onDragEnd = { activeHandle = null },
                                                    onDragCancel = { activeHandle = null },
                                                    onDrag = { change, drag ->
                                                        change.consume()
                                                        val handle = activeHandle ?: return@detectDragGestures
                                                        crop = applyCropDrag(
                                                            crop = latestCrop,
                                                            handle = handle,
                                                            dx = drag.x / imgRect.width,
                                                            dy = drag.y / imgRect.height,
                                                            normRatio = normRatio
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

                                        val subdivisions = if (isGeometryDialDragging) 9 else 3
                                        val gridColor = Color.White.copy(alpha = gridAlpha)
                                        val gridStroke = if (isGeometryDialDragging) 0.6.dp.toPx() else 0.75.dp.toPx()
                                        for (step in 1 until subdivisions) {
                                            val frac = step.toFloat() / subdivisions
                                            drawLine(gridColor, Offset(l + w * frac, t), Offset(l + w * frac, b), gridStroke)
                                            drawLine(gridColor, Offset(l, t + h * frac), Offset(r, t + h * frac), gridStroke)
                                        }

                                        // 4 L-bracket corner handles
                                        val cornerLen = 20.dp.toPx()
                                        val cornerStroke = 3.5.dp.toPx()
                                        drawLine(Color.White, Offset(l, t), Offset(l + cornerLen, t), cornerStroke, StrokeCap.Round)
                                        drawLine(Color.White, Offset(l, t), Offset(l, t + cornerLen), cornerStroke, StrokeCap.Round)
                                        drawLine(Color.White, Offset(r, t), Offset(r - cornerLen, t), cornerStroke, StrokeCap.Round)
                                        drawLine(Color.White, Offset(r, t), Offset(r, t + cornerLen), cornerStroke, StrokeCap.Round)
                                        drawLine(Color.White, Offset(l, b), Offset(l + cornerLen, b), cornerStroke, StrokeCap.Round)
                                        drawLine(Color.White, Offset(l, b), Offset(l, b - cornerLen), cornerStroke, StrokeCap.Round)
                                        drawLine(Color.White, Offset(r, b), Offset(r - cornerLen, b), cornerStroke, StrokeCap.Round)
                                        drawLine(Color.White, Offset(r, b), Offset(r, b - cornerLen), cornerStroke, StrokeCap.Round)

                                        // 4 edge midpoint pill bars
                                        val edgeLen = 14.dp.toPx()
                                        val midX = (l + r) * 0.5f
                                        val midY = (t + b) * 0.5f
                                        drawLine(Color.White, Offset(midX - edgeLen, t), Offset(midX + edgeLen, t), cornerStroke, StrokeCap.Round)
                                        drawLine(Color.White, Offset(midX - edgeLen, b), Offset(midX + edgeLen, b), cornerStroke, StrokeCap.Round)
                                        drawLine(Color.White, Offset(l, midY - edgeLen), Offset(l, midY + edgeLen), cornerStroke, StrokeCap.Round)
                                        drawLine(Color.White, Offset(r, midY - edgeLen), Offset(r, midY + edgeLen), cornerStroke, StrokeCap.Round)
                                    }

                                    if (activeHandle != null) {
                                        val outW = ((crop.right - crop.left) * activeBmp.width).roundToInt().coerceAtLeast(1)
                                        val outH = ((crop.bottom - crop.top) * activeBmp.height).roundToInt().coerceAtLeast(1)
                                        Box(
                                            modifier = Modifier
                                                .align(Alignment.TopCenter)
                                                .padding(top = 8.dp)
                                                .background(Color.Black.copy(alpha = 0.72f), CircleShape)
                                                .padding(horizontal = 10.dp, vertical = 4.dp)
                                        ) {
                                            Text(
                                                text = "$outW × $outH",
                                                color = accentColor,
                                                fontSize = 11.sp,
                                                fontWeight = FontWeight.Bold
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 3. Bottom Ergonomic Darkroom Studio Dock
                val isSpot = retouchTool == RetouchTool.SPOT
                val isBlur = retouchTool == RetouchTool.BLUR

                Column(
                    Modifier
                        .fillMaxWidth()
                        .background(EditorPanelBg)
                        .navigationBarsPadding()
                ) {
                    Box(
                        Modifier
                            .fillMaxWidth()
                            .heightIn(min = 176.dp, max = panelLimit),
                        contentAlignment = Alignment.Center
                    ) {
                        Column(
                            Modifier
                                .fillMaxWidth()
                                .padding(top = 6.dp, bottom = 4.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            when (activeTab) {
                                EditorTab.ADJUST -> {
                                    SubCategoryPillBar(
                                        items = listOf(
                                            AdjustSubCategory.LIGHT to editRecipe.hasLightEdits,
                                            AdjustSubCategory.COLOR to editRecipe.hasColorEdits,
                                            AdjustSubCategory.HSL to editRecipe.hasHslEdits,
                                            AdjustSubCategory.CURVE to editRecipe.hasCurveEdits,
                                            AdjustSubCategory.GRADE to editRecipe.hasGradeEdits,
                                            AdjustSubCategory.DETAIL to editRecipe.hasDetailEdits
                                        ),
                                        selected = adjustSubCategory,
                                        labelOf = { it.label },
                                        onSelect = { adjustSubCategory = it }
                                    )

                                    when (adjustSubCategory) {
                                        AdjustSubCategory.LIGHT -> {
                                            val tool = activeLightTool
                                            val v = lightValue(tool)
                                            PrecisionRulerDial(
                                                label = tool.label,
                                                value = v,
                                                range = tool.range,
                                                step = tool.step,
                                                valueFormatter = { raw ->
                                                    if (tool == LightTool.EXPOSURE) {
                                                        when {
                                                            raw > 0.01f -> String.format(java.util.Locale.US, "+%.2f EV", raw)
                                                            raw < -0.01f -> String.format(java.util.Locale.US, "%.2f EV", raw)
                                                            else -> "0.00 EV"
                                                        }
                                                    } else {
                                                        val p = (raw * 100f).roundToInt()
                                                        if (p > 0) "+$p" else "$p"
                                                    }
                                                },
                                                checkpoint = ::pushUndoCheckpoint,
                                                onChange = { setLightValue(tool, it) }
                                            )
                                            LazyRow(
                                                contentPadding = PaddingValues(horizontal = 10.dp),
                                                horizontalArrangement = Arrangement.spacedBy(4.dp)
                                            ) {
                                                item {
                                                    RingToolButton(
                                                        label = "Auto",
                                                        icon = Icons.Rounded.AutoAwesome,
                                                        selected = autoApplied,
                                                        normalizedValue = if (autoApplied) 1f else 0f,
                                                        onSelect = ::enhance,
                                                        onReset = {
                                                            pushUndoCheckpoint()
                                                            editRecipe = editRecipe.copy(
                                                                exposure = 0f,
                                                                contrast = 0f,
                                                                highlights = 0f,
                                                                shadows = 0f,
                                                                whites = 0f,
                                                                blacks = 0f
                                                            )
                                                        }
                                                    )
                                                }
                                                items(LightTool.entries) { lt ->
                                                    val raw = lightValue(lt)
                                                    val norm = if (lt == LightTool.EXPOSURE) (raw / 2f).coerceIn(-1f, 1f) else raw
                                                    RingToolButton(
                                                        label = lt.label,
                                                        icon = lt.icon,
                                                        selected = lt == activeLightTool,
                                                        normalizedValue = norm,
                                                        onSelect = { activeLightTool = lt },
                                                        onReset = {
                                                            pushUndoCheckpoint()
                                                            setLightValue(lt, 0f)
                                                        }
                                                    )
                                                }
                                            }
                                        }

                                        AdjustSubCategory.COLOR -> {
                                            val tool = activeColorTool
                                            PrecisionRulerDial(
                                                label = tool.label,
                                                value = colorValue(tool),
                                                range = -1f..1f,
                                                step = 0.01f,
                                                checkpoint = ::pushUndoCheckpoint,
                                                onChange = { setColorValue(tool, it) }
                                            )
                                            LazyRow(
                                                modifier = Modifier.fillMaxWidth(),
                                                contentPadding = PaddingValues(horizontal = 10.dp),
                                                horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally)
                                            ) {
                                                items(ColorTool.entries) { ct ->
                                                    RingToolButton(
                                                        label = ct.label,
                                                        icon = ct.icon,
                                                        selected = ct == activeColorTool,
                                                        normalizedValue = colorValue(ct),
                                                        onSelect = { activeColorTool = ct },
                                                        onReset = {
                                                            pushUndoCheckpoint()
                                                            setColorValue(ct, 0f)
                                                        }
                                                    )
                                                }
                                            }
                                        }

                                        AdjustSubCategory.HSL -> {
                                            HslColorMixerPanel(
                                                hsl = editRecipe.hsl,
                                                checkpoint = ::pushUndoCheckpoint,
                                                onChange = { editRecipe = editRecipe.copy(hsl = it) }
                                            )
                                        }

                                        AdjustSubCategory.CURVE -> {
                                            InteractiveToneCurvePanel(
                                                curves = editRecipe.curves,
                                                lumaHistogram = liveHistogram?.luma,
                                                checkpoint = ::pushUndoCheckpoint,
                                                onChange = { editRecipe = editRecipe.copy(curves = it) }
                                            )
                                        }

                                        AdjustSubCategory.GRADE -> {
                                            ColorGradingPanel(
                                                grade = editRecipe.grade,
                                                checkpoint = ::pushUndoCheckpoint,
                                                onChange = { editRecipe = editRecipe.copy(grade = it) }
                                            )
                                        }

                                        AdjustSubCategory.DETAIL -> {
                                            val tool = activeDetailTool
                                            PrecisionRulerDial(
                                                label = tool.label,
                                                value = detailValue(tool),
                                                range = tool.range,
                                                step = 0.01f,
                                                checkpoint = ::pushUndoCheckpoint,
                                                onChange = { setDetailValue(tool, it) }
                                            )
                                            LazyRow(
                                                contentPadding = PaddingValues(horizontal = 10.dp),
                                                horizontalArrangement = Arrangement.spacedBy(4.dp)
                                            ) {
                                                items(DetailTool.entries) { dt ->
                                                    RingToolButton(
                                                        label = dt.label,
                                                        icon = dt.icon,
                                                        selected = dt == activeDetailTool,
                                                        normalizedValue = detailValue(dt),
                                                        onSelect = { activeDetailTool = dt },
                                                        onReset = {
                                                            pushUndoCheckpoint()
                                                            setDetailValue(dt, 0f)
                                                        }
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }

                                EditorTab.CROP -> {
                                    val geomValue = when (activeGeometryTool) {
                                        GeometryTool.STRAIGHTEN -> straightenDeg
                                        GeometryTool.PERSPECTIVE_V -> perspectiveV
                                        GeometryTool.PERSPECTIVE_H -> perspectiveH
                                    }
                                    PrecisionRulerDial(
                                        label = activeGeometryTool.label,
                                        value = geomValue,
                                        range = activeGeometryTool.range,
                                        step = activeGeometryTool.step,
                                        valueFormatter = { v -> String.format(java.util.Locale.US, "%+.1f°", v) },
                                        checkpoint = ::pushUndoCheckpoint,
                                        onDragStateChange = { isGeometryDialDragging = it },
                                        onChange = { next ->
                                            when (activeGeometryTool) {
                                                GeometryTool.STRAIGHTEN -> straightenDeg = next
                                                GeometryTool.PERSPECTIVE_V -> perspectiveV = next
                                                GeometryTool.PERSPECTIVE_H -> perspectiveH = next
                                            }
                                        }
                                    )
                                    LazyRow(
                                        Modifier.fillMaxWidth(),
                                        contentPadding = PaddingValues(horizontal = 10.dp),
                                        horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        items(GeometryTool.entries) { gt ->
                                            EditorChip(gt.label, activeGeometryTool == gt) {
                                                activeGeometryTool = gt
                                            }
                                        }
                                        item { EditorAction(Icons.Rounded.Rotate90DegreesCcw, "Rotate left", onClick = ::rotateViewCcw90) }
                                        item { EditorAction(Icons.Rounded.Rotate90DegreesCw, "Rotate right", onClick = ::rotateViewCw90) }
                                        item { EditorChip("Mirror", flipH, onClick = ::toggleFlipH) }
                                        item { EditorChip("Flip", flipV, onClick = ::toggleFlipV) }
                                        item {
                                            EditorAction(
                                                Icons.Rounded.Refresh,
                                                "Reset crop and perspective",
                                                isCropped || abs(straightenDeg) >= 0.05f || abs(perspectiveV) >= 0.05f || abs(perspectiveH) >= 0.05f
                                            ) {
                                                pushUndoCheckpoint()
                                                resetCropOnly()
                                                straightenDeg = 0f
                                                perspectiveV = 0f
                                                perspectiveH = 0f
                                            }
                                        }
                                    }
                                    LazyRow(
                                        Modifier.fillMaxWidth(),
                                        contentPadding = PaddingValues(horizontal = 10.dp),
                                        horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        if (activeAspect != CropAspect.FREE && activeAspect != CropAspect.SQUARE) {
                                            item {
                                                EditorChip(
                                                    label = if (aspectLandscape) "Landscape" else "Portrait",
                                                    selected = true,
                                                    icon = Icons.Rounded.SwapHoriz
                                                ) {
                                                    pushUndoCheckpoint()
                                                    applyAspectRatio(activeAspect, !aspectLandscape)
                                                }
                                            }
                                        }
                                        items(CropAspect.entries) { aspect ->
                                            EditorChip(aspect.displayLabel(aspectLandscape), activeAspect == aspect) {
                                                pushUndoCheckpoint()
                                                applyAspectRatio(aspect)
                                            }
                                        }
                                    }
                                }

                                EditorTab.FILTERS -> {
                                    if (activeLook.id == "original") {
                                        Text(
                                            "Select a Film Look or Saved Preset",
                                            color = EditorMuted,
                                            fontSize = 12.sp,
                                            modifier = Modifier.padding(vertical = 8.dp)
                                        )
                                    } else {
                                        PrecisionRulerDial(
                                            label = "${activeLook.label} Intensity",
                                            value = lookStrength,
                                            range = 0f..1f,
                                            reset = 1f,
                                            step = 0.01f,
                                            valueFormatter = { "${(it * 100f).roundToInt()}%" },
                                            checkpoint = ::pushUndoCheckpoint,
                                            onChange = { lookStrength = it }
                                        )
                                    }
                                    LazyRow(
                                        contentPadding = PaddingValues(horizontal = 12.dp),
                                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                                    ) {
                                        items(allLooks, key = { it.id }) { preset ->
                                            val selected = activeLook.id == preset.id
                                            val thumbBmp = lookThumbnails[preset.id] ?: filterPreviewThumb
                                            val shape = RoundedCornerShape(12.dp)
                                            Column(
                                                horizontalAlignment = Alignment.CenterHorizontally,
                                                modifier = Modifier.combinedClickable(
                                                    onClick = {
                                                        if (!selected) {
                                                            pushUndoCheckpoint()
                                                            activeLookId = preset.id
                                                            if (lookStrength <= 0.01f) lookStrength = 1f
                                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        }
                                                    },
                                                    onLongClick = {
                                                        if (preset.isCustom) {
                                                            presetPendingDelete = customPresets.firstOrNull { it.id == preset.id }
                                                        }
                                                    }
                                                )
                                            ) {
                                                Box(
                                                    modifier = Modifier
                                                        .size(66.dp)
                                                        .clip(shape)
                                                        .border(
                                                            width = if (selected) 2.dp else 0.8.dp,
                                                            color = if (selected) accentColor else Color.White.copy(alpha = 0.14f),
                                                            shape = shape
                                                        )
                                                ) {
                                                    thumbBmp?.let {
                                                        Image(
                                                            bitmap = it.asImageBitmap(),
                                                            contentDescription = preset.label,
                                                            contentScale = ContentScale.Crop,
                                                            modifier = Modifier.fillMaxSize()
                                                        )
                                                    }
                                                    if (preset.isCustom) {
                                                        Box(
                                                            modifier = Modifier
                                                                .align(Alignment.TopEnd)
                                                                .padding(4.dp)
                                                                .size(6.dp)
                                                                .background(accentColor, CircleShape)
                                                        )
                                                    }
                                                }
                                                Spacer(Modifier.height(3.dp))
                                                Text(
                                                    text = preset.label,
                                                    fontSize = 11.sp,
                                                    fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                                                    color = if (selected) accentColor else EditorMuted,
                                                    maxLines = 1,
                                                    overflow = TextOverflow.Ellipsis
                                                )
                                            }
                                        }
                                    }
                                }

                                EditorTab.RETOUCH -> {
                                    if (useGlass && base != null) {
                                        ReflectionControls(
                                            source = base,
                                            models = container.aiModelPackManager,
                                            analyzed = reflection != null,
                                            selection = localEdits.glass,
                                            mode = glassMode,
                                            brushSize = glassSize,
                                            onMode = { glassMode = it },
                                            onSize = { glassSize = it },
                                            checkpoint = ::pushUndoCheckpoint,
                                            onChange = { localEdits = localEdits.copy(glass = it) },
                                            onResult = {
                                                pushUndoCheckpoint()
                                                reflection = it
                                                localEdits = localEdits.copy(glass = GlassSelection(amount = 1f))
                                            },
                                            back = { retouchTool = RetouchTool.SPOT }
                                        )
                                    } else {
                                        val tools = RetouchTool.entries.filter { it.mode != null || it == RetouchTool.GLASS || depthAvailable }
                                        LazyRow(
                                            Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
                                            contentPadding = PaddingValues(horizontal = 8.dp)
                                        ) {
                                            items(tools) { tool ->
                                                EditorChip(
                                                    tool.title,
                                                    tool == retouchTool,
                                                    icon = if (tool == RetouchTool.GLASS) tool.icon else null
                                                ) { retouchTool = tool }
                                            }
                                        }
                                        if (!useDepth) {
                                            EditorSlider(
                                                "Size",
                                                if (isSpot) spotSize else glareSize,
                                                range = if (isSpot) .01f..0.12f else .04f..0.45f,
                                                step = .005f,
                                                compact = true
                                            ) {
                                                if (isSpot) spotSize = it else glareSize = it
                                            }
                                            EditorSlider(
                                                "Strength",
                                                if (isSpot) spotStrength else glareStrength,
                                                range = .05f..1f,
                                                compact = true
                                            ) {
                                                if (isSpot) spotStrength = it else glareStrength = it
                                            }
                                            Text(
                                                if (isSpot) "Tap a blemish or drag to aim, then release."
                                                else "Tap bright glare to soften it. Drag to aim.",
                                                color = EditorMuted,
                                                fontSize = 12.sp,
                                                lineHeight = 16.sp
                                            )
                                        } else if (depth == null) {
                                            if (depthFailed) {
                                                Text("Couldn’t map depth. Select Heal, then try again.", color = EditorMuted, fontSize = 13.sp)
                                            } else {
                                                CircularProgressIndicator(Modifier.size(24.dp), color = accentColor)
                                                Text("Finding scene depth…", color = EditorMuted, fontSize = 13.sp)
                                            }
                                        } else {
                                            PrecisionRulerDial(
                                                label = if (isBlur) "Background blur" else "Color pop",
                                                value = if (isBlur) portraitBlur else portraitColorPop,
                                                range = 0f..1f,
                                                valueFormatter = { "${(it * 100f).roundToInt()}%" },
                                                checkpoint = ::pushUndoCheckpoint
                                            ) {
                                                if (isBlur) portraitBlur = it else portraitColorPop = it
                                            }
                                            Text("Tap the photo to set depth focus.", color = EditorMuted, fontSize = 12.sp, lineHeight = 16.sp)
                                        }
                                    }
                                }

                                EditorTab.MARKUP -> {
                                    Row(Modifier.fillMaxWidth()) {
                                        MarkupTool.entries.forEach { tool ->
                                            ToolButton(tool.label, tool.icon, activeMarkupTool == tool, Modifier.weight(1f)) {
                                                activeMarkupTool = tool
                                                if (tool == MarkupTool.TEXT) showAddTextDialog = true
                                            }
                                        }
                                    }
                                    if (activeMarkupTool != MarkupTool.TEXT) {
                                        EditorSlider(
                                            "Size",
                                            markupBrushNorm,
                                            .005f..0.08f,
                                            step = .005f,
                                            compact = true
                                        ) { markupBrushNorm = it }
                                    }
                                    if (activeMarkupTool != MarkupTool.MOSAIC) {
                                        val colors = remember {
                                            listOf(
                                                "White" to Color.White,
                                                "Black" to Color.Black,
                                                "Red" to Color(0xFFFF4D5E),
                                                "Gold" to Color(0xFFFFD54F),
                                                "Blue" to Color(0xFF40C4FF),
                                                "Mint" to Color(0xFF69F0AE)
                                            )
                                        }
                                        LazyRow(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.spacedBy(4.dp, Alignment.CenterHorizontally)
                                        ) {
                                            items(colors) { (label, color) ->
                                                Box(
                                                    Modifier
                                                        .size(44.dp)
                                                        .clip(CircleShape)
                                                        .semantics { contentDescription = label }
                                                        .selectable(markupColor == color, role = Role.RadioButton) { markupColor = color }
                                                        .padding(6.dp)
                                                        .border(2.dp, if (markupColor == color) accentColor else Color.Transparent, CircleShape)
                                                        .padding(4.dp)
                                                        .background(color, CircleShape)
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    Row(
                        Modifier
                            .fillMaxWidth()
                            .background(EditorDockBg)
                            .padding(vertical = 4.dp)
                    ) {
                        EditorTab.entries.forEach { tab ->
                            val changed = when (tab) {
                                EditorTab.ADJUST -> adjusted
                                EditorTab.CROP -> cropped
                                EditorTab.FILTERS -> filtered
                                EditorTab.RETOUCH -> retouched
                                EditorTab.MARKUP -> marked
                            }
                            ToolButton(tab.label, tab.icon, activeTab == tab, Modifier.weight(1f), changed) {
                                activeTab = tab
                            }
                        }
                    }
                }
            }
        }

        if (isSaving) {
            Box(
                Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(.62f))
                    .pointerInput(Unit) {
                        awaitPointerEventScope {
                            while (true) awaitPointerEvent().changes.forEach { it.consume() }
                        }
                    },
                contentAlignment = Alignment.Center
            ) {
                CircularProgressIndicator(color = accentColor)
            }
        }

        LuminaSnackbarHost(
            hostState = snackbarHostState,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .navigationBarsPadding()
                .padding(bottom = 180.dp)
        )
    }

    if (showAddTextDialog) {
        var textInput by remember { mutableStateOf("") }
        LuminaHyperModalDialog(
            onDismissRequest = { showAddTextDialog = false },
            containerColor = Color(0xFF181A22),
            borderColor = Color.White.copy(alpha = 0.13f)
        ) { dismissSmooth ->
            Text(
                text = "Add text label",
                style = MaterialTheme.typography.titleMedium.copy(fontSize = 18.sp, fontWeight = FontWeight.SemiBold),
                color = Color.White
            )
            OutlinedTextField(
                value = textInput,
                onValueChange = { textInput = it },
                placeholder = { Text("Type caption (drag to move on photo)", color = Color.White.copy(alpha = 0.50f)) },
                singleLine = true,
                shape = RoundedCornerShape(16.dp),
                colors = OutlinedTextFieldDefaults.colors(
                    focusedTextColor = Color.White,
                    unfocusedTextColor = Color.White,
                    cursorColor = accentColor,
                    focusedBorderColor = accentColor,
                    unfocusedBorderColor = Color.White.copy(alpha = 0.25f)
                ),
                modifier = Modifier.fillMaxWidth()
            )
            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = "Add",
                primaryEnabled = textInput.isNotBlank(),
                darkroomStyle = true,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    pushUndoCheckpoint()
                    markupTexts = markupTexts + MarkupTextOverlay(
                        id = System.currentTimeMillis(),
                        text = textInput.trim(),
                        colorArgb = markupColor.toArgb(),
                        normX = 0.5f,
                        normY = 0.5f
                    )
                    dismissSmooth()
                }
            )
        }
    }

    if (showSavePresetDialog) {
        var presetName by remember { mutableStateOf("") }
        LuminaHyperModalDialog(
            onDismissRequest = { showSavePresetDialog = false },
            containerColor = Color(0xFF181A22),
            borderColor = Color.White.copy(alpha = 0.13f)
        ) { dismissSmooth ->
            Text(
                text = "Save custom preset",
                style = MaterialTheme.typography.titleMedium.copy(fontSize = 18.sp, fontWeight = FontWeight.SemiBold),
                color = Color.White
            )
            OutlinedTextField(
                value = presetName,
                onValueChange = { presetName = it.take(24) },
                placeholder = { Text("e.g. Moody Street", color = Color.White.copy(alpha = 0.50f)) },
                singleLine = true,
                shape = RoundedCornerShape(16.dp),
                colors = OutlinedTextFieldDefaults.colors(
                    focusedTextColor = Color.White,
                    unfocusedTextColor = Color.White,
                    cursorColor = accentColor,
                    focusedBorderColor = accentColor,
                    unfocusedBorderColor = Color.White.copy(alpha = 0.25f)
                ),
                modifier = Modifier.fillMaxWidth()
            )
            LuminaDialogActionRow(
                secondaryLabel = "Cancel",
                primaryLabel = "Save",
                primaryEnabled = presetName.isNotBlank(),
                darkroomStyle = true,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    val trimmed = presetName.trim()
                    val entry = SavedCustomPreset(
                        id = "custom_${System.currentTimeMillis()}",
                        name = trimmed,
                        recipe = effectiveRecipe
                    )
                    val updated = customPresets + entry
                    scope.launch {
                        container.preferencesManager.setCustomEditorPresetsJson(encodeCustomPresetsJson(updated))
                        snackbarHostState.showSnackbar("Saved preset \"$trimmed\"")
                    }
                    dismissSmooth()
                }
            )
        }
    }

    val pendingDelete = presetPendingDelete
    if (pendingDelete != null) {
        LuminaHyperModalDialog(
            onDismissRequest = { presetPendingDelete = null },
            containerColor = Color(0xFF181A22),
            borderColor = Color.White.copy(alpha = 0.13f)
        ) { dismissSmooth ->
            Text(
                text = "Delete \"${pendingDelete.name}\"?",
                style = MaterialTheme.typography.titleMedium.copy(fontSize = 18.sp, fontWeight = FontWeight.SemiBold),
                color = Color.White
            )
            Text(
                text = "This removes the saved preset from your Looks strip.",
                style = MaterialTheme.typography.bodyMedium,
                color = Color.White.copy(alpha = 0.72f)
            )
            LuminaDialogActionRow(
                secondaryLabel = "Keep",
                primaryLabel = "Delete",
                primaryDestructive = true,
                darkroomStyle = true,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    val remaining = customPresets.filterNot { it.id == pendingDelete.id }
                    if (activeLookId == pendingDelete.id) activeLookId = "original"
                    scope.launch {
                        container.preferencesManager.setCustomEditorPresetsJson(encodeCustomPresetsJson(remaining))
                    }
                    dismissSmooth()
                }
            )
        }
    }

    if (showDiscardDialog) {
        LuminaHyperModalDialog(
            onDismissRequest = { showDiscardDialog = false },
            containerColor = Color(0xFF181A22),
            borderColor = Color.White.copy(alpha = 0.13f)
        ) { dismissSmooth ->
            Text(
                text = "Discard changes?",
                style = MaterialTheme.typography.titleMedium.copy(fontSize = 18.sp, fontWeight = FontWeight.SemiBold),
                color = Color.White
            )
            Text(
                text = "Your edits haven't been saved yet.",
                style = MaterialTheme.typography.bodyMedium,
                color = Color.White.copy(alpha = 0.72f)
            )
            LuminaDialogActionRow(
                secondaryLabel = "Keep editing",
                primaryLabel = "Discard",
                primaryDestructive = true,
                darkroomStyle = true,
                onSecondaryClick = dismissSmooth,
                onPrimaryClick = {
                    dismissSmooth()
                    onDismiss()
                }
            )
        }
    }
}

private fun computeFittedRect(container: IntSize, imgW: Int, imgH: Int): Rect {
    if (container.width <= 0 || container.height <= 0 || imgW <= 0 || imgH <= 0) return Rect.Zero
    val scale = min(container.width.toFloat() / imgW, container.height.toFloat() / imgH)
    val w = imgW * scale
    val h = imgH * scale
    val left = (container.width - w) / 2f
    val top = (container.height - h) / 2f
    return Rect(left, top, left + w, top + h)
}

private val EXIF_TAGS_TO_PRESERVE = listOf(
    ExifInterface.TAG_DATETIME_ORIGINAL,
    ExifInterface.TAG_DATETIME_DIGITIZED,
    ExifInterface.TAG_OFFSET_TIME_ORIGINAL,
    ExifInterface.TAG_OFFSET_TIME_DIGITIZED,
    ExifInterface.TAG_SUBSEC_TIME_ORIGINAL,
    ExifInterface.TAG_MAKE,
    ExifInterface.TAG_MODEL,
    ExifInterface.TAG_LENS_MAKE,
    ExifInterface.TAG_LENS_MODEL,
    ExifInterface.TAG_F_NUMBER,
    ExifInterface.TAG_EXPOSURE_TIME,
    ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY,
    ExifInterface.TAG_FOCAL_LENGTH,
    ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM,
    ExifInterface.TAG_WHITE_BALANCE,
    ExifInterface.TAG_FLASH,
    ExifInterface.TAG_GPS_LATITUDE,
    ExifInterface.TAG_GPS_LATITUDE_REF,
    ExifInterface.TAG_GPS_LONGITUDE,
    ExifInterface.TAG_GPS_LONGITUDE_REF,
    ExifInterface.TAG_GPS_ALTITUDE,
    ExifInterface.TAG_GPS_ALTITUDE_REF,
    ExifInterface.TAG_GPS_TIMESTAMP,
    ExifInterface.TAG_GPS_DATESTAMP
)

private data class OriginalExifSnapshot(
    val attributes: Map<String, String> = emptyMap(),
    val dateTakenMs: Long? = null
)

private fun readOriginalExifSnapshot(
    context: Context,
    localUri: Uri?,
    file: File?
): OriginalExifSnapshot {
    val attrs = LinkedHashMap<String, String>()
    var dateTakenMs: Long? = null
    runCatching {
        val exif = when {
            file != null && file.exists() -> ExifInterface(file.absolutePath)
            localUri != null -> context.contentResolver.openInputStream(localUri)?.use { ExifInterface(it) }
            else -> null
        } ?: return@runCatching
        for (tag in EXIF_TAGS_TO_PRESERVE) {
            val v = exif.getAttribute(tag)
            if (!v.isNullOrBlank()) attrs[tag] = v
        }
        dateTakenMs = exif.dateTimeOriginal ?: exif.dateTime
    }
    if (dateTakenMs == null && localUri != null && localUri.scheme == "content") {
        runCatching {
            context.contentResolver.query(
                localUri,
                arrayOf(MediaStore.Images.Media.DATE_TAKEN),
                null,
                null,
                null
            )?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val v = cursor.getLong(0)
                    if (v > 0L) dateTakenMs = v
                }
            }
        }
    }
    return OriginalExifSnapshot(attributes = attrs, dateTakenMs = dateTakenMs)
}

private fun applyRotateFlip(base: Bitmap, rotationDeg: Int, flipH: Boolean, flipV: Boolean): Bitmap {
    val m = Matrix().apply {
        if (rotationDeg != 0) postRotate(rotationDeg.toFloat())
        postScale(if (flipH) -1f else 1f, if (flipV) -1f else 1f)
    }
    return Bitmap.createBitmap(base, 0, 0, base.width, base.height, m, true)
}

private fun applyExifOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
    val m = Matrix()
    when (orientation) {
        ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
        ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
        ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
        ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
        ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
        ExifInterface.ORIENTATION_TRANSPOSE -> {
            m.postRotate(90f)
            m.postScale(-1f, 1f)
        }
        ExifInterface.ORIENTATION_TRANSVERSE -> {
            m.postRotate(270f)
            m.postScale(-1f, 1f)
        }
        else -> return bitmap
    }
    val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, m, true)
    if (rotated !== bitmap) bitmap.recycle()
    return rotated
}

private fun computeInSampleSize(width: Int, height: Int, maxPx: Int): Int {
    var inSampleSize = 1
    var maxDim = maxOf(width, height)
    while (maxDim / 2 >= maxPx) {
        inSampleSize *= 2
        maxDim /= 2
    }
    return inSampleSize
}

private fun decodeEditorBitmap(context: Context, uri: Uri, maxPx: Int = 2200, mutable: Boolean = false): Bitmap? {
    return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
        val src = ImageDecoder.createSource(context.contentResolver, uri)
        ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.isMutableRequired = mutable
            val maxDim = maxOf(info.size.width, info.size.height)
            if (maxDim > maxPx) {
                val s = maxPx.toFloat() / maxDim
                decoder.setTargetSize(
                    (info.size.width * s).toInt().coerceAtLeast(1),
                    (info.size.height * s).toInt().coerceAtLeast(1)
                )
            }
        }
    } else {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        val opts = BitmapFactory.Options().apply {
            inSampleSize = computeInSampleSize(bounds.outWidth, bounds.outHeight, maxPx)
            inMutable = mutable
        }
        val decoded = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: return null
        val orientation = runCatching {
            context.contentResolver.openInputStream(uri)?.use {
                ExifInterface(it).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            }
        }.getOrNull() ?: ExifInterface.ORIENTATION_NORMAL
        applyExifOrientation(decoded, orientation)
    }
}

private fun decodeEditorBitmap(file: File, maxPx: Int = 2200, mutable: Boolean = false): Bitmap? {
    return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
        val src = ImageDecoder.createSource(file)
        ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.isMutableRequired = mutable
            val maxDim = maxOf(info.size.width, info.size.height)
            if (maxDim > maxPx) {
                val s = maxPx.toFloat() / maxDim
                decoder.setTargetSize(
                    (info.size.width * s).toInt().coerceAtLeast(1),
                    (info.size.height * s).toInt().coerceAtLeast(1)
                )
            }
        }
    } else {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        val opts = BitmapFactory.Options().apply {
            inSampleSize = computeInSampleSize(bounds.outWidth, bounds.outHeight, maxPx)
            inMutable = mutable
        }
        val decoded = BitmapFactory.decodeFile(file.absolutePath, opts) ?: return null
        val orientation = runCatching {
            ExifInterface(file.absolutePath).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        }.getOrNull() ?: ExifInterface.ORIENTATION_NORMAL
        applyExifOrientation(decoded, orientation)
    }
}

private fun saveBitmapToMediaStore(
    context: Context,
    bitmap: Bitmap,
    displayName: String,
    originalExif: OriginalExifSnapshot
) {
    val resolver = context.contentResolver
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/LuminaGallery")
            originalExif.dateTakenMs?.let { put(MediaStore.Images.Media.DATE_TAKEN, it) }
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(
            MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY),
            values
        ) ?: throw IOException("Failed to create MediaStore entry")
        try {
            resolver.openOutputStream(uri)?.use { out ->
                if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 94, out)) {
                    throw IOException("JPEG compression failed")
                }
            } ?: throw IOException("Failed to open output stream")

            if (originalExif.attributes.isNotEmpty()) {
                runCatching {
                    resolver.openFileDescriptor(uri, "rw")?.use { pfd ->
                        val exif = ExifInterface(pfd.fileDescriptor)
                        originalExif.attributes.forEach { (k, v) -> exif.setAttribute(k, v) }
                        exif.setAttribute(
                            ExifInterface.TAG_ORIENTATION,
                            ExifInterface.ORIENTATION_NORMAL.toString()
                        )
                        exif.saveAttributes()
                    }
                }
            }

            resolver.update(uri, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
    } else {
        @Suppress("DEPRECATION")
        val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "LuminaGallery")
        if (!dir.exists()) dir.mkdirs()
        val outFile = File(dir, displayName)
        outFile.outputStream().use { out ->
            if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 94, out)) {
                throw IOException("JPEG compression failed")
            }
        }
        if (originalExif.attributes.isNotEmpty()) {
            runCatching {
                val exif = ExifInterface(outFile.absolutePath)
                originalExif.attributes.forEach { (k, v) -> exif.setAttribute(k, v) }
                exif.setAttribute(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL.toString()
                )
                exif.saveAttributes()
            }
        }
        MediaScannerConnection.scanFile(
            context,
            arrayOf(outFile.absolutePath),
            arrayOf("image/jpeg"),
            null
        )
    }
}
