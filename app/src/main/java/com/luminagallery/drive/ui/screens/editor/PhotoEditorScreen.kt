package com.luminagallery.drive.ui.screens.editor

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ColorMatrixColorFilter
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
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Redo
import androidx.compose.material.icons.automirrored.rounded.Undo
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Healing
import androidx.compose.material.icons.rounded.Brightness4
import androidx.compose.material.icons.rounded.Brightness7
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.selection.selectable
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.Role
import androidx.compose.material.icons.rounded.BlurOn
import androidx.compose.material.icons.rounded.Brightness6
import androidx.compose.material.icons.rounded.Brush
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Save
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material.icons.rounded.Contrast
import androidx.compose.material.icons.rounded.Crop
import androidx.compose.material.icons.rounded.Draw
import androidx.compose.material.icons.rounded.Exposure
import androidx.compose.material.icons.rounded.Gradient
import androidx.compose.material.icons.rounded.Palette
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Rotate90DegreesCcw
import androidx.compose.material.icons.rounded.Rotate90DegreesCw
import androidx.compose.material.icons.rounded.TextFields
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.WbSunny
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ColorMatrix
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
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import androidx.exifinterface.media.ExifInterface
import com.luminagallery.drive.data.repository.ai.AiCreativeBitmapRenderer
import com.luminagallery.drive.data.repository.ai.DepthSubjectEngine
import com.luminagallery.drive.data.repository.ai.GlassPoint
import com.luminagallery.drive.data.repository.ai.GlassSelection
import com.luminagallery.drive.data.repository.ai.ReflectionField
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.luminagallery.drive.LocalAppContainer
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
import android.graphics.ColorMatrix as AndroidColorMatrix

private enum class EditorTab(val label: String, val icon: ImageVector) {
    ADJUST("Adjust", Icons.Rounded.Tune),
    CROP("Crop", Icons.Rounded.Crop),
    RETOUCH("Retouch", Icons.Rounded.Healing),
    FILTERS("Filters", Icons.Rounded.Palette),
    MARKUP("Markup", Icons.Rounded.Draw)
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
    val flipH: Boolean = false,
    val flipV: Boolean = false,
    val cropLeft: Float = 0f,
    val cropTop: Float = 0f,
    val cropRight: Float = 1f,
    val cropBottom: Float = 1f,
    val activeAspect: CropAspect = CropAspect.FREE,
    val activeFilter: PhotoFilterPreset = PhotoFilterPreset.ORIGINAL,
    val filterStrength: Float = 1f,
    val exposure: Float = 0f,
    val brightness: Float = 0f,
    val contrast: Float = 0f,
    val saturation: Float = 0f,
    val warmth: Float = 0f,
    val fade: Float = 0f,
    val local: LocalEdits = LocalEdits(),
    val strokes: List<MarkupStroke> = emptyList(),
    val texts: List<MarkupTextOverlay> = emptyList(),
    val portraitBlur: Float = 0f,
    val portraitColorPop: Float = 0f,
    val portraitFocusX: Float = 0.5f,
    val portraitFocusY: Float = 0.45f
)

/**
 * Computes minimum uniform zoom scale needed to keep a rotated rectangle fully inside the image
 * frame so free-angle straightening never introduces black corner triangles.
 */
internal fun computeStraightenFillScale(angleDeg: Float, width: Float, height: Float): Float {
    if (abs(angleDeg) < 0.05f || width <= 0f || height <= 0f) return 1f
    val rad = Math.toRadians(abs(angleDeg).toDouble())
    val c = cos(rad).toFloat()
    val s = sin(rad).toFloat()
    val scaleW = c + s * (height / width)
    val scaleH = c + s * (width / height)
    return maxOf(scaleW, scaleH).coerceAtLeast(1f)
}

private enum class CropAspect(val label: String, val ratio: Float?) {
    FREE("Free", null),
    SQUARE("1:1", 1f),
    FOUR_THREE("4:3", 4f / 3f),
    THREE_FOUR("3:4", 3f / 4f),
    SIXTEEN_NINE("16:9", 16f / 9f),
    NINE_SIXTEEN("9:16", 9f / 16f)
}

private enum class AdjustTool(val label: String, val icon: ImageVector) {
    EXPOSURE("Exposure", Icons.Rounded.Exposure),
    SHADOWS("Shadows", Icons.Rounded.Brightness4),
    HIGHLIGHTS("Highlights", Icons.Rounded.Brightness7),
    BRIGHTNESS("Brightness", Icons.Rounded.Brightness6),
    CONTRAST("Contrast", Icons.Rounded.Contrast),
    SATURATION("Saturation", Icons.Rounded.Palette),
    WARMTH("Warmth", Icons.Rounded.WbSunny),
    FADE("Fade", Icons.Rounded.Gradient)
}

private enum class PhotoFilterPreset(
    val label: String,
    val exposure: Float = 0f,
    val brightness: Float = 0f,
    val contrast: Float = 0f,
    val saturation: Float = 0f,
    val warmth: Float = 0f,
    val fade: Float = 0f
) {
    ORIGINAL("Original"),
    VIVID("Vivid", contrast = 0.22f, saturation = 0.34f, brightness = 0.04f),
    WARM("Warm", warmth = 0.45f, saturation = 0.10f, contrast = 0.08f),
    GOLDEN("Golden", exposure = 0.08f, warmth = 0.62f, saturation = 0.16f, contrast = 0.12f),
    COOL("Cool", warmth = -0.45f, contrast = 0.12f, saturation = 0.06f),
    CINEMA("Cinema", contrast = 0.28f, saturation = -0.18f, warmth = -0.14f, fade = 0.18f),
    MATTE("Matte", contrast = -0.12f, saturation = -0.14f, fade = 0.42f, warmth = 0.12f),
    BW("Mono", saturation = -1.0f, contrast = 0.18f, brightness = 0.04f),
    NOIR("Noir", saturation = -1.0f, contrast = 0.48f, exposure = -0.10f, fade = 0.10f)
}

private enum class CropHandle { TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT, MOVE }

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

    // Always keep status & navigation bar icons light on the pitch-black Darkroom canvas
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

    var sourceBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var cachedDriveSourceFile by remember { mutableStateOf<File?>(null) }
    var loadError by remember { mutableStateOf<String?>(null) }
    var isSaving by remember { mutableStateOf(false) }
    var isComparingOriginal by remember { mutableStateOf(false) }
    var showDiscardDialog by remember { mutableStateOf(false) }

    var activeTab by remember { mutableStateOf(EditorTab.ADJUST) }
    var activeAdjustTool by remember { mutableStateOf(AdjustTool.EXPOSURE) }
    var activeAspect by remember { mutableStateOf(CropAspect.FREE) }
    var activeFilter by remember { mutableStateOf(PhotoFilterPreset.ORIGINAL) }
    var filterStrength by remember { mutableFloatStateOf(1f) }

    // Transform state
    var rotationDeg by remember { mutableIntStateOf(0) }
    var straightenDeg by remember { mutableFloatStateOf(0f) }
    var flipH by remember { mutableStateOf(false) }
    var flipV by remember { mutableStateOf(false) }

    // Normalized crop rect inside the displayed transformed image [0f..1f]
    var cropLeft by remember { mutableFloatStateOf(0f) }
    var cropTop by remember { mutableFloatStateOf(0f) }
    var cropRight by remember { mutableFloatStateOf(1f) }
    var cropBottom by remember { mutableFloatStateOf(1f) }

    // Tone sliders (-1f..1f where 0f is neutral)
    var exposure by remember { mutableFloatStateOf(0f) }
    var brightness by remember { mutableFloatStateOf(0f) }
    var contrast by remember { mutableFloatStateOf(0f) }
    var saturation by remember { mutableFloatStateOf(0f) }
    var warmth by remember { mutableFloatStateOf(0f) }
    var fade by remember { mutableFloatStateOf(0f) }

    // Markup studio state (normalized [0..1] coordinates on the transformed image)
    var activeMarkupTool by remember { mutableStateOf(MarkupTool.PEN) }
    var markupColor by remember { mutableStateOf(Color.White) }
    var markupBrushNorm by remember { mutableFloatStateOf(0.015f) }
    var markupStrokes by remember { mutableStateOf<List<MarkupStroke>>(emptyList()) }
    var activeStrokePoints by remember { mutableStateOf<List<Offset>>(emptyList()) }
    var markupTexts by remember { mutableStateOf<List<MarkupTextOverlay>>(emptyList()) }
    var showAddTextDialog by remember { mutableStateOf(false) }

    // Depth Portrait AI state (Depth Anything V2 Tap-to-Refocus Bokeh + Color Pop)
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


    // Undo / Redo history stack (up to 30 snapshots)
    var undoStack by remember { mutableStateOf<List<EditorSnapshot>>(emptyList()) }
    var redoStack by remember { mutableStateOf<List<EditorSnapshot>>(emptyList()) }

    fun captureSnapshot(): EditorSnapshot = EditorSnapshot(
        rotationDeg = rotationDeg,
        straightenDeg = straightenDeg,
        flipH = flipH,
        flipV = flipV,
        cropLeft = cropLeft,
        cropTop = cropTop,
        cropRight = cropRight,
        cropBottom = cropBottom,
        activeAspect = activeAspect,
        activeFilter = activeFilter,
        filterStrength = filterStrength,
        exposure = exposure,
        brightness = brightness,
        contrast = contrast,
        saturation = saturation,
        warmth = warmth,
        fade = fade,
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
        flipH = snap.flipH
        flipV = snap.flipV
        cropLeft = snap.cropLeft
        cropTop = snap.cropTop
        cropRight = snap.cropRight
        cropBottom = snap.cropBottom
        activeAspect = snap.activeAspect
        activeFilter = snap.activeFilter
        filterStrength = snap.filterStrength
        exposure = snap.exposure
        brightness = snap.brightness
        contrast = snap.contrast
        saturation = snap.saturation
        warmth = snap.warmth
        fade = snap.fade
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
            undoStack = (undoStack + snap).takeLast(30)
            redoStack = emptyList()
        }
    }

    fun performUndo() {
        val prev = undoStack.lastOrNull() ?: return
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        redoStack = (redoStack + captureSnapshot()).takeLast(30)
        undoStack = undoStack.dropLast(1)
        restoreSnapshot(prev)
    }

    fun performRedo() {
        val next = redoStack.lastOrNull() ?: return
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        undoStack = (undoStack + captureSnapshot()).takeLast(30)
        redoStack = redoStack.dropLast(1)
        restoreSnapshot(next)
    }

    val isCropped = cropLeft > 0f || cropTop > 0f || cropRight < 1f || cropBottom < 1f
    val adjusted = exposure != 0f || brightness != 0f || contrast != 0f || saturation != 0f ||
        warmth != 0f || fade != 0f || localEdits.shadows != 0f || localEdits.highlights != 0f
    val cropped = rotationDeg != 0 || straightenDeg != 0f || flipH || flipV || isCropped
    val filtered = activeFilter != PhotoFilterPreset.ORIGINAL && filterStrength > 0f
    val retouched = localEdits.spots.isNotEmpty() || hasDepth || hasGlass
    val marked = markupStrokes.isNotEmpty() || markupTexts.isNotEmpty()
    val hasAnyEdits = adjusted || cropped || filtered || retouched || marked

    fun requestClose() {
        if (isSaving) return
        if (hasAnyEdits) {
            showDiscardDialog = true
        } else {
            onDismiss()
        }
    }

    BackHandler {
        if (useGlass && !isSaving) retouchTool = RetouchTool.SPOT else requestClose()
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

    // Clean up temporary cached Drive file on exit
    DisposableEffect(Unit) {
        onDispose {
            cachedDriveSourceFile?.let { runCatching { it.delete() } }
            cachedDriveSourceFile = null
        }
    }

    val base = sourceBitmap
    val transformedBitmap = androidx.compose.runtime.key(base, rotationDeg, flipH, flipV) {
        if (base == null || (rotationDeg == 0 && !flipH && !flipV)) base
        else androidx.compose.runtime.produceState<Bitmap?>(null) {
            val rotation = rotationDeg
            val h = flipH
            val v = flipV
            value = withContext(Dispatchers.Default) { applyRotateFlip(base, rotation, h, v) }
        }.value
    }
    val filterPreviewThumb = androidx.compose.runtime.produceState<Bitmap?>(null, base) {
        value = withContext(Dispatchers.Default) { base?.limitEditorSize(256) }
    }.value
    val automatic = androidx.compose.runtime.produceState<AutoTone?>(null, base) {
        value = withContext(Dispatchers.Default) { base?.autoTone() }
    }.value

    // The depth model sees only the oriented source. Keep its map across tab and tone changes.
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

    // Precomputed real pixelated mosaic preview bitmap whenever mosaic tool or strokes are present
    val hasMosaicStrokes = activeMarkupTool == MarkupTool.MOSAIC ||
        markupStrokes.any { it.tool == MarkupTool.MOSAIC }
    val mosaicPreviewBitmap = remember(transformedBitmap, hasMosaicStrokes) {
        val bmp = transformedBitmap ?: return@remember null
        if (!hasMosaicStrokes) return@remember null
        val blockScale = (min(bmp.width, bmp.height) / 36).coerceIn(10, 48)
        val tinyW = (bmp.width / blockScale).coerceAtLeast(4)
        val tinyH = (bmp.height / blockScale).coerceAtLeast(4)
        val tiny = Bitmap.createScaledBitmap(bmp, tinyW, tinyH, true)
        tiny
    }

    // Combine active Filter preset (scaled by filterStrength) + manual Adjust sliders
    fun buildCombinedColorMatrix(): AndroidColorMatrix {
        val f = activeFilter
        val s = if (f == PhotoFilterPreset.ORIGINAL) 0f else filterStrength.coerceIn(0f, 1f)
        return buildToneColorMatrix(
            exposure = (exposure + f.exposure * s).coerceIn(-1f, 1f),
            brightness = (brightness + f.brightness * s).coerceIn(-1f, 1f),
            contrast = (contrast + f.contrast * s).coerceIn(-1f, 1f),
            saturation = (saturation + f.saturation * s).coerceIn(-1f, 1f),
            warmth = (warmth + f.warmth * s).coerceIn(-1f, 1f),
            fade = (fade + f.fade * s).coerceIn(0f, 1f)
        )
    }

    val composeColorFilter = remember(
        exposure, brightness, contrast, saturation, warmth, fade,
        activeFilter, filterStrength, isComparingOriginal
    ) {
        if (isComparingOriginal) {
            null
        } else {
            val androidCm = buildCombinedColorMatrix()
            ColorFilter.colorMatrix(ColorMatrix(androidCm.array))
        }
    }

    fun applyAspectRatio(aspect: CropAspect) {
        activeAspect = aspect
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        val bmp = transformedBitmap ?: return
        val targetRatio = aspect.ratio ?: return
        val imgRatio = bmp.width.toFloat() / bmp.height.toFloat().coerceAtLeast(1f)
        val normRatio = targetRatio / imgRatio
        if (normRatio >= 1f) {
            val h = (1f / normRatio).coerceIn(0.15f, 1f)
            cropLeft = 0f
            cropRight = 1f
            cropTop = (1f - h) / 2f
            cropBottom = 1f - cropTop
        } else {
            val w = normRatio.coerceIn(0.15f, 1f)
            cropTop = 0f
            cropBottom = 1f
            cropLeft = (1f - w) / 2f
            cropRight = 1f - cropLeft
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

    fun swapAspect() {
        activeAspect = when (activeAspect) {
            CropAspect.FOUR_THREE -> CropAspect.THREE_FOUR
            CropAspect.THREE_FOUR -> CropAspect.FOUR_THREE
            CropAspect.SIXTEEN_NINE -> CropAspect.NINE_SIXTEEN
            CropAspect.NINE_SIXTEEN -> CropAspect.SIXTEEN_NINE
            else -> activeAspect
        }
    }

    fun rotateViewCw90() {
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        val oldH = flipH
        flipH = flipV
        flipV = oldH
        rotationDeg = (rotationDeg + 90) % 360
        swapAspect()
        remapTouchPoints { x, y -> (1f - y) to x }
        // Transform crop rect & markup coordinates by 90° CW: (x, y) -> (1 - y, x)
        val nl = 1f - cropBottom
        val nt = cropLeft
        val nr = 1f - cropTop
        val nb = cropRight
        cropLeft = nl.coerceIn(0f, 1f)
        cropTop = nt.coerceIn(0f, 1f)
        cropRight = nr.coerceIn(0f, 1f)
        cropBottom = nb.coerceIn(0f, 1f)
        markupStrokes = markupStrokes.map { s ->
            s.copy(points = s.points.map { p -> Offset(1f - p.y, p.x) })
        }
        markupTexts = markupTexts.map { t ->
            t.copy(normX = 1f - t.normY, normY = t.normX)
        }
    }

    fun rotateViewCcw90() {
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        val oldH = flipH
        flipH = flipV
        flipV = oldH
        rotationDeg = (rotationDeg + 270) % 360
        swapAspect()
        remapTouchPoints { x, y -> y to (1f - x) }
        // Transform crop rect & markup coordinates by 90° CCW: (x, y) -> (y, 1 - x)
        val nl = cropTop
        val nt = 1f - cropRight
        val nr = cropBottom
        val nb = 1f - cropLeft
        cropLeft = nl.coerceIn(0f, 1f)
        cropTop = nt.coerceIn(0f, 1f)
        cropRight = nr.coerceIn(0f, 1f)
        cropBottom = nb.coerceIn(0f, 1f)
        markupStrokes = markupStrokes.map { s ->
            s.copy(points = s.points.map { p -> Offset(p.y, 1f - p.x) })
        }
        markupTexts = markupTexts.map { t ->
            t.copy(normX = t.normY, normY = 1f - t.normX)
        }
    }

    fun toggleFlipH() {
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        flipH = !flipH
        straightenDeg = -straightenDeg
        remapTouchPoints { x, y -> (1f - x) to y }
        val nl = 1f - cropRight
        val nr = 1f - cropLeft
        cropLeft = nl.coerceIn(0f, 1f)
        cropRight = nr.coerceIn(0f, 1f)
        markupStrokes = markupStrokes.map { s ->
            s.copy(points = s.points.map { p -> Offset(1f - p.x, p.y) })
        }
        markupTexts = markupTexts.map { t ->
            t.copy(normX = 1f - t.normX)
        }
    }

    fun toggleFlipV() {
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        flipV = !flipV
        straightenDeg = -straightenDeg
        remapTouchPoints { x, y -> x to (1f - y) }
        val nt = 1f - cropBottom
        val nb = 1f - cropTop
        cropTop = nt.coerceIn(0f, 1f)
        cropBottom = nb.coerceIn(0f, 1f)
        markupStrokes = markupStrokes.map { s ->
            s.copy(points = s.points.map { p -> Offset(p.x, 1f - p.y) })
        }
        markupTexts = markupTexts.map { t ->
            t.copy(normY = 1f - t.normY)
        }
    }

    fun resetCropOnly() {
        cropLeft = 0f
        cropTop = 0f
        cropRight = 1f
        cropBottom = 1f
        activeAspect = CropAspect.FREE
    }

    fun resetAll() {
        pushUndoCheckpoint()
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        restoreSnapshot(EditorSnapshot())
    }

    val autoApplied = automatic != null && automatic.exposure == exposure &&
        automatic.contrast == contrast && automatic.saturation == saturation &&
        automatic.highlights == localEdits.highlights && automatic.shadows == localEdits.shadows

    fun enhance() {
        val suggestion = automatic ?: return
        if (autoApplied) return
        pushUndoCheckpoint()
        exposure = suggestion.exposure
        contrast = suggestion.contrast
        saturation = suggestion.saturation
        localEdits = localEdits.copy(shadows = suggestion.shadows, highlights = suggestion.highlights)
        activeAdjustTool = AdjustTool.EXPOSURE
    }

    fun valueForTool(tool: AdjustTool): Float = when (tool) {
        AdjustTool.EXPOSURE -> exposure
        AdjustTool.SHADOWS -> localEdits.shadows
        AdjustTool.HIGHLIGHTS -> localEdits.highlights
        AdjustTool.BRIGHTNESS -> brightness
        AdjustTool.CONTRAST -> contrast
        AdjustTool.SATURATION -> saturation
        AdjustTool.WARMTH -> warmth
        AdjustTool.FADE -> fade
    }

    fun setValueForTool(tool: AdjustTool, value: Float) {
        val clamped = if (tool == AdjustTool.FADE) value.coerceIn(0f, 1f) else value.coerceIn(-1f, 1f)
        when (tool) {
            AdjustTool.EXPOSURE -> exposure = clamped
            AdjustTool.SHADOWS -> localEdits = localEdits.copy(shadows = clamped)
            AdjustTool.HIGHLIGHTS -> localEdits = localEdits.copy(highlights = clamped)
            AdjustTool.BRIGHTNESS -> brightness = clamped
            AdjustTool.CONTRAST -> contrast = clamped
            AdjustTool.SATURATION -> saturation = clamped
            AdjustTool.WARMTH -> warmth = clamped
            AdjustTool.FADE -> fade = clamped
        }
    }

    fun saveCopy() {
        if (transformedBitmap == null || isSaving) return
        isSaving = true
        val finalMatrix = buildCombinedColorMatrix()
        val finalRotation = rotationDeg
        val finalFlipH = flipH
        val finalFlipV = flipV
        val finalStraighten = straightenDeg
        val finalStrokes = markupStrokes
        val finalTexts = markupTexts
        val finalCropLeft = cropLeft
        val finalCropTop = cropTop
        val finalCropRight = cropRight
        val finalCropBottom = cropBottom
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
                    // Preserve original EXIF metadata (camera, lens, date, GPS)
                    val offlinePath = container.offlineMediaManager.getOfflineFilePath(itemId)
                    val offlineFile = offlinePath?.takeIf { it.isNotBlank() }?.let { File(it) }?.takeIf { it.exists() }
                    val parsedLocalUri = if (isLocal && sourceUri.isNotBlank()) Uri.parse(sourceUri) else null
                    val originalExif = readOriginalExifSnapshot(
                        context = context,
                        localUri = parsedLocalUri,
                        file = offlineFile ?: driveFile
                    )

                    // Re-decode at high resolution (up to 6000px) so 12MP-24MP photos keep full detail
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
                    val baseBmp = finalEdits.render(raw, owned = hiResTransformed != null, field = finalField)
                    if (raw !== baseBmp && hiResTransformed != null) raw.recycle()
                    val bmp = if (finalPortraitBlur > 0f || finalPortraitColorPop > 0f) {
                        val map = cachedDepthForExport ?: throw IOException("Depth preview is unavailable")
                        AiCreativeBitmapRenderer.renderDepthPortraitEffect(
                            baseBmp, map, finalFocusX, finalFocusY, finalPortraitBlur, finalPortraitColorPop
                        ).also { if (baseBmp !== fallbackPreviewBmp) baseBmp.recycle() }
                    } else baseBmp

                    try {
                        // Render straight into the crop. Translation keeps all tools in full photo coordinates.
                        val leftPx = (finalCropLeft * bmp.width).roundToInt().coerceIn(0, bmp.width - 1)
                        val topPx = (finalCropTop * bmp.height).roundToInt().coerceIn(0, bmp.height - 1)
                        val wPx = ((finalCropRight - finalCropLeft) * bmp.width).roundToInt().coerceIn(1, bmp.width - leftPx)
                        val hPx = ((finalCropBottom - finalCropTop) * bmp.height).roundToInt().coerceIn(1, bmp.height - topPx)
                        val outBmp = Bitmap.createBitmap(wPx, hPx, Bitmap.Config.ARGB_8888)
                        val fullCanvas = Canvas(outBmp)
                        fullCanvas.translate(-leftPx.toFloat(), -topPx.toFloat())
                        val tonePaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
                            colorFilter = ColorMatrixColorFilter(finalMatrix)
                        }
                        if (abs(finalStraighten) > 0.05f) {
                            val fillScale = computeStraightenFillScale(
                                finalStraighten,
                                bmp.width.toFloat(),
                                bmp.height.toFloat()
                            )
                            fullCanvas.save()
                            fullCanvas.translate(bmp.width / 2f, bmp.height / 2f)
                            fullCanvas.rotate(finalStraighten)
                            fullCanvas.scale(fillScale, fillScale)
                            fullCanvas.translate(-bmp.width / 2f, -bmp.height / 2f)
                            fullCanvas.drawBitmap(bmp, 0f, 0f, tonePaint)
                            fullCanvas.restore()
                        } else {
                            fullCanvas.drawBitmap(bmp, 0f, 0f, tonePaint)
                        }

                        // 2. Bake Markup strokes (Pen, Highlighter, Mosaic pixelation censor) & Text overlays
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
                                        val drawPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                                            style = Paint.Style.STROKE
                                            color = stroke.colorArgb
                                            alpha = if (stroke.tool == MarkupTool.HIGHLIGHTER) 115 else 255
                                            strokeWidth = if (stroke.tool == MarkupTool.HIGHLIGHTER) strokePx * 2.1f else strokePx
                                            strokeCap = Paint.Cap.ROUND
                                            strokeJoin = Paint.Join.ROUND
                                        }
                                        fullCanvas.drawPath(path, drawPaint)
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

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
    ) {
        BoxWithConstraints(Modifier.fillMaxSize()) {
            val panelLimit = maxHeight * .42f
            val iconSave = maxWidth < 350.dp || density.fontScale > 1.25f
            Column(modifier = Modifier.fillMaxSize()) {
                val canSave = hasAnyEdits && transformedBitmap != null && !isSaving &&
                    (!hasDepth || depth != null) && (!hasGlass || orientedField != null)
                Row(
                    Modifier.fillMaxWidth().statusBarsPadding().padding(horizontal = 4.dp, vertical = 2.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    EditorAction(Icons.Rounded.Close, "Cancel", !isSaving, ::requestClose)
                    EditorAction(Icons.AutoMirrored.Rounded.Undo, "Undo", undoStack.isNotEmpty(), ::performUndo)
                    EditorAction(Icons.AutoMirrored.Rounded.Redo, "Redo", redoStack.isNotEmpty(), ::performRedo)
                    EditorAction(Icons.Rounded.Refresh, "Reset all edits", hasAnyEdits, ::resetAll)
                    Box(
                        Modifier.size(48.dp)
                            .semantics {
                                contentDescription = "Hold to compare with original"
                                if (hasAnyEdits) onClick("Preview original for two seconds") {
                                    scope.launch {
                                        isComparingOriginal = true
                                        kotlinx.coroutines.delay(2000)
                                        isComparingOriginal = false
                                    }
                                    true
                                }
                            }
                            .pointerInput(hasAnyEdits) {
                                if (hasAnyEdits) detectTapGestures(onPress = {
                                    isComparingOriginal = true
                                    try { tryAwaitRelease() } finally { isComparingOriginal = false }
                                })
                            },
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(Icons.Rounded.Compare, null, tint = when {
                            isComparingOriginal -> accentColor
                            hasAnyEdits -> Color.White
                            else -> Color(0xFF626A75)
                        })
                    }
                    Spacer(Modifier.weight(1f))
                    Box(Modifier.height(48.dp).clip(CircleShape)
                        .clickable(enabled = canSave, role = Role.Button, onClick = ::saveCopy)
                        .padding(vertical = 5.dp).background(if (canSave) accentColor else EditorSurface, CircleShape)
                        .padding(horizontal = 12.dp), contentAlignment = Alignment.Center) {
                        val ink = if (canSave) EditorSurface else EditorMuted
                        if (iconSave) Icon(Icons.Rounded.Save, "Save copy", tint = ink)
                        else Text("Save copy", color = ink, maxLines = 1, fontSize = 13.sp, fontWeight = FontWeight.Bold)
                    }
                }

                // 2. Full-Bleed Darkroom Canvas
                var viewportSize by remember { mutableStateOf(IntSize.Zero) }

                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .padding(horizontal = 8.dp, vertical = 6.dp)
                        .pointerInput(activeTab, hasAnyEdits) {
                            if (hasAnyEdits && (activeTab == EditorTab.ADJUST || activeTab == EditorTab.FILTERS)) {
                                detectTapGestures(onPress = {
                                    isComparingOriginal = true
                                    try { tryAwaitRelease() } finally { isComparingOriginal = false }
                                })
                            }
                        }
                        .onSizeChanged { viewportSize = it },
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
                                hasDepth -> portraitPreview ?: working ?: transformedBitmap
                                else -> working ?: transformedBitmap
                            }
                            val imgRect = remember(viewportSize, activeBmp.width, activeBmp.height) {
                                computeFittedRect(viewportSize, activeBmp.width, activeBmp.height)
                            }
                            val liveStraighten = if (isComparingOriginal) 0f else straightenDeg
                            val liveFillScale = remember(liveStraighten, activeBmp.width, activeBmp.height) {
                                computeStraightenFillScale(liveStraighten, activeBmp.width.toFloat(), activeBmp.height.toFloat())
                            }
                            val textMeasurer = rememberTextMeasurer()

                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .graphicsLayer { clip = true }
                            ) {
                                // Clip straightened preview strictly to the image rect so corners never bleed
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
                                        Image(
                                            bitmap = activeBmp.asImageBitmap(),
                                            contentDescription = displayName,
                                            contentScale = ContentScale.FillBounds,
                                            colorFilter = composeColorFilter,
                                            modifier = Modifier
                                                .fillMaxSize()
                                                .graphicsLayer {
                                                    rotationZ = liveStraighten
                                                    scaleX = liveFillScale
                                                    scaleY = liveFillScale
                                                }
                                        )
                                    }
                                }

                                val mode = retouchTool.mode
                                if (!isComparingOriginal && activeTab == EditorTab.RETOUCH && mode != null &&
                                    imgRect.width > 10f && imgRect.height > 10f) {
                                    val size = if (mode == RetouchMode.HEAL) spotSize else glareSize
                                    val strength = if (mode == RetouchMode.HEAL) spotStrength else glareStrength
                                    val allowed = Rect(imgRect.left + cropLeft * imgRect.width, imgRect.top + cropTop * imgRect.height,
                                        imgRect.left + cropRight * imgRect.width, imgRect.top + cropBottom * imgRect.height)
                                    SpotOverlay(activeBmp, imgRect, allowed, liveStraighten, composeColorFilter, size) { x, y ->
                                        pushUndoCheckpoint()
                                        localEdits = localEdits.copy(spots = localEdits.spots + Spot(mode, x, y, size, strength))
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    }
                                }
                                if (!isComparingOriginal && useDepth && depth != null && imgRect.width > 10f && imgRect.height > 10f) {
                                    ComposeCanvas(
                                        modifier = Modifier
                                            .fillMaxSize()
                                            .pointerInput(imgRect, liveStraighten, retouchTool) {
                                                detectTapGestures { tap ->
                                                    if (tap.x in imgRect.left..imgRect.right && tap.y in imgRect.top..imgRect.bottom) {
                                                        pushUndoCheckpoint()
                                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                        val (x, y) = photoPoint((tap.x - imgRect.left) / imgRect.width,
                                                            (tap.y - imgRect.top) / imgRect.height, imgRect.width, imgRect.height, liveStraighten)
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

                                // Live Markup Layer (Pen / Marker / True Pixelated Mosaic preview / Draggable Text overlays)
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
                                                            style = Stroke(
                                                                width = widthPx * 2.1f,
                                                                cap = StrokeCap.Round,
                                                                join = StrokeJoin.Round
                                                            )
                                                        )
                                                    }
                                                    else -> {
                                                        drawPath(
                                                            path = path,
                                                            color = Color(stroke.colorArgb),
                                                            style = Stroke(
                                                                width = widthPx,
                                                                cap = StrokeCap.Round,
                                                                join = StrokeJoin.Round
                                                            )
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
                                                style = TextStyle(
                                                    color = Color(t.colorArgb),
                                                    fontSize = textSp,
                                                    fontWeight = FontWeight.Bold
                                                )
                                            )
                                            val cx = imgRect.left + t.normX * imgRect.width - measured.size.width / 2f
                                            val cy = imgRect.top + t.normY * imgRect.height - measured.size.height / 2f
                                            drawRoundRect(
                                                color = Color.Black.copy(alpha = 0.43f),
                                                topLeft = Offset(cx - padH, cy - padV),
                                                size = Size(measured.size.width + padH * 2f, measured.size.height + padV * 2f),
                                                cornerRadius = CornerRadius(cornerR, cornerR)
                                            )
                                            drawText(
                                                textLayoutResult = measured,
                                                topLeft = Offset(cx, cy)
                                            )
                                        }
                                    }
                                }

                                if (useGlass && !isComparingOriginal && reflection != null && glassMode != GlassMode.VIEW &&
                                    imgRect.width > 10f && imgRect.height > 10f) {
                                    val crop = Rect(imgRect.left + cropLeft * imgRect.width, imgRect.top + cropTop * imgRect.height,
                                        imgRect.left + cropRight * imgRect.width, imgRect.top + cropBottom * imgRect.height)
                                    GlassOverlay(transformedBitmap, imgRect, crop, liveStraighten, glassMode, glassSize) { stroke ->
                                        val current = localEdits.glass
                                        if (!stroke.restore || current.amount > 0f) {
                                            pushUndoCheckpoint()
                                            val next = current.paint(stroke)
                                            localEdits = localEdits.copy(glass = next.copy(amount = next.amount.takeIf { it > 0f } ?: 1f))
                                        }
                                    }
                                }
                                // Non-interactive darkened crop preview mask on Adjust/Filters/Markup tabs so preview matches export
                                if (!isComparingOriginal && activeTab != EditorTab.CROP && isCropped &&
                                    imgRect.width > 10f && imgRect.height > 10f
                                ) {
                                    ComposeCanvas(modifier = Modifier.fillMaxSize()) {
                                        val l = imgRect.left + cropLeft * imgRect.width
                                        val t = imgRect.top + cropTop * imgRect.height
                                        val r = imgRect.left + cropRight * imgRect.width
                                        val b = imgRect.top + cropBottom * imgRect.height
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

                            // Floating "ORIGINAL" pill badge when user holds Compare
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
                                    color = Color.Black.copy(alpha = 0.68f),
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

                            // Apple / Samsung Crop Overlay with Dynamic Rule-of-Thirds & Aspect Ratio Lock
                            if (!isComparingOriginal && activeTab == EditorTab.CROP && imgRect.width > 10f && imgRect.height > 10f) {
                                var activeHandle by remember { mutableStateOf<CropHandle?>(null) }
                                val gridAlpha by animateFloatAsState(
                                    targetValue = if (activeHandle != null) 0.52f else 0.18f,
                                    animationSpec = tween(180),
                                    label = "cropGridAlpha"
                                )
                                val hitRadiusPx = with(density) { 28.dp.toPx() }
                                val imgRatio = activeBmp.width.toFloat() / activeBmp.height.toFloat().coerceAtLeast(1f)

                                ComposeCanvas(
                                    modifier = Modifier
                                        .fillMaxSize()
                                        .pointerInput(imgRect, activeAspect, imgRatio, hitRadiusPx) {
                                            val normRatio = activeAspect.ratio?.let { it / imgRatio }
                                            detectDragGestures(
                                                onDragStart = { pos ->
                                                    val l = imgRect.left + cropLeft * imgRect.width
                                                    val t = imgRect.top + cropTop * imgRect.height
                                                    val r = imgRect.left + cropRight * imgRect.width
                                                    val b = imgRect.top + cropBottom * imgRect.height
                                                    activeHandle = when {
                                                        (pos - Offset(l, t)).getDistance() < hitRadiusPx -> CropHandle.TOP_LEFT
                                                        (pos - Offset(r, t)).getDistance() < hitRadiusPx -> CropHandle.TOP_RIGHT
                                                        (pos - Offset(l, b)).getDistance() < hitRadiusPx -> CropHandle.BOTTOM_LEFT
                                                        (pos - Offset(r, b)).getDistance() < hitRadiusPx -> CropHandle.BOTTOM_RIGHT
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
                                                    val dx = drag.x / imgRect.width
                                                    val dy = drag.y / imgRect.height
                                                    val minSize = 0.14f
                                                    if (handle == CropHandle.MOVE) {
                                                        val w = cropRight - cropLeft
                                                        val h = cropBottom - cropTop
                                                        val nl = (cropLeft + dx).coerceIn(0f, 1f - w)
                                                        val nt = (cropTop + dy).coerceIn(0f, 1f - h)
                                                        cropLeft = nl
                                                        cropRight = nl + w
                                                        cropTop = nt
                                                        cropBottom = nt + h
                                                    } else if (normRatio == null) {
                                                        when (handle) {
                                                            CropHandle.TOP_LEFT -> {
                                                                cropLeft = (cropLeft + dx).coerceIn(0f, cropRight - minSize)
                                                                cropTop = (cropTop + dy).coerceIn(0f, cropBottom - minSize)
                                                            }
                                                            CropHandle.TOP_RIGHT -> {
                                                                cropRight = (cropRight + dx).coerceIn(cropLeft + minSize, 1f)
                                                                cropTop = (cropTop + dy).coerceIn(0f, cropBottom - minSize)
                                                            }
                                                            CropHandle.BOTTOM_LEFT -> {
                                                                cropLeft = (cropLeft + dx).coerceIn(0f, cropRight - minSize)
                                                                cropBottom = (cropBottom + dy).coerceIn(cropTop + minSize, 1f)
                                                            }
                                                            CropHandle.BOTTOM_RIGHT -> {
                                                                cropRight = (cropRight + dx).coerceIn(cropLeft + minSize, 1f)
                                                                cropBottom = (cropBottom + dy).coerceIn(cropTop + minSize, 1f)
                                                            }
                                                        }
                                                    } else {
                                                        // Enforce locked aspect ratio relative to the opposite anchored corner
                                                        fun fitConstrained(desiredW: Float, maxW: Float, maxH: Float): Pair<Float, Float> {
                                                            val capW = min(maxW, maxH * normRatio)
                                                            val minW = maxOf(minSize, minSize * normRatio).coerceAtMost(capW)
                                                            val w = desiredW.coerceIn(minW, capW)
                                                            val h = (w / normRatio).coerceIn(minSize.coerceAtMost(maxH), maxH)
                                                            return w to h
                                                        }
                                                        when (handle) {
                                                            CropHandle.TOP_LEFT -> {
                                                                val desiredW = if (abs(dx) >= abs(dy)) {
                                                                    cropRight - (cropLeft + dx)
                                                                } else {
                                                                    (cropBottom - (cropTop + dy)) * normRatio
                                                                }
                                                                val (w, h) = fitConstrained(desiredW, cropRight, cropBottom)
                                                                cropLeft = (cropRight - w).coerceIn(0f, cropRight)
                                                                cropTop = (cropBottom - h).coerceIn(0f, cropBottom)
                                                            }
                                                            CropHandle.TOP_RIGHT -> {
                                                                val desiredW = if (abs(dx) >= abs(dy)) {
                                                                    (cropRight + dx) - cropLeft
                                                                } else {
                                                                    (cropBottom - (cropTop + dy)) * normRatio
                                                                }
                                                                val (w, h) = fitConstrained(desiredW, 1f - cropLeft, cropBottom)
                                                                cropRight = (cropLeft + w).coerceIn(cropLeft, 1f)
                                                                cropTop = (cropBottom - h).coerceIn(0f, cropBottom)
                                                            }
                                                            CropHandle.BOTTOM_LEFT -> {
                                                                val desiredW = if (abs(dx) >= abs(dy)) {
                                                                    cropRight - (cropLeft + dx)
                                                                } else {
                                                                    ((cropBottom + dy) - cropTop) * normRatio
                                                                }
                                                                val (w, h) = fitConstrained(desiredW, cropRight, 1f - cropTop)
                                                                cropLeft = (cropRight - w).coerceIn(0f, cropRight)
                                                                cropBottom = (cropTop + h).coerceIn(cropTop, 1f)
                                                            }
                                                            CropHandle.BOTTOM_RIGHT -> {
                                                                val desiredW = if (abs(dx) >= abs(dy)) {
                                                                    (cropRight + dx) - cropLeft
                                                                } else {
                                                                    ((cropBottom + dy) - cropTop) * normRatio
                                                                }
                                                                val (w, h) = fitConstrained(desiredW, 1f - cropLeft, 1f - cropTop)
                                                                cropRight = (cropLeft + w).coerceIn(cropLeft, 1f)
                                                                cropBottom = (cropTop + h).coerceIn(cropTop, 1f)
                                                            }
                                                        }
                                                    }
                                                }
                                            )
                                        }
                                ) {
                                    val l = imgRect.left + cropLeft * imgRect.width
                                    val t = imgRect.top + cropTop * imgRect.height
                                    val r = imgRect.left + cropRight * imgRect.width
                                    val b = imgRect.top + cropBottom * imgRect.height
                                    val scrim = Color.Black.copy(alpha = 0.62f)

                                    drawRect(scrim, Offset(imgRect.left, imgRect.top), Size(imgRect.width, (t - imgRect.top).coerceAtLeast(0f)))
                                    drawRect(scrim, Offset(imgRect.left, b), Size(imgRect.width, (imgRect.bottom - b).coerceAtLeast(0f)))
                                    drawRect(scrim, Offset(imgRect.left, t), Size((l - imgRect.left).coerceAtLeast(0f), (b - t).coerceAtLeast(0f)))
                                    drawRect(scrim, Offset(r, t), Size((imgRect.right - r).coerceAtLeast(0f), (b - t).coerceAtLeast(0f)))

                                    val w = r - l
                                    val h = b - t
                                    drawRect(Color.White.copy(alpha = 0.9f), Offset(l, t), Size(w, h), style = Stroke(width = 1.4.dp.toPx()))
                                    val thirdColor = Color.White.copy(alpha = gridAlpha)
                                    val thirdStroke = 0.75.dp.toPx()
                                    drawLine(thirdColor, Offset(l + w / 3f, t), Offset(l + w / 3f, b), thirdStroke)
                                    drawLine(thirdColor, Offset(l + 2f * w / 3f, t), Offset(l + 2f * w / 3f, b), thirdStroke)
                                    drawLine(thirdColor, Offset(l, t + h / 3f), Offset(r, t + h / 3f), thirdStroke)
                                    drawLine(thirdColor, Offset(l, t + 2f * h / 3f), Offset(r, t + 2f * h / 3f), thirdStroke)

                                    // Sleek rounded L-bracket handles
                                    val cornerLen = 22.dp.toPx()
                                    val cornerStroke = 3.5.dp.toPx()
                                    drawLine(Color.White, Offset(l, t), Offset(l + cornerLen, t), cornerStroke, StrokeCap.Round)
                                    drawLine(Color.White, Offset(l, t), Offset(l, t + cornerLen), cornerStroke, StrokeCap.Round)
                                    drawLine(Color.White, Offset(r, t), Offset(r - cornerLen, t), cornerStroke, StrokeCap.Round)
                                    drawLine(Color.White, Offset(r, t), Offset(r, t + cornerLen), cornerStroke, StrokeCap.Round)
                                    drawLine(Color.White, Offset(l, b), Offset(l + cornerLen, b), cornerStroke, StrokeCap.Round)
                                    drawLine(Color.White, Offset(l, b), Offset(l, b - cornerLen), cornerStroke, StrokeCap.Round)
                                    drawLine(Color.White, Offset(r, b), Offset(r - cornerLen, b), cornerStroke, StrokeCap.Round)
                                    drawLine(Color.White, Offset(r, b), Offset(r, b - cornerLen), cornerStroke, StrokeCap.Round)
                                }
                            }
                        }
                    }
                }

                val isSpot = retouchTool == RetouchTool.SPOT
                val isBlur = retouchTool == RetouchTool.BLUR
                Column(Modifier.fillMaxWidth().background(EditorSurface).navigationBarsPadding()) {
                    // Keep the photo still when switching tools. Short windows can scroll the controls.
                    Box(
                        Modifier.fillMaxWidth().heightIn(max = panelLimit)
                            .verticalScroll(rememberScrollState()).heightIn(min = 160.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
                            when (activeTab) {
                                EditorTab.ADJUST -> {
                                    val tool = activeAdjustTool
                                    EditorSlider(tool.label, valueForTool(tool),
                                        range = if (tool == AdjustTool.FADE) 0f..1f else -1f..1f,
                                        checkpoint = ::pushUndoCheckpoint) { setValueForTool(tool, it) }
                                    LazyRow(contentPadding = PaddingValues(horizontal = 8.dp),
                                        horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                        item {
                                            ToolButton("Auto", Icons.Rounded.AutoAwesome, autoApplied, Modifier.width(64.dp)) {
                                                enhance()
                                            }
                                        }
                                        items(AdjustTool.entries) { adjustment ->
                                            ToolButton(adjustment.label, adjustment.icon, adjustment == activeAdjustTool,
                                                Modifier.widthIn(min = 72.dp).padding(horizontal = 4.dp),
                                                changed = valueForTool(adjustment) != 0f) {
                                                activeAdjustTool = adjustment
                                            }
                                        }
                                    }
                                }
                                EditorTab.CROP -> {
                                    EditorSlider("Straighten", straightenDeg, -45f..45f, step = .1f,
                                        degrees = true, compact = true, checkpoint = ::pushUndoCheckpoint) { straightenDeg = it }
                                    LazyRow(Modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 8.dp),
                                        horizontalArrangement = Arrangement.spacedBy(4.dp, Alignment.CenterHorizontally),
                                        verticalAlignment = Alignment.CenterVertically) {
                                        item { EditorAction(Icons.Rounded.Rotate90DegreesCcw, "Rotate left", onClick = ::rotateViewCcw90) }
                                        item { EditorAction(Icons.Rounded.Rotate90DegreesCw, "Rotate right", onClick = ::rotateViewCw90) }
                                        item { EditorChip("Mirror", flipH, onClick = ::toggleFlipH) }
                                        item { EditorChip("Flip", flipV, onClick = ::toggleFlipV) }
                                        item {
                                            EditorAction(Icons.Rounded.Refresh, "Reset crop and straighten", isCropped || straightenDeg != 0f) {
                                                pushUndoCheckpoint()
                                                resetCropOnly()
                                                straightenDeg = 0f
                                            }
                                        }
                                    }
                                    LazyRow(Modifier.fillMaxWidth(), contentPadding = PaddingValues(horizontal = 8.dp),
                                        horizontalArrangement = Arrangement.spacedBy(4.dp, Alignment.CenterHorizontally)) {
                                        items(CropAspect.entries) { aspect ->
                                            EditorChip(aspect.label, activeAspect == aspect) {
                                                pushUndoCheckpoint()
                                                applyAspectRatio(aspect)
                                            }
                                        }
                                    }
                                }
                                EditorTab.RETOUCH -> {
                                    if (useGlass && base != null) {
                                        ReflectionControls(
                                            source = base, models = container.aiModelPackManager, analyzed = reflection != null,
                                            selection = localEdits.glass, mode = glassMode, brushSize = glassSize,
                                            onMode = { glassMode = it }, onSize = { glassSize = it },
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
                                        LazyRow(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
                                            contentPadding = PaddingValues(horizontal = 8.dp)) {
                                            items(tools) { tool ->
                                                EditorChip(tool.title, tool == retouchTool,
                                                    icon = if (tool == RetouchTool.GLASS) tool.icon else null) { retouchTool = tool }
                                            }
                                        }
                                        if (!useDepth) {
                                            EditorSlider("Size", if (isSpot) spotSize else glareSize,
                                                range = if (isSpot) .01f..0.12f else .04f..0.45f,
                                                step = .005f, compact = true) {
                                                if (isSpot) spotSize = it else glareSize = it
                                            }
                                            EditorSlider("Strength", if (isSpot) spotStrength else glareStrength,
                                                range = .05f..1f, compact = true) {
                                                if (isSpot) spotStrength = it else glareStrength = it
                                            }
                                            Text(if (isSpot) "Tap a blemish or drag to aim, then release."
                                                 else "Tap bright glare to soften it. Drag to aim.",
                                                color = EditorMuted, fontSize = 12.sp, lineHeight = 16.sp)
                                        } else if (depth == null) {
                                            if (depthFailed) {
                                                Text("Couldn’t map depth. Select Heal, then try again.", color = EditorMuted, fontSize = 13.sp)
                                            } else {
                                                CircularProgressIndicator(Modifier.size(24.dp), color = accentColor)
                                                Text("Finding scene depth…", color = EditorMuted, fontSize = 13.sp)
                                            }
                                        } else {
                                            EditorSlider(if (isBlur) "Background blur" else "Color pop",
                                                if (isBlur) portraitBlur else portraitColorPop, 0f..1f,
                                                checkpoint = ::pushUndoCheckpoint) {
                                                if (isBlur) portraitBlur = it else portraitColorPop = it
                                            }
                                            Text("Tap the photo to set focus.", color = EditorMuted, fontSize = 12.sp, lineHeight = 16.sp)
                                        }
                                    }
                                }
                                EditorTab.FILTERS -> {
                                    if (activeFilter == PhotoFilterPreset.ORIGINAL) {
                                        Text("Choose a filter to adjust its strength", color = EditorMuted,
                                            fontSize = 13.sp, modifier = Modifier.padding(vertical = 14.dp))
                                    } else {
                                        EditorSlider("Strength", filterStrength, 0f..1f, reset = 1f,
                                            compact = true, checkpoint = ::pushUndoCheckpoint) { filterStrength = it }
                                    }
                                    LazyRow(contentPadding = PaddingValues(horizontal = 12.dp),
                                        horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                        items(PhotoFilterPreset.entries) { preset ->
                                            val selected = activeFilter == preset
                                            val previewFilter = remember(preset) {
                                                val cm = buildToneColorMatrix(preset.exposure, preset.brightness, preset.contrast,
                                                    preset.saturation, preset.warmth, preset.fade)
                                                ColorFilter.colorMatrix(ColorMatrix(cm.array))
                                            }
                                            Column(Modifier.selectable(selected, role = Role.Tab) {
                                                if (!selected) {
                                                    pushUndoCheckpoint()
                                                    activeFilter = preset
                                                    if (filterStrength == 0f) filterStrength = 1f
                                                }
                                            }, horizontalAlignment = Alignment.CenterHorizontally) {
                                                val shape = RoundedCornerShape(14.dp)
                                                filterPreviewThumb?.let {
                                                    Image(it.asImageBitmap(), null, Modifier.size(74.dp).clip(shape)
                                                        .border(2.dp, if (selected) accentColor else Color.Transparent, shape),
                                                        contentScale = ContentScale.Crop, colorFilter = previewFilter)
                                                }
                                                Text(preset.label, fontSize = 12.sp, color = if (selected) accentColor else EditorMuted)
                                            }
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
                                        EditorSlider("Size", markupBrushNorm, .005f..0.08f, step = .005f,
                                            compact = true) { markupBrushNorm = it }
                                    }
                                    if (activeMarkupTool != MarkupTool.MOSAIC) {
                                        val colors = remember { listOf("White" to Color.White, "Black" to Color.Black,
                                            "Red" to Color(0xFFFF4D5E), "Gold" to Color(0xFFFFD54F),
                                            "Blue" to Color(0xFF40C4FF), "Mint" to Color(0xFF69F0AE)) }
                                        LazyRow {
                                            items(colors) { (label, color) ->
                                                Box(Modifier.size(48.dp).clip(CircleShape)
                                                    .semantics { contentDescription = label }
                                                    .selectable(markupColor == color, role = Role.RadioButton) { markupColor = color }
                                                    .padding(6.dp).border(2.dp, if (markupColor == color) accentColor else Color.Transparent, CircleShape)
                                                    .padding(5.dp).background(color, CircleShape))
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Row(Modifier.fillMaxWidth().background(Color(0xFF0D1015)).padding(vertical = 4.dp)) {
                        EditorTab.entries.forEach { tab ->
                            val changed = when (tab) {
                                EditorTab.ADJUST -> adjusted
                                EditorTab.CROP -> cropped
                                EditorTab.RETOUCH -> retouched
                                EditorTab.FILTERS -> filtered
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
            Box(Modifier.fillMaxSize().background(Color.Black.copy(.62f)).pointerInput(Unit) {
                awaitPointerEventScope {
                    while (true) awaitPointerEvent().changes.forEach { it.consume() }
                }
            }, contentAlignment = Alignment.Center) {
                CircularProgressIndicator(color = accentColor)
            }
        }

        LuminaSnackbarHost(
            hostState = snackbarHostState,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .navigationBarsPadding()
                .padding(bottom = 140.dp)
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
                style = MaterialTheme.typography.titleMedium.copy(
                    fontSize = 18.sp,
                    fontWeight = FontWeight.SemiBold
                ),
                color = Color.White
            )
            OutlinedTextField(
                value = textInput,
                onValueChange = { textInput = it },
                placeholder = {
                    Text(
                        text = "Type caption (drag to move on photo)",
                        color = Color.White.copy(alpha = 0.50f)
                    )
                },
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

    if (showDiscardDialog) {
        LuminaHyperModalDialog(
            onDismissRequest = { showDiscardDialog = false },
            containerColor = Color(0xFF181A22),
            borderColor = Color.White.copy(alpha = 0.13f)
        ) { dismissSmooth ->
            Text(
                text = "Discard changes?",
                style = MaterialTheme.typography.titleMedium.copy(
                    fontSize = 18.sp,
                    fontWeight = FontWeight.SemiBold
                ),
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

private fun buildToneColorMatrix(
    exposure: Float,
    brightness: Float,
    contrast: Float,
    saturation: Float,
    warmth: Float,
    fade: Float
): AndroidColorMatrix {
    val result = AndroidColorMatrix()

    // 1. Saturation (0..2)
    val sat = AndroidColorMatrix().apply { setSaturation((1f + saturation).coerceIn(0f, 2f)) }
    result.postConcat(sat)

    // 2. Exposure multiplier (multiplicative gain, photographic feel)
    if (abs(exposure) > 0.005f) {
        val gain = (1f + exposure * 0.55f).coerceIn(0.45f, 1.75f)
        result.postConcat(
            AndroidColorMatrix(
                floatArrayOf(
                    gain, 0f, 0f, 0f, 0f,
                    0f, gain, 0f, 0f, 0f,
                    0f, 0f, gain, 0f, 0f,
                    0f, 0f, 0f, 1f, 0f
                )
            )
        )
    }

    // 3. Contrast & Brightness
    val c = (1f + contrast * 0.7f).coerceIn(0.3f, 2.0f)
    val translate = (-0.5f * c + 0.5f) * 255f + brightness * 85f
    result.postConcat(
        AndroidColorMatrix(
            floatArrayOf(
                c, 0f, 0f, 0f, translate,
                0f, c, 0f, 0f, translate,
                0f, 0f, c, 0f, translate,
                0f, 0f, 0f, 1f, 0f
            )
        )
    )

    // 4. Warmth (white-balance shift)
    if (abs(warmth) > 0.005f) {
        result.postConcat(
            AndroidColorMatrix(
                floatArrayOf(
                    1f + warmth * 0.16f, 0f, 0f, 0f, warmth * 12f,
                    0f, 1f + warmth * 0.04f, 0f, 0f, 0f,
                    0f, 0f, 1f - warmth * 0.16f, 0f, -warmth * 12f,
                    0f, 0f, 0f, 1f, 0f
                )
            )
        )
    }

    // 5. Film Fade (lifts black point softly like Apple / VSCO Matte)
    if (fade > 0.005f) {
        val f = fade.coerceIn(0f, 1f)
        val scale = 1f - f * 0.22f
        val lift = f * 42f
        result.postConcat(
            AndroidColorMatrix(
                floatArrayOf(
                    scale, 0f, 0f, 0f, lift,
                    0f, scale, 0f, 0f, lift,
                    0f, 0f, scale, 0f, lift,
                    0f, 0f, 0f, 1f, 0f
                )
            )
        )
    }

    return result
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

            // Restore original EXIF tags (date, camera, GPS) with normalized orientation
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
