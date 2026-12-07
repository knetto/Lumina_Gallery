package com.luminagallery.drive.ui.screens.stories

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.SwapHoriz
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import com.luminagallery.drive.LocalAppContainer
import com.luminagallery.drive.data.repository.MagicEditRenderOptions
import com.luminagallery.drive.domain.model.MagicEditFrame
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.StoryLook
import com.luminagallery.drive.domain.model.StoryMagicEdit
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

/**
 * Interactive Magic Edit Studio for auto-styled day & trip edits:
 *  - Draggable Before / After split curtain slider + press-and-hold Original peek
 *  - Live 8-Look photographic grading carousel with real thumbnails of this photo
 *  - 5 Editorial Frames (Clean, Polaroid, 35mm Film, Gallery Mat, Cinema 21:9) + Date/Place Stamp
 *  - Full-resolution export to Pictures/LuminaGallery, Android Share, or handoff to Darkroom Editor
 */
@Composable
internal fun MagicEditStudioDialog(
    edit: StoryMagicEdit,
    isUnmeteredWifi: Boolean,
    onOpenInFullEditor: ((MediaItem) -> Unit)? = null,
    onCompletedMessage: (String) -> Unit,
    onDismiss: () -> Unit
) {
    val container = LocalAppContainer.current
    val context = LocalContext.current
    val haptic = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()

    var look by remember(edit.id) { mutableStateOf(edit.look) }
    var frame by remember(edit.id) { mutableStateOf(edit.frame) }
    var intensity by remember(edit.id) { mutableFloatStateOf(edit.intensity) }
    var showStamp by remember(edit.id) { mutableStateOf(edit.showDateStamp) }
    var compareSplitMode by remember(edit.id) { mutableStateOf(edit.frame == MagicEditFrame.NONE) }
    var splitFraction by remember(edit.id) { mutableFloatStateOf(0.50f) }
    var isHoldingOriginal by remember(edit.id) { mutableStateOf(false) }
    var isExporting by remember { mutableStateOf(false) }
    val studioReveal = remember(edit.id) { Animatable(0f) }
    var isDismissing by remember(edit.id) { mutableStateOf(false) }

    LaunchedEffect(edit.id) {
        studioReveal.snapTo(0f)
        studioReveal.animateTo(1f, tween(270, easing = OneUiMotion.MorphOpenEasing))
    }

    fun dismissSmooth() {
        if (isExporting || isDismissing) return
        isDismissing = true
        scope.launch {
            studioReveal.animateTo(0f, tween(200, easing = OneUiMotion.MorphCloseEasing))
            onDismiss()
        }
    }

    val activeAccent by animateColorAsState(
        targetValue = Color(look.accentArgb),
        animationSpec = tween(260),
        label = "magicAccent"
    )

    fun exportEdit(saveToGallery: Boolean) {
        if (isExporting) return
        isExporting = true
        scope.launch {
            container.collagePdfCreator.renderMagicEdit(
                item = edit.item,
                options = MagicEditRenderOptions(
                    look = look,
                    intensity = intensity,
                    frame = frame,
                    showDateStamp = showStamp,
                    stampText = edit.stampText
                ),
                saveToGallery = saveToGallery
            ).onSuccess { uri ->
                isExporting = false
                if (saveToGallery) {
                    container.localMediaRepository.notifyPermissionChanged()
                    onCompletedMessage("Saved stylized edit to Pictures/LuminaGallery")
                    dismissSmooth()
                } else {
                    shareSingleUri(context, uri, "image/jpeg")
                }
            }.onFailure { err ->
                isExporting = false
                onCompletedMessage(err.localizedMessage ?: "Couldn't export stylized edit")
            }
        }
    }

    Dialog(
        onDismissRequest = { dismissSmooth() },
        properties = DialogProperties(
            usePlatformDefaultWidth = false,
            decorFitsSystemWindows = false,
            dismissOnBackPress = !isExporting,
            dismissOnClickOutside = false
        )
    ) {
        val dialogView = LocalView.current
        SideEffect {
            (dialogView.parent as? DialogWindowProvider)?.window?.setDimAmount(0f)
        }
        BackHandler(enabled = !isExporting && !isDismissing) {
            dismissSmooth()
        }
        val reveal = studioReveal.value.coerceIn(0f, 1f)
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black.copy(alpha = 0.72f * reveal))
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        val s = 0.92f + 0.08f * reveal
                        scaleX = s
                        scaleY = s
                        alpha = reveal
                        val cornerPx = (26.dp.toPx() * (1f - reveal)).coerceAtLeast(0f)
                        if (cornerPx > 0.5f) {
                            clip = true
                            shape = RoundedCornerShape(cornerPx)
                        }
                    }
                    .background(Color(0xFF07070A))
            ) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(360.dp)
                        .background(
                            Brush.verticalGradient(
                                colors = listOf(activeAccent.copy(alpha = 0.28f), Color.Transparent)
                            )
                        )
                )

                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .statusBarsPadding()
                        .navigationBarsPadding()
                ) {
                    // Top Bar
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 10.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        IconButton(onClick = { dismissSmooth() }) {
                        Icon(Icons.Rounded.Close, contentDescription = "Close", tint = Color.White)
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = edit.title,
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                            color = Color.White,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = "${look.label} · ${frame.label}",
                            style = MaterialTheme.typography.labelSmall,
                            color = activeAccent
                        )
                    }

                    if (onOpenInFullEditor != null) {
                        IconButton(
                            enabled = !isExporting,
                            onClick = {
                                onDismiss()
                                onOpenInFullEditor(edit.item)
                            }
                        ) {
                            Icon(
                                Icons.Rounded.Edit,
                                contentDescription = "Open full editor",
                                tint = Color.White
                            )
                        }
                    }

                    IconButton(
                        enabled = !isExporting,
                        onClick = { exportEdit(saveToGallery = false) }
                    ) {
                        Icon(Icons.Rounded.Share, contentDescription = "Share edit", tint = Color.White)
                    }

                    Spacer(Modifier.width(4.dp))

                    Surface(
                        shape = RoundedCornerShape(50),
                        color = activeAccent,
                        modifier = Modifier.oneUiClickable(enabled = !isExporting) {
                            exportEdit(saveToGallery = true)
                        }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            if (isExporting) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(14.dp),
                                    strokeWidth = 2.dp,
                                    color = Color.Black
                                )
                            } else {
                                Icon(
                                    Icons.Rounded.Download,
                                    contentDescription = null,
                                    tint = Color.Black,
                                    modifier = Modifier.size(16.dp)
                                )
                            }
                            Text(
                                text = if (isExporting) "Saving" else "Save",
                                color = Color.Black,
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold)
                            )
                        }
                    }
                }

                // Live Preview Stage (with Before/After Split Curtain OR Framed Print Preview!)
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .padding(horizontal = 20.dp, vertical = 8.dp),
                    contentAlignment = Alignment.Center
                ) {
                    val photoAspect = edit.item.aspectRatio.coerceIn(0.62f, 1.55f)
                    if (compareSplitMode) {
                        SplitBeforeAfterPhotoStage(
                            item = edit.item,
                            aspectRatio = photoAspect,
                            look = look,
                            intensity = intensity,
                            splitFraction = splitFraction,
                            onSplitChange = { splitFraction = it },
                            isUnmeteredWifi = isUnmeteredWifi,
                            modifier = Modifier
                                .fillMaxHeight()
                                .widthIn(max = 390.dp)
                        )
                    } else {
                        Box(
                            modifier = Modifier
                                .fillMaxHeight()
                                .widthIn(max = 390.dp)
                                .pointerInput(Unit) {
                                    detectTapGestures(
                                        onPress = {
                                            isHoldingOriginal = true
                                            tryAwaitRelease()
                                            isHoldingOriginal = false
                                        }
                                    )
                                },
                            contentAlignment = Alignment.Center
                        ) {
                            MagicEditFramedPreview(
                                item = edit.item,
                                look = if (isHoldingOriginal) StoryLook.NATURAL else look,
                                intensity = if (isHoldingOriginal) 0f else intensity,
                                frame = frame,
                                showStamp = showStamp,
                                stampText = edit.stampText,
                                isUnmeteredWifi = isUnmeteredWifi,
                                requestedMaxPx = 1080
                            )

                            androidx.compose.animation.AnimatedVisibility(
                                visible = isHoldingOriginal,
                                enter = fadeIn(tween(120)),
                                exit = fadeOut(tween(120)),
                                modifier = Modifier
                                    .align(Alignment.TopCenter)
                                    .padding(top = 12.dp)
                            ) {
                                Surface(
                                    shape = RoundedCornerShape(50),
                                    color = Color.Black.copy(alpha = 0.72f),
                                    border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.25f))
                                ) {
                                    Text(
                                        text = "ORIGINAL",
                                        color = Color.White,
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.Bold,
                                        letterSpacing = 1.2.sp,
                                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
                                    )
                                }
                            }
                        }
                    }

                    // Floating Compare Toggle Pill
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = if (compareSplitMode) activeAccent else Color(0xFF1A1B22).copy(alpha = 0.88f),
                        border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.18f)),
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .padding(bottom = 2.dp)
                            .oneUiClickable {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                compareSplitMode = !compareSplitMode
                            }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 13.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Compare,
                                contentDescription = null,
                                tint = if (compareSplitMode) Color.Black else Color.White,
                                modifier = Modifier.size(15.dp)
                            )
                            Text(
                                text = if (compareSplitMode) "Before / After Slider" else "Compare Before / After",
                                color = if (compareSplitMode) Color.Black else Color.White,
                                fontSize = 11.5.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }
                }

                // Bottom Glass Studio Controls
                Surface(
                    shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
                    color = Color(0xFF14151B),
                    border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.08f)),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 14.dp, bottom = 14.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        // Look Thumbnails Carousel (live preview on this exact photo!)
                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 16.dp),
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            items(StoryLook.entries, key = { it.name }) { preset ->
                                val active = look == preset
                                val thumbFilter = rememberStoryColorFilter(preset, 0.92f)
                                Column(
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.spacedBy(5.dp),
                                    modifier = Modifier
                                        .width(64.dp)
                                        .oneUiClickable {
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            look = preset
                                        }
                                ) {
                                    Box(
                                        modifier = Modifier
                                            .size(56.dp)
                                            .clip(RoundedCornerShape(14.dp))
                                            .border(
                                                width = if (active) 2.2.dp else 0.75.dp,
                                                color = if (active) Color(preset.accentArgb) else Color.White.copy(alpha = 0.16f),
                                                shape = RoundedCornerShape(14.dp)
                                            )
                                    ) {
                                        StoryPhotoImage(
                                            item = edit.item,
                                            isUnmeteredWifi = isUnmeteredWifi,
                                            colorFilter = thumbFilter,
                                            requestedMaxPx = 180,
                                            modifier = Modifier.fillMaxSize()
                                        )
                                    }
                                    Text(
                                        text = preset.label,
                                        fontSize = 10.5.sp,
                                        fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                                        color = if (active) Color.White else Color.White.copy(alpha = 0.65f),
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        }

                        // Frame Selector Pills
                        LazyRow(
                            contentPadding = PaddingValues(horizontal = 16.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            items(MagicEditFrame.entries, key = { it.name }) { f ->
                                val active = frame == f
                                Surface(
                                    shape = RoundedCornerShape(50),
                                    color = if (active) Color.White else Color.White.copy(alpha = 0.08f),
                                    modifier = Modifier.oneUiClickable {
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        frame = f
                                        if (f != MagicEditFrame.NONE) compareSplitMode = false
                                    }
                                ) {
                                    Text(
                                        text = f.label,
                                        color = if (active) Color.Black else Color.White.copy(alpha = 0.84f),
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
                                    )
                                }
                            }
                        }

                        // Strength Slider + Stamp Toggle
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 16.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "Look strength ${(intensity * 100).toInt()}%",
                                    fontSize = 11.sp,
                                    color = Color.White.copy(alpha = 0.72f)
                                )
                                Slider(
                                    value = intensity,
                                    onValueChange = { intensity = it },
                                    valueRange = 0.1f..1f,
                                    enabled = look != StoryLook.NATURAL,
                                    colors = SliderDefaults.colors(
                                        thumbColor = Color.White,
                                        activeTrackColor = activeAccent,
                                        inactiveTrackColor = Color.White.copy(alpha = 0.18f)
                                    ),
                                    modifier = Modifier.height(30.dp)
                                )
                            }
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                Text(
                                    text = "Stamp",
                                    fontSize = 12.sp,
                                    color = Color.White.copy(alpha = 0.85f)
                                )
                                Switch(
                                    checked = showStamp,
                                    onCheckedChange = { showStamp = it }
                                )
                            }
                        }
                    }
                }
            }
        }
        }
    }
}

/**
 * Interactive Split-Screen Before / After curtain preview: drag anywhere horizontally to slide the
 * crisp divider between Original (left) and Styled Edit (right).
 */
@Composable
private fun SplitBeforeAfterPhotoStage(
    item: MediaItem,
    aspectRatio: Float,
    look: StoryLook,
    intensity: Float,
    splitFraction: Float,
    onSplitChange: (Float) -> Unit,
    isUnmeteredWifi: Boolean,
    modifier: Modifier = Modifier
) {
    val colorFilter = rememberStoryColorFilter(look, intensity)
    val density = LocalDensity.current

    BoxWithConstraints(
        modifier = modifier
            .aspectRatio(aspectRatio)
            .shadow(20.dp, RoundedCornerShape(20.dp))
            .clip(RoundedCornerShape(20.dp))
            .background(Color.Black)
            .pointerInput(Unit) {
                detectHorizontalDragGestures { change, dragAmount ->
                    change.consume()
                    val w = size.width.toFloat().coerceAtLeast(1f)
                    onSplitChange((splitFraction + dragAmount / w).coerceIn(0.06f, 0.94f))
                }
            }
    ) {
        val widthPx = with(density) { maxWidth.toPx() }.coerceAtLeast(1f)
        val dividerX = widthPx * splitFraction

        // Base layer: Styled Edit (right side + full background)
        StoryPhotoImage(
            item = item,
            isUnmeteredWifi = isUnmeteredWifi,
            colorFilter = colorFilter,
            requestedMaxPx = 1080,
            modifier = Modifier.fillMaxSize()
        )

        // Left clipped layer: Original unstyled photo
        Box(
            modifier = Modifier
                .fillMaxSize()
                .drawWithContent {
                    clipRect(left = 0f, top = 0f, right = size.width * splitFraction, bottom = size.height) {
                        this@drawWithContent.drawContent()
                    }
                }
        ) {
            StoryPhotoImage(
                item = item,
                isUnmeteredWifi = isUnmeteredWifi,
                colorFilter = null,
                requestedMaxPx = 1080,
                modifier = Modifier.fillMaxSize()
            )
        }

        // Before / After corner labels
        Surface(
            shape = RoundedCornerShape(50),
            color = Color.Black.copy(alpha = 0.56f),
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(12.dp)
        ) {
            Text(
                text = "BEFORE",
                color = Color.White.copy(alpha = 0.9f),
                fontSize = 10.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = 1.sp,
                modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp)
            )
        }
        Surface(
            shape = RoundedCornerShape(50),
            color = Color(look.accentArgb).copy(alpha = 0.88f),
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(12.dp)
        ) {
            Text(
                text = look.label.uppercase(),
                color = Color.Black,
                fontSize = 10.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = 0.8.sp,
                modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp)
            )
        }

        // Crisp vertical divider line + tactile drag handle
        Box(
            modifier = Modifier
                .offset { IntOffset((dividerX - 1.dp.toPx()).roundToInt(), 0) }
                .width(2.dp)
                .fillMaxHeight()
                .background(Color.White.copy(alpha = 0.95f))
        )
        Surface(
            shape = CircleShape,
            color = Color.White,
            shadowElevation = 6.dp,
            modifier = Modifier
                .align(Alignment.CenterStart)
                .offset { IntOffset((dividerX - 18.dp.toPx()).roundToInt(), 0) }
                .size(36.dp)
        ) {
            Box(contentAlignment = Alignment.Center) {
                Icon(
                    imageVector = Icons.Rounded.SwapHoriz,
                    contentDescription = "Drag to compare",
                    tint = Color.Black,
                    modifier = Modifier.size(20.dp)
                )
            }
        }
    }
}

/**
 * Reusable WYSIWYG Editorial Framed Preview shared between the Stories Magic Edits carousel
 * and the full-screen Magic Edit Studio.
 */
@Composable
internal fun MagicEditFramedPreview(
    item: MediaItem,
    look: StoryLook,
    intensity: Float,
    frame: MagicEditFrame,
    showStamp: Boolean,
    stampText: String,
    isUnmeteredWifi: Boolean,
    requestedMaxPx: Int = 520,
    compactCard: Boolean = false,
    modifier: Modifier = Modifier
) {
    val colorFilter = rememberStoryColorFilter(look, intensity)
    val vignetteAlpha = when (look) {
        StoryLook.CINEMA -> 0.34f * intensity
        StoryLook.NOIR -> 0.40f * intensity
        StoryLook.FILM_35MM, StoryLook.GOLDEN -> 0.22f * intensity
        StoryLook.MOODY_COOL -> 0.28f * intensity
        else -> 0f
    }.coerceIn(0f, 0.45f)

    @Composable
    fun GradedPhoto(photoMod: Modifier) {
        Box(modifier = photoMod) {
            StoryPhotoImage(
                item = item,
                isUnmeteredWifi = isUnmeteredWifi,
                colorFilter = colorFilter,
                requestedMaxPx = requestedMaxPx,
                modifier = Modifier.fillMaxSize()
            )
            if (vignetteAlpha > 0.02f) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .background(
                            Brush.radialGradient(
                                colors = listOf(Color.Transparent, Color.Black.copy(alpha = vignetteAlpha))
                            )
                        )
                )
            }
        }
    }

    when (frame) {
        MagicEditFrame.NONE -> {
            Box(
                modifier = modifier
                    .then(if (compactCard) Modifier.fillMaxSize() else Modifier.aspectRatio(item.aspectRatio.coerceIn(0.65f, 1.5f)))
                    .clip(RoundedCornerShape(if (compactCard) 18.dp else 18.dp))
            ) {
                GradedPhoto(Modifier.fillMaxSize())
                if (showStamp && stampText.isNotBlank() && !compactCard) {
                    Text(
                        text = stampText,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        fontSize = 11.sp,
                        letterSpacing = 1.sp,
                        color = Color(0xFFFFBA5C),
                        modifier = Modifier
                            .align(Alignment.BottomEnd)
                            .padding(14.dp)
                    )
                }
            }
        }

        MagicEditFrame.POLAROID -> {
            val sidePad = if (compactCard) 8.dp else 14.dp
            val bottomPad = if (compactCard) 24.dp else 46.dp
            Surface(
                shape = RoundedCornerShape(if (compactCard) 10.dp else 12.dp),
                color = Color(0xFFFAF7F0),
                shadowElevation = if (compactCard) 4.dp else 16.dp,
                modifier = modifier.then(
                    if (compactCard) Modifier.fillMaxSize() else Modifier.aspectRatio(0.82f)
                )
            ) {
                Box(modifier = Modifier.fillMaxSize()) {
                    GradedPhoto(
                        Modifier
                            .fillMaxSize()
                            .padding(start = sidePad, end = sidePad, top = sidePad, bottom = bottomPad)
                            .border(0.5.dp, Color.Black.copy(alpha = 0.12f))
                    )
                    if (showStamp && stampText.isNotBlank()) {
                        Box(
                            modifier = Modifier
                                .align(Alignment.BottomCenter)
                                .fillMaxWidth()
                                .height(bottomPad)
                                .padding(horizontal = 8.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = stampText,
                                fontFamily = FontFamily.Serif,
                                fontStyle = FontStyle.Italic,
                                fontSize = if (compactCard) 8.5.sp else 12.5.sp,
                                color = Color(0xFF2B2825),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                textAlign = TextAlign.Center
                            )
                        }
                    }
                }
            }
        }

        MagicEditFrame.FILM_35MM -> {
            val railH = if (compactCard) 16.dp else 28.dp
            val sidePad = if (compactCard) 6.dp else 10.dp
            Surface(
                shape = RoundedCornerShape(if (compactCard) 12.dp else 14.dp),
                color = Color(0xFF101013),
                shadowElevation = if (compactCard) 4.dp else 16.dp,
                modifier = modifier.then(
                    if (compactCard) Modifier.fillMaxSize() else Modifier.aspectRatio(0.86f)
                )
            ) {
                Box(modifier = Modifier.fillMaxSize()) {
                    // Top & bottom 35mm sprocket holes
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val rPx = railH.toPx()
                        val hW = rPx * 0.44f
                        val hH = rPx * 0.46f
                        val count = (size.width / (hW * 2.15f)).toInt().coerceIn(4, 14)
                        val step = size.width / count
                        val holeCol = Color.White.copy(alpha = 0.22f)
                        for (i in 0 until count) {
                            val cx = step * (i + 0.5f)
                            drawRoundRect(
                                color = holeCol,
                                topLeft = Offset(cx - hW * 0.5f, rPx * 0.27f),
                                size = Size(hW, hH),
                                cornerRadius = CornerRadius(hW * 0.22f, hW * 0.22f)
                            )
                            drawRoundRect(
                                color = holeCol,
                                topLeft = Offset(cx - hW * 0.5f, size.height - rPx * 0.73f),
                                size = Size(hW, hH),
                                cornerRadius = CornerRadius(hW * 0.22f, hW * 0.22f)
                            )
                        }
                    }
                    GradedPhoto(
                        Modifier
                            .fillMaxSize()
                            .padding(horizontal = sidePad, vertical = railH)
                    )
                    if (showStamp && stampText.isNotBlank()) {
                        Text(
                            text = stampText,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Bold,
                            fontSize = if (compactCard) 7.5.sp else 10.5.sp,
                            letterSpacing = 0.8.sp,
                            color = Color(0xFFFFB85C),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier
                                .align(Alignment.BottomEnd)
                                .padding(end = sidePad + 8.dp, bottom = railH + 6.dp)
                        )
                    }
                }
            }
        }

        MagicEditFrame.GALLERY_MAT -> {
            val mat = if (compactCard) 12.dp else 22.dp
            val bottomMat = if (compactCard) 20.dp else 38.dp
            Surface(
                shape = RoundedCornerShape(if (compactCard) 10.dp else 12.dp),
                color = Color(0xFFF6F4F0),
                shadowElevation = if (compactCard) 4.dp else 16.dp,
                modifier = modifier.then(
                    if (compactCard) Modifier.fillMaxSize() else Modifier.aspectRatio(0.84f)
                )
            ) {
                Box(modifier = Modifier.fillMaxSize()) {
                    GradedPhoto(
                        Modifier
                            .fillMaxSize()
                            .padding(start = mat, end = mat, top = mat, bottom = bottomMat)
                            .shadow(2.dp)
                    )
                    if (showStamp && stampText.isNotBlank()) {
                        Box(
                            modifier = Modifier
                                .align(Alignment.BottomCenter)
                                .fillMaxWidth()
                                .height(bottomMat)
                                .padding(horizontal = 8.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = stampText,
                                fontFamily = FontFamily.Serif,
                                fontSize = if (compactCard) 7.5.sp else 10.5.sp,
                                letterSpacing = 1.6.sp,
                                color = Color(0xFF5D5D65),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                textAlign = TextAlign.Center
                            )
                        }
                    }
                }
            }
        }

        MagicEditFrame.CINEMA_WIDE -> {
            val barH = if (compactCard) 18.dp else 36.dp
            Box(
                modifier = modifier
                    .then(if (compactCard) Modifier.fillMaxSize() else Modifier.aspectRatio(item.aspectRatio.coerceIn(0.75f, 1.55f)))
                    .clip(RoundedCornerShape(if (compactCard) 14.dp else 16.dp))
                    .background(Color.Black)
            ) {
                GradedPhoto(Modifier.fillMaxSize())
                Box(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .fillMaxWidth()
                        .height(barH)
                        .background(Color.Black)
                )
                Box(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .height(barH)
                        .background(Color.Black),
                    contentAlignment = Alignment.Center
                ) {
                    if (showStamp && stampText.isNotBlank()) {
                        Text(
                            text = stampText,
                            fontSize = if (compactCard) 7.5.sp else 10.5.sp,
                            letterSpacing = 2.sp,
                            color = Color.White.copy(alpha = 0.85f),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }
        }
    }
}
