package com.luminagallery.drive.ui.screens.editor

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlin.math.roundToInt

internal val EditorDockShape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)
internal val EditorCardBg = Color(0xFF1B2027)
internal val EditorHairline = Color.White.copy(alpha = 0.07f)

/** The one spring used for moving editor chrome, so every part settles together. */
internal fun <T> editorSpring() = spring<T>(dampingRatio = 0.82f, stiffness = 420f)

internal class DockTab<T>(val key: T, val label: String, val icon: ImageVector, val edited: Boolean = false)

/** Bottom tabs with a pill that slides between them. */
@Composable
internal fun <T> EditorTabBar(tabs: List<DockTab<T>>, selected: T, modifier: Modifier = Modifier, onSelect: (T) -> Unit) {
    BoxWithConstraints(modifier.fillMaxWidth().padding(horizontal = 8.dp).height(62.dp)) {
        val slot = maxWidth / tabs.size
        val index = tabs.indexOfFirst { it.key == selected }.coerceAtLeast(0)
        val pill = minOf(slot - 6.dp, 60.dp)
        val x by animateDpAsState(slot * index + (slot - pill) / 2, editorSpring<Dp>(), label = "editorTab")
        Box(
            Modifier.offset(x = x, y = 5.dp).size(pill, 32.dp)
                .background(EditorAccent.copy(alpha = 0.18f), CircleShape)
        )
        Row(Modifier.fillMaxSize().selectableGroup()) {
            tabs.forEach { tab ->
                val active = tab.key == selected
                val ink by animateColorAsState(if (active) EditorAccent else EditorMuted, label = "editorTabInk")
                val lift by animateFloatAsState(if (active) 1.08f else 1f, spring(0.6f, Spring.StiffnessMedium), label = "editorTabLift")
                Column(
                    Modifier.weight(1f).fillMaxHeight()
                        .selectable(
                            selected = active, role = Role.Tab, indication = null,
                            interactionSource = remember { MutableInteractionSource() }
                        ) { onSelect(tab.key) }
                        .then(if (tab.edited) Modifier.semantics { stateDescription = "Edited" } else Modifier)
                        .padding(top = 5.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Box(Modifier.size(pill, 32.dp), contentAlignment = Alignment.Center) {
                        Icon(tab.icon, null, tint = ink, modifier = Modifier.size(21.dp).graphicsLayer {
                            scaleX = lift
                            scaleY = lift
                        })
                        if (tab.edited) {
                            Box(Modifier.align(Alignment.TopEnd).padding(top = 5.dp, end = 12.dp).size(5.dp).background(EditorAccent, CircleShape))
                        }
                    }
                    Text(
                        tab.label, color = ink, fontSize = 11.sp, lineHeight = 15.sp, maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        fontWeight = if (active) FontWeight.Bold else FontWeight.Medium
                    )
                }
            }
        }
    }
}

/** Title row of an opened tool. The tabs hide behind it, so there is one way back. */
@Composable
internal fun ToolHeader(title: String, onBack: () -> Unit, actions: @Composable RowScope.() -> Unit = {}) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 6.dp).heightIn(min = 46.dp), verticalAlignment = Alignment.CenterVertically) {
        EditorAction(Icons.AutoMirrored.Rounded.ArrowBack, "Back to all tools", onClick = onBack)
        Text(
            title, color = Color.White, fontSize = 16.sp, fontWeight = FontWeight.SemiBold,
            maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f).padding(start = 2.dp)
        )
        actions()
    }
}

/** Large, high-contrast action. One per panel, for the thing the user came to do. */
@Composable
internal fun EditorPrimaryButton(
    label: String,
    modifier: Modifier = Modifier,
    icon: ImageVector? = null,
    enabled: Boolean = true,
    onClick: () -> Unit
) {
    val fill by animateColorAsState(if (enabled) EditorAccent else EditorCardBg, label = "primaryFill")
    val ink = if (enabled) EditorSurface else EditorMuted
    Row(
        modifier.heightIn(min = 46.dp).clip(CircleShape)
            .oneUiClickable(enabled = enabled, pressedScale = 0.95f, onClick = onClick)
            .semantics { role = Role.Button }
            .background(fill, CircleShape)
            .padding(horizontal = 20.dp, vertical = 11.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
        verticalAlignment = Alignment.CenterVertically
    ) {
        if (icon != null) Icon(icon, null, tint = ink, modifier = Modifier.size(18.dp))
        Text(label, color = ink, fontSize = 14.sp, fontWeight = FontWeight.Bold, maxLines = 1)
    }
}

/** Icon + label tile used on the Magic page and in the video editor. */
@Composable
internal fun EditorToolCard(
    label: String,
    icon: ImageVector,
    tint: Color,
    modifier: Modifier = Modifier,
    active: Boolean = false,
    onClick: () -> Unit
) {
    val shape = RoundedCornerShape(18.dp)
    val outline by animateColorAsState(if (active) tint.copy(alpha = 0.6f) else EditorHairline, label = "cardOutline")
    Row(
        modifier.heightIn(min = 54.dp).clip(shape)
            .oneUiClickable(pressedScale = 0.95f, onClick = onClick)
            .semantics { role = Role.Button; if (active) stateDescription = "Applied" }
            .background(EditorCardBg, shape).border(1.dp, outline, shape)
            .padding(horizontal = 9.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Box(
            Modifier.size(32.dp).background(
                Brush.linearGradient(listOf(tint.copy(alpha = 0.36f), tint.copy(alpha = 0.12f))), CircleShape
            ),
            contentAlignment = Alignment.Center
        ) { Icon(icon, null, tint = tint, modifier = Modifier.size(18.dp)) }
        Text(
            // Large system text would break single words in half in a tile this narrow.
            label, color = Color.White, fontSize = (12f / maxOf(1f, LocalDensity.current.fontScale / 1.12f)).sp,
            lineHeight = 14.sp, fontWeight = FontWeight.SemiBold,
            maxLines = 2, overflow = TextOverflow.Ellipsis
        )
    }
}

/** Tap for a side-by-side slider, hold to see the original for as long as the finger stays down. */
@Composable
internal fun CompareButton(enabled: Boolean, active: Boolean, onToggle: () -> Unit, onHold: (Boolean) -> Unit) {
    val toggle by rememberUpdatedState(onToggle)
    val hold by rememberUpdatedState(onHold)
    Box(
        Modifier.size(44.dp).clip(CircleShape)
            .pointerInput(enabled) {
                if (!enabled) return@pointerInput
                awaitEachGesture {
                    awaitFirstDown().consume()
                    var finished = false
                    val up = withTimeoutOrNull(260L) { waitForUpOrCancellation().also { finished = true } }
                    if (finished) {
                        if (up != null) toggle()
                    } else {
                        hold(true)
                        try {
                            waitForUpOrCancellation()
                        } finally {
                            hold(false)
                        }
                    }
                }
            }
            .clearAndSetSemantics {
                role = Role.Button
                contentDescription = "Compare with original"
                stateDescription = if (active) "On" else "Off"
                if (enabled) onClick("Toggle comparison") { toggle(); true }
            },
        contentAlignment = Alignment.Center
    ) {
        Icon(
            Icons.Rounded.Compare, null, modifier = Modifier.size(21.dp),
            tint = if (active) EditorAccent else if (enabled) Color.White else Color(0xFF626A75)
        )
    }
}

/** Blocks input while a copy is written, without hiding the photo completely. */
@Composable
internal fun EditorBusyOverlay(title: String, progress: Float? = null, onCancel: (() -> Unit)? = null) {
    Box(
        Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.58f)).pointerInput(Unit) {
            awaitPointerEventScope { while (true) awaitPointerEvent().changes.forEach { it.consume() } }
        },
        contentAlignment = Alignment.Center
    ) {
        val shape = RoundedCornerShape(26.dp)
        Column(
            Modifier.widthIn(min = 190.dp).background(EditorCardBg, shape).border(1.dp, EditorHairline, shape)
                .padding(horizontal = 26.dp, vertical = 22.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            if (progress == null) {
                CircularProgressIndicator(Modifier.size(38.dp), color = EditorAccent, strokeWidth = 3.dp)
            } else {
                val shown by animateFloatAsState(progress.coerceIn(0f, 1f), spring(stiffness = Spring.StiffnessLow), label = "busy")
                Box(contentAlignment = Alignment.Center) {
                    CircularProgressIndicator(
                        progress = { shown }, modifier = Modifier.size(62.dp), color = EditorAccent,
                        trackColor = Color.White.copy(alpha = 0.10f), strokeWidth = 4.dp
                    )
                    Text("${(shown * 100).roundToInt()}%", color = Color.White, fontSize = 14.sp, fontWeight = FontWeight.Bold)
                }
            }
            Text(title, color = Color.White, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
            if (onCancel != null) EditorChip("Cancel", onClick = onCancel)
        }
    }
}

@OptIn(androidx.compose.foundation.ExperimentalFoundationApi::class)
@Composable
internal fun LookCard(
    preset: LookPreset,
    thumbnail: android.graphics.Bitmap?,
    selected: Boolean,
    modifier: Modifier = Modifier,
    onLongClick: (() -> Unit)? = null,
    onClick: () -> Unit
) {
    val round by animateDpAsState(if (selected) 22.dp else 16.dp, editorSpring<Dp>(), label = "lookCorner")
    val ring by animateColorAsState(if (selected) EditorAccent else EditorHairline, label = "lookRing")
    val shape = RoundedCornerShape(round)
    Column(
        modifier.oneUiClickable(pressedScale = 0.93f, onLongClick = onLongClick, onClick = onClick)
            .semantics { role = Role.Button; stateDescription = if (selected) "Selected" else "Not selected" },
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        Box(Modifier.size(68.dp, 82.dp).clip(shape).background(EditorCardBg).border(if (selected) 2.5.dp else 1.dp, ring, shape)) {
            thumbnail?.let {
                androidx.compose.foundation.Image(
                    it.asImageBitmap(), preset.label, Modifier.fillMaxSize(),
                    contentScale = androidx.compose.ui.layout.ContentScale.Crop
                )
            }
            if (preset.isCustom) Box(Modifier.align(Alignment.TopEnd).padding(7.dp).size(6.dp).background(EditorAccent, CircleShape))
        }
        Text(
            preset.label, color = if (selected) EditorAccent else EditorMuted, fontSize = 11.sp, maxLines = 1,
            fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium, overflow = TextOverflow.Ellipsis,
            modifier = Modifier.widthIn(max = 72.dp)
        )
    }
}
