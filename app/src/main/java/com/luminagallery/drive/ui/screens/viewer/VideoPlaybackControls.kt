package com.luminagallery.drive.ui.screens.viewer

import androidx.compose.animation.Crossfade
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.VolumeOff
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Forward5
import androidx.compose.material.icons.rounded.Replay
import androidx.compose.material.icons.rounded.Replay5
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.SliderState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminagallery.drive.ui.components.AnimatedPlayPauseIcon
import com.luminagallery.drive.ui.components.FormatUtils
import com.luminagallery.drive.ui.components.OneUiMotion
import com.luminagallery.drive.ui.components.oneUiClickable
import kotlinx.coroutines.launch
import kotlin.math.roundToLong

private val DarkroomGlassPanel = Color(0xDF101218)
private val DarkroomGlassBorder = Color.White.copy(alpha = 0.13f)
private val DarkroomMenuBg = Color(0xF2171A22)
private val ControlsAccent = Color(0xFF9AC5FF)
private val ControlsSecondary = Color(0xFFB8C2D1)
private val PlaybackSpeeds = listOf(0.5f, 0.75f, 1f, 1.25f, 1.5f, 2f)

/**
 * Minimal OLED darkroom floating media controller inspired by Samsung One UI Gallery & HyperOS:
 *  - Obsidian frosted capsule with crisp specular rim that adapts cleanly over bright or dark video
 *  - Dynamic spring-expanding scrubber track & glowing thumb while dragging
 *  - Circular hero play/pause button with tactile spring compression and kinetic -5s / +5s kicks
 */
@Composable
internal fun VideoPlaybackControls(
    controller: ActiveVideoController,
    itemId: String,
    fallbackDurationMs: Long,
    modifier: Modifier = Modifier
) {
    val isActive = controller.activeItemId == itemId
    val playerDuration = if (isActive) controller.durationMs else 0L
    val duration = playerDuration.takeIf { it > 0L } ?: fallbackDurationMs
    val canSeek = playerDuration > 0L
    val compact = LocalConfiguration.current.screenHeightDp < 440

    Surface(
        modifier = modifier
            .widthIn(max = if (compact) 760.dp else 540.dp)
            .fillMaxWidth(),
        shape = RoundedCornerShape(28.dp),
        color = DarkroomGlassPanel,
        contentColor = Color.White,
        shadowElevation = 12.dp,
        border = BorderStroke(0.75.dp, DarkroomGlassBorder)
    ) {
        BoxWithConstraints(modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp)) {
            if (compact && maxWidth >= 500.dp) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(14.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    VideoTransport(controller, itemId, isActive, canSeek, Modifier.weight(1f))
                    VideoTimeline(controller, duration, canSeek, itemId, Modifier.weight(1f))
                }
            } else {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    VideoTimeline(controller, duration, canSeek, itemId)
                    VideoTransport(controller, itemId, isActive, canSeek)
                }
            }
        }
    }
}

@Composable
private fun VideoTransport(
    controller: ActiveVideoController,
    itemId: String,
    isActive: Boolean,
    canSeek: Boolean,
    modifier: Modifier = Modifier
) {
    val haptic = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()
    val isPlaying = isActive && controller.isPlaying
    val isEnded = isActive && controller.isEnded
    val isMuted = isActive && controller.isMuted
    val speed = if (isActive) controller.playbackSpeed else 1f
    val isCustomSpeed = speed != 1f
    var showSpeedMenu by remember(itemId) { mutableStateOf(false) }

    val replayKick = remember(itemId) { Animatable(0f) }
    val forwardKick = remember(itemId) { Animatable(0f) }

    val muteBg by animateColorAsState(
        targetValue = if (isMuted) Color.White.copy(alpha = 0.16f) else Color.White.copy(alpha = 0.06f),
        animationSpec = tween(180),
        label = "mutePillBg"
    )
    val speedBg by animateColorAsState(
        targetValue = if (isCustomSpeed) ControlsAccent.copy(alpha = 0.20f) else Color.White.copy(alpha = 0.08f),
        animationSpec = tween(180),
        label = "speedPillBg"
    )

    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = modifier
            .fillMaxWidth()
            .padding(vertical = 2.dp)
    ) {
        // Left: Minimal frosted mute toggle
        Box(modifier = Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
            Box(
                modifier = Modifier
                    .size(38.dp)
                    .alpha(if (isActive) 1f else 0.4f)
                    .clip(CircleShape)
                    .background(muteBg)
                    .oneUiClickable(enabled = isActive, pressedScale = 0.86f) {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        controller.toggleMute()
                    },
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = if (isMuted) Icons.AutoMirrored.Rounded.VolumeOff else Icons.AutoMirrored.Rounded.VolumeUp,
                    contentDescription = if (isMuted) "Unmute" else "Mute",
                    tint = if (isMuted) ControlsAccent else Color.White.copy(alpha = 0.90f),
                    modifier = Modifier.size(19.dp)
                )
            }
        }

        // Center: Kinetic -5s | Hero Play/Pause Circle | +5s
        Row(
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Box(
                modifier = Modifier
                    .size(40.dp)
                    .alpha(if (canSeek) 1f else 0.36f)
                    .clip(CircleShape)
                    .oneUiClickable(enabled = canSeek, pressedScale = 0.85f) {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        controller.skipBy(-5_000L)
                        scope.launch {
                            replayKick.snapTo(-20f)
                            replayKick.animateTo(0f, spring(dampingRatio = 0.52f, stiffness = 480f))
                        }
                    },
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Rounded.Replay5,
                    contentDescription = "Back 5 seconds",
                    tint = Color.White.copy(alpha = 0.92f),
                    modifier = Modifier
                        .size(23.dp)
                        .graphicsLayer { rotationZ = replayKick.value }
                )
            }

            Box(
                modifier = Modifier
                    .size(48.dp)
                    .alpha(if (isActive) 1f else 0.45f)
                    .shadow(6.dp, CircleShape, ambientColor = Color.Black.copy(alpha = 0.4f))
                    .clip(CircleShape)
                    .background(Color.White)
                    .oneUiClickable(enabled = isActive, pressedScale = 0.88f) {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        controller.togglePlayPause()
                    },
                contentAlignment = Alignment.Center
            ) {
                Crossfade(
                    targetState = isEnded,
                    animationSpec = tween(180),
                    label = "videoReplayCrossfade"
                ) { ended ->
                    if (ended) {
                        Icon(
                            imageVector = Icons.Rounded.Replay,
                            contentDescription = "Replay",
                            tint = Color(0xFF0E1015),
                            modifier = Modifier.size(25.dp)
                        )
                    } else {
                        AnimatedPlayPauseIcon(
                            isPlaying = isPlaying,
                            tint = Color(0xFF0E1015),
                            size = 25.dp
                        )
                    }
                }
            }

            Box(
                modifier = Modifier
                    .size(40.dp)
                    .alpha(if (canSeek) 1f else 0.36f)
                    .clip(CircleShape)
                    .oneUiClickable(enabled = canSeek, pressedScale = 0.85f) {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        controller.skipBy(5_000L)
                        scope.launch {
                            forwardKick.snapTo(20f)
                            forwardKick.animateTo(0f, spring(dampingRatio = 0.52f, stiffness = 480f))
                        }
                    },
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Rounded.Forward5,
                    contentDescription = "Forward 5 seconds",
                    tint = Color.White.copy(alpha = 0.92f),
                    modifier = Modifier
                        .size(23.dp)
                        .graphicsLayer { rotationZ = forwardKick.value }
                )
            }
        }

        // Right: Sleek frosted playback speed capsule
        Box(modifier = Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) {
            Box(
                modifier = Modifier
                    .alpha(if (isActive) 1f else 0.4f)
                    .clip(RoundedCornerShape(50))
                    .background(speedBg)
                    .border(
                        width = 0.7.dp,
                        color = if (isCustomSpeed) ControlsAccent.copy(alpha = 0.45f) else Color.White.copy(alpha = 0.10f),
                        shape = RoundedCornerShape(50)
                    )
                    .oneUiClickable(enabled = isActive, pressedScale = 0.90f) {
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        showSpeedMenu = true
                    }
                    .padding(horizontal = 11.dp, vertical = 6.dp)
                    .semantics { contentDescription = "Playback speed" },
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = playbackSpeedLabel(speed),
                    color = if (isCustomSpeed) ControlsAccent else Color.White.copy(alpha = 0.90f),
                    fontSize = 12.sp,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1
                )
            }
            DropdownMenu(
                expanded = showSpeedMenu && isActive,
                onDismissRequest = { showSpeedMenu = false },
                shape = RoundedCornerShape(20.dp),
                containerColor = DarkroomMenuBg
            ) {
                for (option in PlaybackSpeeds) {
                    val selected = option == speed
                    DropdownMenuItem(
                        text = {
                            Text(
                                text = playbackSpeedLabel(option),
                                color = if (selected) ControlsAccent else Color.White,
                                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal
                            )
                        },
                        trailingIcon = if (selected) {
                            {
                                Icon(
                                    imageVector = Icons.Rounded.Check,
                                    contentDescription = "Selected",
                                    tint = ControlsAccent,
                                    modifier = Modifier.size(18.dp)
                                )
                            }
                        } else null,
                        onClick = {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            controller.changePlaybackSpeed(option)
                            showSpeedMenu = false
                        }
                    )
                }
            }
        }
    }
}

@Composable
private fun VideoTimeline(
    controller: ActiveVideoController,
    durationMs: Long,
    canSeek: Boolean,
    itemId: String,
    modifier: Modifier = Modifier
) {
    val positionMs = if (canSeek) controller.currentPositionMs.coerceIn(0L, durationMs) else 0L
    val isScrubbing = controller.activeItemId == itemId && controller.isScrubbing
    val timeStyle = MaterialTheme.typography.labelSmall.copy(
        fontSize = 11.5.sp,
        fontFeatureSettings = "tnum"
    )
    val elapsedLabel = remember(positionMs / 1000L) { FormatUtils.formatDurationPadded(positionMs) }
    val durationLabel = remember(durationMs / 1000L) { FormatUtils.formatDurationPadded(durationMs) }
    val progress = (positionMs.toDouble() / durationMs.coerceAtLeast(1L)).toFloat()
    val sliderState = remember(itemId) { SliderState(value = progress) }
    SideEffect { sliderState.value = progress }

    val thumbSize by animateDpAsState(
        targetValue = if (isScrubbing) 15.dp else 10.dp,
        animationSpec = OneUiMotion.snappySpring(),
        label = "videoThumbSize"
    )
    val trackHeight by animateDpAsState(
        targetValue = if (isScrubbing) 6.dp else 3.5.dp,
        animationSpec = OneUiMotion.snappySpring(),
        label = "videoTrackHeight"
    )

    val sliderColors = SliderDefaults.colors(
        thumbColor = Color.White,
        activeTrackColor = Color.White,
        inactiveTrackColor = Color.White.copy(alpha = 0.22f)
    )
    DisposableEffect(controller, itemId) {
        onDispose {
            if (controller.activeItemId == itemId) controller.isScrubbing = false
        }
    }
    Row(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 2.dp),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = elapsedLabel,
            color = if (isScrubbing) Color.White else Color.White.copy(alpha = 0.88f),
            fontWeight = if (isScrubbing) FontWeight.SemiBold else FontWeight.Medium,
            style = timeStyle,
            maxLines = 1
        )
        Slider(
            state = sliderState,
            onValueChange = {
                sliderState.value = it
                controller.isScrubbing = true
                controller.seekTo((it.toDouble() * durationMs).roundToLong())
            },
            onValueChangeFinished = { controller.isScrubbing = false },
            enabled = canSeek,
            colors = sliderColors,
            modifier = Modifier
                .weight(1f)
                .height(34.dp)
                .semantics { contentDescription = "Playback position" },
            thumb = {
                Box(
                    modifier = Modifier
                        .size(thumbSize)
                        .shadow(if (isScrubbing) 6.dp else 2.dp, CircleShape)
                        .background(
                            if (canSeek) Color.White else ControlsSecondary.copy(alpha = 0.35f),
                            CircleShape
                        )
                )
            },
            track = { state ->
                SliderDefaults.Track(
                    sliderState = state,
                    modifier = Modifier.height(trackHeight),
                    enabled = canSeek,
                    colors = sliderColors,
                    thumbTrackGapSize = 0.dp,
                    drawStopIndicator = null
                )
            }
        )
        Text(
            text = durationLabel,
            color = ControlsSecondary.copy(alpha = 0.85f),
            style = timeStyle,
            maxLines = 1
        )
    }
}

private fun playbackSpeedLabel(speed: Float): String = "${speed.toString().removeSuffix(".0")}×"
