package com.luminagallery.drive.ui.components

import androidx.activity.compose.BackHandler
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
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
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import kotlinx.coroutines.launch

/**
 * Pure-Kotlin geometry and visual hierarchy helpers for Lumina's shared HyperOS / One UI controls
 * (100% deterministic & JVM unit-testable).
 */
internal object LuminaControlMath {

    /**
     * Computes the exact left offset (in dp) for a spring-gliding active pill inside a uniform
     * N-segment horizontal bar so the capsule tracks slot boundaries with zero rounding drift.
     */
    fun computeSlidingPillOffsetDp(
        totalWidthDp: Float,
        horizontalInsetDp: Float,
        segmentCount: Int,
        selectedIndex: Int
    ): Pair<Float, Float> {
        if (segmentCount <= 0 || totalWidthDp <= horizontalInsetDp * 2f) {
            return 0f to 0f
        }
        val innerWidth = (totalWidthDp - horizontalInsetDp * 2f).coerceAtLeast(0f)
        val slotWidth = innerWidth / segmentCount.toFloat()
        val safeIdx = selectedIndex.coerceIn(0, segmentCount - 1)
        val leftOffset = horizontalInsetDp + slotWidth * safeIdx
        return leftOffset to slotWidth
    }

    /**
     * Classifies an AI person/pet match similarity score (0..1) into a clean visual confidence tier
     * so review cards & combine sheets stay scannable at a glance.
     */
    enum class MatchConfidenceTier { HIGH, MEDIUM, LOW }

    fun classifyMatchConfidence(similarity: Float): MatchConfidenceTier {
        val clamped = similarity.coerceIn(0f, 1f)
        return when {
            clamped >= 0.72f -> MatchConfidenceTier.HIGH
            clamped >= 0.56f -> MatchConfidenceTier.MEDIUM
            else -> MatchConfidenceTier.LOW
        }
    }
}

/**
 * Minimal, tactile Lumina spring toggle inspired by Samsung One UI Gallery & Xiaomi HyperOS:
 *  - Compact 46x27dp capsule with zero bulky M3 outline
 *  - Smooth critically-damped thumb glide + subtle horizontal press elongation
 *  - Crisp haptic tick on state change
 */
@Composable
fun LuminaSwitch(
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    activeTrackColor: Color = MaterialTheme.colorScheme.primary,
    inactiveTrackColor: Color = MaterialTheme.colorScheme.surfaceContainerHighest
) {
    val haptic = LocalHapticFeedback.current
    val interactionSource = remember { MutableInteractionSource() }
    val isPressed by interactionSource.collectIsPressedAsState()

    val trackColor by animateColorAsState(
        targetValue = if (checked) activeTrackColor else inactiveTrackColor,
        animationSpec = tween(durationMillis = 200, easing = OneUiMotion.FluidEasing),
        label = "luminaSwitchTrack"
    )
    val thumbWidth by animateDpAsState(
        targetValue = if (isPressed && enabled) 25.dp else 21.dp,
        animationSpec = spring(dampingRatio = 0.72f, stiffness = 560f),
        label = "luminaSwitchThumbW"
    )
    val thumbOffsetX by animateDpAsState(
        targetValue = when {
            checked && isPressed && enabled -> 18.dp
            checked -> 22.dp
            else -> 3.dp
        },
        animationSpec = spring(dampingRatio = 0.76f, stiffness = 520f),
        label = "luminaSwitchThumbX"
    )

    Box(
        modifier = modifier
            .size(width = 46.dp, height = 27.dp)
            .alpha(if (enabled) 1f else 0.42f)
            .clip(CircleShape)
            .background(trackColor)
            .border(
                width = if (checked) 0.dp else 0.7.dp,
                color = if (checked) Color.Transparent else MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f),
                shape = CircleShape
            )
            .clickable(
                interactionSource = interactionSource,
                indication = null,
                enabled = enabled,
                role = Role.Switch,
                onClick = {
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    onCheckedChange(!checked)
                }
            ),
        contentAlignment = Alignment.CenterStart
    ) {
        Box(
            modifier = Modifier
                .offset(x = thumbOffsetX)
                .size(width = thumbWidth, height = 21.dp)
                .shadow(
                    elevation = if (checked) 3.dp else 1.5.dp,
                    shape = CircleShape,
                    ambientColor = Color.Black.copy(alpha = 0.25f),
                    spotColor = Color.Black.copy(alpha = 0.32f)
                )
                .clip(CircleShape)
                .background(Color.White)
        )
    }
}

/**
 * Reusable Xiaomi HyperOS / Samsung One UI spring modal dialog:
 *  - Soft dimmed backdrop (`0 -> 0.56f`), concentric `28dp` surface with subtle specular hairline rim
 *  - Silky fluid spring scale (`0.91f -> 1f`) + subtle vertical lift (`16dp -> 0dp`) on open,
 *    reversing cleanly on dismiss or Back press instead of snapping off abruptly!
 */
@Composable
fun LuminaHyperModalDialog(
    onDismissRequest: () -> Unit,
    dismissEnabled: Boolean = true,
    containerColor: Color = MaterialTheme.colorScheme.surfaceContainerHigh,
    borderColor: Color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.28f),
    maxWidth: Dp = 400.dp,
    contentPadding: PaddingValues = PaddingValues(horizontal = 22.dp, vertical = 22.dp),
    content: @Composable ColumnScope.(dismissSmooth: () -> Unit) -> Unit
) {
    val scope = rememberCoroutineScope()
    val reveal = remember { Animatable(0f) }
    var isDismissing by remember { mutableStateOf(false) }

    LaunchedEffect(Unit) {
        reveal.animateTo(
            targetValue = 1f,
            animationSpec = spring(dampingRatio = 0.84f, stiffness = 460f)
        )
    }

    fun dismissSmooth() {
        if (!dismissEnabled || isDismissing) return
        isDismissing = true
        scope.launch {
            reveal.animateTo(
                targetValue = 0f,
                animationSpec = tween(durationMillis = 155, easing = OneUiMotion.FluidEasing)
            )
            onDismissRequest()
        }
    }

    Dialog(
        onDismissRequest = ::dismissSmooth,
        properties = DialogProperties(
            usePlatformDefaultWidth = false,
            decorFitsSystemWindows = false,
            dismissOnBackPress = dismissEnabled,
            dismissOnClickOutside = false
        )
    ) {
        val dialogView = LocalView.current
        SideEffect {
            (dialogView.parent as? DialogWindowProvider)?.window?.setDimAmount(0f)
        }
        BackHandler(enabled = dismissEnabled && !isDismissing) {
            dismissSmooth()
        }

        val v = reveal.value.coerceIn(0f, 1f)
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black.copy(alpha = 0.56f * v))
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    enabled = dismissEnabled
                ) { dismissSmooth() }
                .imePadding()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp, vertical = 24.dp),
            contentAlignment = Alignment.Center
        ) {
            Surface(
                shape = RoundedCornerShape(28.dp),
                color = containerColor,
                shadowElevation = 22.dp,
                border = BorderStroke(0.75.dp, borderColor),
                modifier = Modifier
                    .fillMaxWidth()
                    .widthIn(max = maxWidth)
                    .graphicsLayer {
                        val s = 0.91f + 0.09f * v
                        scaleX = s
                        scaleY = s
                        translationY = (1f - v) * 16.dp.toPx()
                        alpha = v
                    }
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                        onClick = {}
                    )
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(contentPadding),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    content(::dismissSmooth)
                }
            }
        }
    }
}

/**
 * Balanced, thumb-ergonomic dual pill footer for HyperOS / Samsung One UI dialogs:
 * full-width symmetrical secondary + primary action pills with tactile spring press feedback.
 */
@Composable
fun LuminaDialogActionRow(
    secondaryLabel: String,
    primaryLabel: String,
    onSecondaryClick: () -> Unit,
    onPrimaryClick: () -> Unit,
    modifier: Modifier = Modifier,
    primaryEnabled: Boolean = true,
    primaryIcon: ImageVector? = null,
    primaryDestructive: Boolean = false,
    darkroomStyle: Boolean = false
) {
    val secondaryBg = if (darkroomStyle) {
        Color.White.copy(alpha = 0.10f)
    } else {
        MaterialTheme.colorScheme.surfaceContainerHighest
    }
    val secondaryText = if (darkroomStyle) {
        Color.White.copy(alpha = 0.88f)
    } else {
        MaterialTheme.colorScheme.onSurface
    }
    val primaryBg = when {
        primaryDestructive -> MaterialTheme.colorScheme.error
        else -> MaterialTheme.colorScheme.primary
    }
    val primaryText = when {
        primaryDestructive -> MaterialTheme.colorScheme.onError
        else -> MaterialTheme.colorScheme.onPrimary
    }

    Row(
        modifier = modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Surface(
            shape = RoundedCornerShape(18.dp),
            color = secondaryBg,
            modifier = Modifier
                .weight(1f)
                .height(46.dp)
                .oneUiClickable(pressedScale = 0.95f, onClick = onSecondaryClick)
        ) {
            Box(contentAlignment = Alignment.Center) {
                Text(
                    text = secondaryLabel,
                    style = MaterialTheme.typography.labelLarge.copy(
                        fontWeight = FontWeight.Medium,
                        fontSize = 14.sp
                    ),
                    color = secondaryText,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        Surface(
            shape = RoundedCornerShape(18.dp),
            color = if (primaryEnabled) primaryBg else primaryBg.copy(alpha = 0.34f),
            modifier = Modifier
                .weight(1f)
                .height(46.dp)
                .oneUiClickable(
                    enabled = primaryEnabled,
                    pressedScale = 0.95f,
                    onClick = onPrimaryClick
                )
        ) {
            Row(
                horizontalArrangement = Arrangement.Center,
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.padding(horizontal = 12.dp)
            ) {
                if (primaryIcon != null) {
                    Icon(
                        imageVector = primaryIcon,
                        contentDescription = null,
                        tint = if (primaryEnabled) primaryText else primaryText.copy(alpha = 0.55f),
                        modifier = Modifier.size(17.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                }
                Text(
                    text = primaryLabel,
                    style = MaterialTheme.typography.labelLarge.copy(
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 14.sp
                    ),
                    color = if (primaryEnabled) primaryText else primaryText.copy(alpha = 0.55f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

/**
 * Clean minimal sheet drag-handle pill matching Samsung One UI / HyperOS bottom sheets.
 */
@Composable
fun LuminaSheetHandle(
    modifier: Modifier = Modifier,
    color: Color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.32f)
) {
    Box(
        modifier = modifier
            .padding(top = 10.dp, bottom = 6.dp)
            .size(width = 36.dp, height = 4.dp)
            .clip(CircleShape)
            .background(color)
    )
}

/**
 * Reusable spring-gliding segmented pill dock (iOS / HyperOS continuous pill indicator):
 * the active selection capsule physically glides across slots on a critically-damped spring.
 */
@Composable
fun <T> LuminaSlidingSegmentBar(
    items: List<T>,
    selectedItem: T,
    onSelect: (T) -> Unit,
    labelOf: (T) -> String,
    iconOf: ((T) -> ImageVector)? = null,
    modifier: Modifier = Modifier,
    containerColor: Color = Color(0xFF14151B),
    pillColor: Color = Color(0xFF282B36),
    borderColor: Color = Color.White.copy(alpha = 0.09f),
    activeIconTint: Color = MaterialTheme.colorScheme.primary,
    activeTextColor: Color = Color.White,
    inactiveColor: Color = Color.White.copy(alpha = 0.58f),
    height: Dp = 44.dp
) {
    if (items.isEmpty()) return
    val haptic = LocalHapticFeedback.current
    val selectedIndex = items.indexOf(selectedItem).coerceAtLeast(0)
    val inset = 4.dp

    Surface(
        shape = RoundedCornerShape(50),
        color = containerColor,
        border = BorderStroke(0.75.dp, borderColor),
        modifier = modifier
            .fillMaxWidth()
            .height(height)
    ) {
        BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
            val (targetLeftDp, slotWidthDp) = LuminaControlMath.computeSlidingPillOffsetDp(
                totalWidthDp = maxWidth.value,
                horizontalInsetDp = inset.value,
                segmentCount = items.size,
                selectedIndex = selectedIndex
            )
            val animatedLeft by animateDpAsState(
                targetValue = targetLeftDp.dp,
                animationSpec = spring(dampingRatio = 0.80f, stiffness = 460f),
                label = "luminaSlidingPillX"
            )

            // Gliding active selection capsule
            Box(
                modifier = Modifier
                    .offset(x = animatedLeft)
                    .padding(vertical = inset)
                    .width(slotWidthDp.dp)
                    .fillMaxHeight()
                    .clip(RoundedCornerShape(50))
                    .background(pillColor)
                    .border(0.6.dp, Color.White.copy(alpha = 0.10f), RoundedCornerShape(50))
            )

            Row(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(horizontal = inset),
                verticalAlignment = Alignment.CenterVertically
            ) {
                items.forEach { item ->
                    val isSelected = item == selectedItem
                    val textColor by animateColorAsState(
                        targetValue = if (isSelected) activeTextColor else inactiveColor,
                        animationSpec = tween(180),
                        label = "segmentTextTint"
                    )
                    val iconTint by animateColorAsState(
                        targetValue = if (isSelected) activeIconTint else inactiveColor,
                        animationSpec = tween(180),
                        label = "segmentIconTint"
                    )
                    val pressInteraction = remember { MutableInteractionSource() }
                    val pressed by pressInteraction.collectIsPressedAsState()
                    val pressScale by animateFloatAsState(
                        targetValue = if (pressed) 0.93f else 1f,
                        animationSpec = spring(dampingRatio = 0.72f, stiffness = 620f),
                        label = "segmentPressScale"
                    )

                    Row(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxHeight()
                            .graphicsLayer {
                                scaleX = pressScale
                                scaleY = pressScale
                            }
                            .clip(RoundedCornerShape(50))
                            .clickable(
                                interactionSource = pressInteraction,
                                indication = null
                            ) {
                                if (!isSelected) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    onSelect(item)
                                }
                            }
                            .padding(horizontal = 3.dp),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        val icon = iconOf?.invoke(item)
                        if (icon != null) {
                            Icon(
                                imageVector = icon,
                                contentDescription = null,
                                tint = iconTint,
                                modifier = Modifier.size(14.dp)
                            )
                            Spacer(Modifier.width(3.5.dp))
                        }
                        Text(
                            text = labelOf(item),
                            color = textColor,
                            fontSize = 11.5.sp,
                            fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal,
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }
        }
    }
}
