package com.luminagallery.drive.ui.components

import android.content.Context
import android.os.SystemClock
import androidx.compose.animation.AnimatedVisibilityScope
import androidx.compose.animation.EnterExitState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.Easing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.Transition
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.hoverable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsHoveredAsState
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Person
import androidx.compose.material.icons.rounded.Pets
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.MutableState
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.State
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.Saver
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.AbsoluteAlignment
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.composed
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.geometry.lerp
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Outline
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.layout
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.Velocity
import androidx.compose.ui.unit.dp
import androidx.navigationevent.NavigationEvent
import coil3.ImageLoader
import coil3.compose.AsyncImage
import coil3.request.ImageRequest
import coil3.request.allowRgb565
import coil3.request.crossfade
import coil3.size.Precision
import coil3.size.Scale
import com.luminagallery.drive.LocalGalleryImageLoader
import com.luminagallery.drive.data.remote.DriveConstants
import com.luminagallery.drive.data.repository.LocalThumbnailRequest
import com.luminagallery.drive.domain.model.AlbumCoverPreview
import com.luminagallery.drive.domain.model.MediaItem
import kotlinx.coroutines.delay
import java.io.File
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/**
 * Samsung One UI 7 / 8 Motion & Tactile Interaction System:
 *  - Signature fast-out, extra-slow-in decelerate curve (`OneUiDecelerateEasing`).
 *  - Physical spring press compression (`0.94f`) & subtle S-Pen / cursor hover lift (`1.025f`)
 *    without boxy Material ripple wash leaking behind album labels.
 *  - Critically damped 120Hz shared-element photo morphing bounds transform.
 */
object OneUiMotion {
    /** Samsung One UI signature smooth decelerate curve (SineInOut / Quintic-out feel). */
    val DecelerateEasing = CubicBezierEasing(0.16f, 1f, 0.30f, 1f)

    /** Samsung One UI 7 / 8 album depth-zoom easing: instantaneous launch with long velvety settle. */
    val AlbumExpandEasing = CubicBezierEasing(0.20f, 0.96f, 0.28f, 1.0f)

    /** Apple iOS / Xiaomi HyperOS signature quintic-out fluid curve: instant touch response, silky settle. */
    val FluidEasing = CubicBezierEasing(0.22f, 1f, 0.36f, 1f)

    /**
     * Gentle Xiaomi HyperOS / Apple iOS Predictive-Back curve:
     * Tracks finger distance smoothly without violently jumping at 10% edge drag.
     */
    val HyperOsBackEasing = CubicBezierEasing(0.32f, 0.08f, 0.24f, 1.0f)

    /**
     * Ease-in commit dissolve for returning cards:
     * Keeps the shrinking rounded card crisp & solid during back-swipe drag and only melts
     * seamlessly in the final commit phase (eliminates mid-swipe ghosting & black voids!).
     */
    val BackFadeCommitEasing = CubicBezierEasing(0.58f, 0f, 1f, 0.42f)

    /**
     * Xiaomi HyperOS page push / pop curve: confident launch with a long, soft settle.
     * Used for full-width horizontal page slides (Settings, Search, Editor...).
     */
    val PageSlideEasing = CubicBezierEasing(0.22f, 0.90f, 0.24f, 1f)
    const val PAGE_SLIDE_MS = 330

    /** Predictive right-edge card pop duration so release commits smoothly regardless of drag depth. */
    const val PREDICTIVE_PAGE_POP_MS = 420

    /** Photo / album / person card bloom-out (thumbnail -> full screen): Apple iOS / HyperOS fluid curve. */
    val MorphOpenEasing = CubicBezierEasing(0.32f, 0.72f, 0.0f, 1.0f)
    const val MORPH_OPEN_MS = 320

    /** Velvety top-down cascade easing for sidebar rail & list waterfall entrances. */
    val WaterfallEasing = CubicBezierEasing(0.16f, 0.88f, 0.22f, 1.0f)

    /** NavHost transition hold budget on open so parent stays rendered through compose stall + full bloom. */
    const val MORPH_OPEN_HOLD_MS = 460

    /**
     * Photo / album / person card fly-home (full screen -> thumbnail). Smooth fluid start with a
     * velvety magnetic settle right into the exact grid slot (never an abrupt launch-out cut).
     */
    val MorphCloseEasing = CubicBezierEasing(0.26f, 0.08f, 0.16f, 1.0f)

    /**
     * Button-back / swipe-down close animation duration (first-frame-anchored local clock).
     */
    const val MORPH_CLOSE_MS = 335

    /** NavHost exit hold budget on button-back close so screen survives parent re-compose + full fly-home. */
    const val MORPH_CLOSE_HOLD_MS = 480

    /**
     * Predictive-back close budget. Slightly taller than [MORPH_CLOSE_MS] so releasing a back swipe
     * at 40%–70% progress still leaves a full, silky HyperOS fly-home arc instead of a teleport snap.
     */
    const val PREDICTIVE_MORPH_CLOSE_MS = 420

    /** Rubber-band resistance applied to live predictive-back gesture progress (fast start, soft limit). */
    fun gestureResistance(progress: Float): Float {
        val p = progress.coerceIn(0f, 1f)
        return 1f - (1f - p).pow(1.6f)
    }

    /** Depth scrim drawn over the page sitting underneath a sliding page. */
    const val PAGE_DIM_ALPHA = 0.28f

    /** Critically damped Apple/HyperOS fluid spring (zero jarring bounce, silky settle). */
    fun <T> fluidSpring() = spring<T>(
        dampingRatio = 0.90f,
        stiffness = 380f
    )

    /** Snappy yet silky spring used for press bounce, filmstrip expansion & micro-interactions. */
    fun <T> snappySpring() = spring<T>(
        dampingRatio = 0.78f,
        stiffness = 480f
    )

    /** Smooth no-bounce spring for grid reflow and layout transitions. */
    fun <T> smoothPlacementSpring() = spring<T>(
        dampingRatio = 0.86f,
        stiffness = 380f
    )
}

/**
 * Samsung One UI tactile press + hover modifier:
 * Replaces boxy Material ripples with smooth physical spring compression on touch
 * and a subtle lift on hover (S-Pen / DeX / Phone Link mouse).
 */
@OptIn(ExperimentalFoundationApi::class)
fun Modifier.oneUiClickable(
    enabled: Boolean = true,
    pressedScale: Float = 0.94f,
    hoveredScale: Float = 1.022f,
    onLongClick: (() -> Unit)? = null,
    onClick: () -> Unit
): Modifier = composed {
    val interactionSource = remember { MutableInteractionSource() }
    val isPressed by interactionSource.collectIsPressedAsState()
    val isHovered by interactionSource.collectIsHoveredAsState()

    val scale by animateFloatAsState(
        targetValue = when {
            !enabled -> 1f
            isPressed -> pressedScale
            isHovered -> hoveredScale
            else -> 1f
        },
        animationSpec = spring(
            dampingRatio = 0.72f,
            stiffness = 560f
        ),
        label = "oneUiScale"
    )

    val clickMod = if (onLongClick != null) {
        Modifier.combinedClickable(
            interactionSource = interactionSource,
            indication = null,
            enabled = enabled,
            onClick = onClick,
            onLongClick = onLongClick
        )
    } else {
        Modifier.clickable(
            interactionSource = interactionSource,
            indication = null,
            enabled = enabled,
            onClick = onClick
        )
    }

    this
        .graphicsLayer {
            scaleX = scale
            scaleY = scale
        }
        .hoverable(interactionSource = interactionSource, enabled = enabled)
        .then(clickMod)
}

/**
 * Subtle Samsung One UI press dimming & hover rim sheen layered strictly inside a rounded cover.
 */
@Composable
fun BoxScope.OneUiCoverHighlightOverlay(
    isPressed: Boolean,
    isHovered: Boolean,
    shape: Shape = RoundedCornerShape(18.dp),
    hoverBorderWidth: Dp = 1.2.dp
) {
    val pressAlpha by animateFloatAsState(
        targetValue = if (isPressed) 0.16f else 0f,
        animationSpec = tween(durationMillis = if (isPressed) 90 else 180),
        label = "coverPressScrim"
    )
    val hoverAlpha by animateFloatAsState(
        targetValue = if (isHovered && !isPressed) 1f else 0f,
        animationSpec = tween(durationMillis = 160),
        label = "coverHoverGlow"
    )

    if (pressAlpha > 0.005f) {
        Box(
            modifier = Modifier
                .matchParentSize()
                .background(Color.Black.copy(alpha = pressAlpha), shape)
        )
    }
    if (hoverAlpha > 0.005f) {
        Box(
            modifier = Modifier
                .matchParentSize()
                .background(Color.White.copy(alpha = 0.06f * hoverAlpha), shape)
                .border(
                    width = hoverBorderWidth,
                    color = Color.White.copy(alpha = 0.24f * hoverAlpha),
                    shape = shape
                )
        )
    }
}

@Immutable
private data class MorphRoundRectShape(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val radius: Float
) : Shape {
    override fun createOutline(
        size: Size,
        layoutDirection: LayoutDirection,
        density: Density
    ): Outline = Outline.Rounded(
        RoundRect(
            left = left,
            top = top,
            right = right,
            bottom = bottom,
            cornerRadius = CornerRadius(radius, radius)
        )
    )
}

@Immutable
private data class MorphAsymmetricRoundRectShape(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val topStart: Float,
    val topEnd: Float,
    val bottomEnd: Float,
    val bottomStart: Float
) : Shape {
    override fun createOutline(
        size: Size,
        layoutDirection: LayoutDirection,
        density: Density
    ): Outline = Outline.Rounded(
        RoundRect(
            left = left,
            top = top,
            right = right,
            bottom = bottom,
            topLeftCornerRadius = CornerRadius(topStart, topStart),
            topRightCornerRadius = CornerRadius(topEnd, topEnd),
            bottomRightCornerRadius = CornerRadius(bottomEnd, bottomEnd),
            bottomLeftCornerRadius = CornerRadius(bottomStart, bottomStart)
        )
    )
}

/**
 * Pure-Kotlin geometry for true per-tile collage morphing between a collapsed split-cover
 * (`CollectionCoverArtwork` 1/2/3/4 layout) and the exact child folder cards inside the opened
 * Collection or multi-subfolder Drive Folder (100% deterministic & JVM unit-testable).
 */
internal object CollageMorphMath {
    data class CornerRadiiPx(
        val topStart: Float,
        val topEnd: Float,
        val bottomEnd: Float,
        val bottomStart: Float
    )

    fun tileSourceRect(
        collageRect: Rect,
        index: Int,
        count: Int,
        gapPx: Float
    ): Rect {
        val w = collageRect.width.coerceAtLeast(1f)
        val h = collageRect.height.coerceAtLeast(1f)
        val l = collageRect.left
        val t = collageRect.top
        val r = collageRect.right
        val b = collageRect.bottom
        val safeGap = gapPx.coerceIn(0f, min(w, h) * 0.2f)
        val halfW = (w - safeGap) * 0.5f
        val halfH = (h - safeGap) * 0.5f

        return when {
            count <= 1 -> collageRect
            count == 2 -> when (index) {
                0 -> Rect(l, t, l + halfW, b)
                else -> Rect(l + halfW + safeGap, t, r, b)
            }
            count == 3 -> when (index) {
                0 -> Rect(l, t, l + halfW, b)
                1 -> Rect(l + halfW + safeGap, t, r, t + halfH)
                else -> Rect(l + halfW + safeGap, t + halfH + safeGap, r, b)
            }
            else -> when (index) {
                0 -> Rect(l, t, l + halfW, t + halfH)
                1 -> Rect(l + halfW + safeGap, t, r, t + halfH)
                2 -> Rect(l, t + halfH + safeGap, l + halfW, b)
                else -> Rect(l + halfW + safeGap, t + halfH + safeGap, r, b)
            }
        }
    }

    fun tileCornersPx(
        index: Int,
        count: Int,
        outerRadiusPx: Float,
        openProgress: Float,
        openRadiusPx: Float = outerRadiusPx
    ): CornerRadiiPx {
        val p = openProgress.coerceIn(0f, 1f)
        val oBase = outerRadiusPx.coerceAtLeast(0f)
        val oTarget = openRadiusPx.coerceAtLeast(0f)
        val outer = oBase + (oTarget - oBase) * p
        val inner = oTarget * p.pow(0.75f)
        return when {
            count <= 1 -> CornerRadiiPx(outer, outer, outer, outer)
            count == 2 -> when (index) {
                0 -> CornerRadiiPx(outer, inner, inner, outer)
                else -> CornerRadiiPx(inner, outer, outer, inner)
            }
            count == 3 -> when (index) {
                0 -> CornerRadiiPx(outer, inner, inner, outer)
                1 -> CornerRadiiPx(inner, outer, inner, inner)
                else -> CornerRadiiPx(inner, inner, outer, inner)
            }
            else -> when (index) {
                0 -> CornerRadiiPx(outer, inner, inner, inner)
                1 -> CornerRadiiPx(inner, outer, inner, inner)
                2 -> CornerRadiiPx(inner, inner, inner, outer)
                else -> CornerRadiiPx(inner, inner, outer, inner)
            }
        }
    }

    /**
     * Projects a settled child cover rect in the screen's `[0..W, 0..H]` coordinate space through
     * the frame's `flight = 0f` morph transform (identity on normal open/button-back; exact
     * window-space location when releasing a predictive-back card preview).
     */
    fun projectLocalRectThroughMorph(
        localRect: Rect,
        contentFrame: Rect,
        startFrame: Rect,
        cropBias: Float
    ): Rect {
        val uScale = morphScale(contentFrame, startFrame)
        val localClip = morphClipRect(contentFrame, startFrame, uScale, cropBias.coerceIn(0f, 1f))
        val cx = startFrame.center.x + (localRect.center.x - localClip.center.x) * uScale
        val cy = startFrame.center.y + (localRect.center.y - localClip.center.y) * uScale
        val hw = localRect.width * uScale * 0.5f
        val hh = localRect.height * uScale * 0.5f
        return Rect(cx - hw, cy - hh, cx + hw, cy + hh)
    }

    /**
     * Returns true when a tapped folder card's normalized screen center `(originX, originY)` is
     * close to the top-left 2x2 child grid anchor `(0.36, 0.30)`. Folders further away (bottom row
     * or bottom corners where `originY > 0.60` or weighted travel `> 0.34`) still use true 1:1
     * per-tile collage flight via [interpolateTileRect] with a cohesive long-travel arc & early
     * size bloom so the preview covers grow smoothly into their opened slots from anywhere on screen.
     */
    fun isPerTileCollageWithinReach(originX: Float, originY: Float): Boolean {
        val ox = originX.coerceIn(0f, 1f)
        val oy = originY.coerceIn(0f, 1f)
        if (oy > 0.60f) return false
        val dx = (ox - 0.36f) * 0.45f
        val dy = oy - 0.30f
        val travel = kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat()
        return travel <= 0.34f
    }

    /**
     * Interpolates a flying collage tile between its settled [openRect] (`flight = 0f`) and its
     * collapsed slot inside the folder cover [collapsedRect] (`flight = 1f`).
     *
     * Near/top-half origins (`isLongTravel = false`) use direct linear interpolation.
     * Bottom-of-screen long-travel origins (`isLongTravel = true`) apply a gentle inward arc and
     * slightly earlier size bloom on open (mirrored cleanly on close) so all 2..4 preview tiles
     * stay locked in one bold, cohesive formation with zero streaking or scatter.
     */
    fun interpolateTileRect(
        openRect: Rect,
        collapsedRect: Rect,
        flight: Float,
        isLongTravel: Boolean,
        closing: Boolean
    ): Rect {
        val f = flight.coerceIn(0f, 1f)
        if (!isLongTravel || f <= 0.0005f || f >= 0.9995f) {
            return lerp(openRect, collapsedRect, f)
        }
        val xFlight = if (!closing) f.pow(1.12f) else 1f - (1f - f).pow(1.10f)
        val yFlight = f
        val sizeFlight = if (!closing) f.pow(1.18f) else f
        val cx = openRect.center.x + (collapsedRect.center.x - openRect.center.x) * xFlight
        val cy = openRect.center.y + (collapsedRect.center.y - openRect.center.y) * yFlight
        val w = (openRect.width + (collapsedRect.width - openRect.width) * sizeFlight).coerceAtLeast(1f)
        val h = (openRect.height + (collapsedRect.height - openRect.height) * sizeFlight).coerceAtLeast(1f)
        return Rect(cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f)
    }
}

@Immutable
sealed interface AlbumCoverMorphInfo {
    data class Single(
        val preview: AlbumCoverPreview,
        val isUnmeteredWifi: Boolean,
        val showDriveBadge: Boolean = false
    ) : AlbumCoverMorphInfo

    data class Collage(
        val previews: List<AlbumCoverPreview>,
        val showDriveBadge: Boolean,
        val isUnmeteredWifi: Boolean
    ) : AlbumCoverMorphInfo

    data class Person(
        val cropPath: String?,
        val isPet: Boolean = false
    ) : AlbumCoverMorphInfo
}

/**
 * Classifies how the current non-morph / morph navigation pop is being driven so page frames
 * know synchronously on Frame 0 whether NavHost is sliding linearly, holding for a right-edge
 * HyperOS card lift, running a button-pop eased slide, or running a rect morph.
 */
enum class PopTransitionMode {
    NONE,
    SLIDE_BUTTON,
    PREDICTIVE_LEFT_SLIDE,
    PREDICTIVE_RIGHT_CARD,
    MORPH
}

/**
 * Holds a reference to the current screen's untransformed full-screen [LayoutCoordinates].
 * Measuring item bounds via `screenCoords.localBoundingBoxOf(itemCoords, clipBounds = false)`
 * returns exact `[0..screenW, 0..screenH]` coordinates even while the screen itself is mid-morph
 * (e.g. scaled to 0.3x during album open) or mid-slide during a navigation transition!
 */
@Stable
class ScreenCoordsHolder {
    var coords: LayoutCoordinates? = null
}

val LocalScreenRootCoords = staticCompositionLocalOf<ScreenCoordsHolder?> { null }
val LocalNavScopeId = staticCompositionLocalOf<String?> { null }

/**
 * Computes an item's exact pixel rectangle in its screen's settled `[0..screenW, 0..screenH]`
 * coordinate space, completely immune to ancestor morph/slide `graphicsLayer` transforms.
 */
fun computeSettledScreenBounds(
    itemCoords: LayoutCoordinates,
    screenHolder: ScreenCoordsHolder?
): Rect? {
    if (!itemCoords.isAttached) return null
    val screenCoords = screenHolder?.coords
    if (screenCoords != null && screenCoords.isAttached) {
        val localRect = runCatching {
            screenCoords.localBoundingBoxOf(itemCoords, clipBounds = false)
        }.getOrNull()
        if (localRect != null &&
            localRect.left.isFinite() && localRect.top.isFinite() &&
            localRect.right.isFinite() && localRect.bottom.isFinite() &&
            localRect.width >= 4f && localRect.height >= 4f
        ) {
            return localRect
        }
    }
    val rootRect = runCatching { itemCoords.boundsInRoot() }.getOrNull() ?: return null
    return rootRect.takeIf {
        it.left.isFinite() && it.top.isFinite() &&
            it.right.isFinite() && it.bottom.isFinite() &&
            it.width >= 4f && it.height >= 4f
    }
}

/**
 * Tracks the exact normalized screen center (`TransformOrigin`), route-scoped pixel bounding rects,
 * and cover/item/person handoff metadata for every album card, person avatar, and photo tile so
 * open/close animations expand directly OUT of the exact tapped item and collapse seamlessly BACK
 * into it without cross-screen collisions or stale off-screen coordinates.
 */
@Stable
class AlbumTransitionOriginTracker {
    var lastOrigin: TransformOrigin = TransformOrigin.Center
        private set

    var lastBounds: Rect? = null
        private set

    /** Most recently tapped MediaItem for instant frame-0 Viewer rendering (zero black spinner flash). */
    var lastTappedMediaItem: MediaItem? = null
        private set

    private fun <V> lruMap(maxEntries: Int): LinkedHashMap<String, V> =
        object : LinkedHashMap<String, V>(64, 0.75f, true) {
            override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, V>?): Boolean =
                size > maxEntries
        }

    private data class TrackedBoundsEntry(
        val rect: Rect,
        val token: Int
    )

    private val originByKey = lruMap<TransformOrigin>(MAX_TRACKED_ENTRIES)
    private val boundsByKey = lruMap<Rect>(MAX_TRACKED_ENTRIES)
    private val scopedBoundsByKey = lruMap<TrackedBoundsEntry>(MAX_TRACKED_ENTRIES * 2)
    private val albumCoverByKey = lruMap<MutableState<AlbumCoverMorphInfo?>>(MAX_TRACKED_ENTRIES)
    private val morphEnabledByEntryId = mutableStateMapOf<String, Boolean>()
    private val predictiveEntryIds = mutableSetOf<String>()

    private var nextBoundsToken = 1
    private var activeMorphOwnerEntryId: String? = null
    private var activeMorphIsEntering: Boolean = false
    private var watchedTargetOwnerEntryId: String? = null
    private var watchedTargetKey: String? = null

    private var watchedChildOwnerEntryId: String? = null
    private var watchedChildScopeId: String? = null
    private var watchedChildKeys: Set<String> = emptySet()

    private var activeCollageChildOwnerEntryId: String? = null
    private var activeCollageChildScopeId by mutableStateOf<String?>(null)
    private var activeCollageChildKeys by mutableStateOf<Set<String>>(emptySet())
    private var activeCollageChildPredicate: ((String) -> Boolean)? = null

    /**
     * Incremented ONLY when the actively watched morph target key's bounds are updated/cleared.
     * Lets `HyperOsRectMorphFrame` wake up on the exact frame `ReturnMorphScrollEffect` scrolls an
     * off-screen tile into view, with zero recomposition cost during normal scrolling!
     */
    var boundsRevision by mutableIntStateOf(0)
        private set

    /**
     * Key of the grid tile, album cover, or person avatar currently in-flight (`"media_<id>"`,
     * `<folderId>`, `"person_<id>"`). Paired with [activeMorphScopeId] so ONLY the source item
     * on the exact parent screen vacates its slot (`alpha = 0f`), eliminating double-image ghosting.
     */
    var activeMorphKey by mutableStateOf<String?>(null)
        private set

    var activeMorphScopeId by mutableStateOf<String?>(null)
        private set

    fun isSourceHidden(scopeId: String?, key: String): Boolean {
        if (activeMorphKey == key) {
            val targetScope = activeMorphScopeId
            if (targetScope == null || scopeId == null || targetScope == scopeId) return true
        }
        if (scopeId != null && scopeId == activeCollageChildScopeId && key in activeCollageChildKeys) {
            val pred = activeCollageChildPredicate
            return pred == null || pred(key)
        }
        return false
    }

    fun watchChildKeys(entryId: String, scopeId: String, keys: Set<String>) {
        watchedChildOwnerEntryId = entryId
        watchedChildScopeId = scopeId
        watchedChildKeys = keys
    }

    fun clearWatchedChildKeys(entryId: String) {
        if (watchedChildOwnerEntryId == entryId) {
            watchedChildOwnerEntryId = null
            watchedChildScopeId = null
            watchedChildKeys = emptySet()
        }
    }

    fun setActiveCollageChildren(
        entryId: String,
        scopeId: String?,
        keys: Set<String>,
        drawPhaseHidePredicate: ((String) -> Boolean)? = null
    ) {
        if (keys.isNotEmpty() && scopeId != null) {
            activeCollageChildOwnerEntryId = entryId
            activeCollageChildPredicate = drawPhaseHidePredicate
            if (activeCollageChildScopeId != scopeId) activeCollageChildScopeId = scopeId
            if (activeCollageChildKeys != keys) activeCollageChildKeys = keys
        } else if (activeCollageChildOwnerEntryId == entryId) {
            activeCollageChildOwnerEntryId = null
            activeCollageChildPredicate = null
            if (activeCollageChildScopeId != null) activeCollageChildScopeId = null
            if (activeCollageChildKeys.isNotEmpty()) activeCollageChildKeys = emptySet()
        }
    }

    fun clearActiveCollageChildren(entryId: String) {
        if (activeCollageChildOwnerEntryId == entryId) {
            activeCollageChildOwnerEntryId = null
            activeCollageChildPredicate = null
            if (activeCollageChildScopeId != null) activeCollageChildScopeId = null
            if (activeCollageChildKeys.isNotEmpty()) activeCollageChildKeys = emptySet()
        }
    }

    fun setActiveMorph(
        entryId: String,
        key: String?,
        scopeId: String? = null,
        isEntering: Boolean = true
    ) {
        if (key != null) {
            // Never let a stale closing entry steal morph ownership from a newly entering entry.
            if (!isEntering && activeMorphOwnerEntryId != null && activeMorphOwnerEntryId != entryId && activeMorphIsEntering) {
                return
            }
            activeMorphOwnerEntryId = entryId
            activeMorphIsEntering = isEntering
            if (activeMorphKey != key) activeMorphKey = key
            if (activeMorphScopeId != scopeId) activeMorphScopeId = scopeId
        } else if (activeMorphOwnerEntryId == entryId) {
            activeMorphOwnerEntryId = null
            activeMorphIsEntering = false
            if (activeMorphKey != null) activeMorphKey = null
            if (activeMorphScopeId != null) activeMorphScopeId = null
        }
    }

    fun clearActiveMorph(entryId: String) {
        if (activeMorphOwnerEntryId == entryId) {
            activeMorphOwnerEntryId = null
            activeMorphIsEntering = false
            if (activeMorphKey != null) activeMorphKey = null
            if (activeMorphScopeId != null) activeMorphScopeId = null
        }
    }

    fun watchTargetKey(entryId: String, key: String?) {
        if (key != null) {
            watchedTargetOwnerEntryId = entryId
            watchedTargetKey = key
        } else if (watchedTargetOwnerEntryId == entryId) {
            watchedTargetOwnerEntryId = null
            watchedTargetKey = null
        }
    }

    fun clearWatchedTargetKey(entryId: String) {
        if (watchedTargetOwnerEntryId == entryId) {
            watchedTargetOwnerEntryId = null
            watchedTargetKey = null
        }
    }

    fun recordTappedMediaItem(item: MediaItem) {
        lastTappedMediaItem = item
    }

    fun recordAlbumCover(key: String, info: AlbumCoverMorphInfo?) {
        albumCoverByKey.getOrPut(key) { mutableStateOf(null) }.value = info
    }

    fun albumCoverFor(key: String?): AlbumCoverMorphInfo? =
        if (key != null) albumCoverByKey[key]?.value else null

    fun setMorphEnabled(entryId: String, enabled: Boolean) {
        if (morphEnabledByEntryId.size > 64) {
            morphEnabledByEntryId.clear()
        }
        morphEnabledByEntryId[entryId] = enabled
    }

    fun isMorphEnabled(entryId: String): Boolean = morphEnabledByEntryId[entryId] ?: false

    fun setPredictivePopEntry(entryId: String, predictive: Boolean) {
        if (predictive) {
            if (predictiveEntryIds.size > 32) predictiveEntryIds.clear()
            predictiveEntryIds.add(entryId)
        } else {
            predictiveEntryIds.remove(entryId)
        }
    }

    fun isPredictivePopEntry(entryId: String): Boolean = entryId in predictiveEntryIds

    /** Direction of the navigation transition currently running (true = back / pop). */
    var lastNavWasPop: Boolean = false
        private set

    /** Active pop mode set synchronously inside NavHost's transition lambdas. */
    var activePopMode: PopTransitionMode = PopTransitionMode.NONE
        private set

    /** Duration matching the currently active non-morph page transition. */
    var activePageSlideDurationMs: Int = OneUiMotion.PAGE_SLIDE_MS
        private set

    /**
     * True while a system back gesture is in progress (finger down). The NavHost seeks its
     * transition with the gesture progress during this time; frames use it to switch from the
     * eased animation curves to direct finger tracking.
     */
    var backGestureActive by mutableStateOf(false)
        private set

    /** Edge the current / last back gesture started from (NavigationEvent.EDGE_*). */
    var backGestureEdge: Int = 0
        private set

    /** Finger Y where the current / last back gesture started (px, window coordinates). */
    private var backGestureStartY = Float.NaN

    /** Latest finger Y of the current / last back gesture. Snapshot state so cards re-draw on move. */
    private var backGestureTouchY by mutableFloatStateOf(Float.NaN)

    /** Vertical finger travel of the current / last back gesture (0 when unknown). */
    fun backGestureDeltaY(): Float {
        val start = backGestureStartY
        val now = backGestureTouchY
        return if (start.isFinite() && now.isFinite()) now - start else 0f
    }

    fun onBackGesture(active: Boolean, swipeEdge: Int, touchY: Float = Float.NaN) {
        if (active) {
            if (!backGestureActive) {
                backGestureStartY = touchY
            }
            backGestureEdge = swipeEdge
            backGestureTouchY = touchY
        }
        if (backGestureActive != active) backGestureActive = active
    }

    /** Whether the page underneath a sliding page should receive the depth scrim. */
    var dimBackgroundPage: Boolean = true
        private set

    /**
     * Current fitted media bounds in root coordinates, including any swipe displacement.
     * Evaluated in the layer so the close morph can start at the dragged position.
     */
    var viewerContentRectProvider: (() -> Rect?)? = null

    /** Current Viewer background opacity (drops while dragging the photo down to dismiss). */
    var viewerBackdropAlphaProvider: (() -> Float)? = null

    /** Current Viewer corner radius in px during swipe-down drag so close morph has zero corner snap. */
    var viewerCornerRadiusPxProvider: (() -> Float)? = null

    fun notePush(dimBackground: Boolean) {
        lastNavWasPop = false
        dimBackgroundPage = dimBackground
        activePopMode = PopTransitionMode.NONE
        activePageSlideDurationMs = OneUiMotion.PAGE_SLIDE_MS
    }

    fun notePop(
        dimBackground: Boolean,
        mode: PopTransitionMode = if (dimBackground) PopTransitionMode.SLIDE_BUTTON else PopTransitionMode.MORPH,
        swipeEdge: Int? = null
    ) {
        lastNavWasPop = true
        dimBackgroundPage = dimBackground
        activePopMode = mode
        if (swipeEdge != null) {
            backGestureEdge = swipeEdge
        }
        activePageSlideDurationMs = when (mode) {
            PopTransitionMode.PREDICTIVE_RIGHT_CARD -> OneUiMotion.PREDICTIVE_PAGE_POP_MS
            else -> OneUiMotion.PAGE_SLIDE_MS
        }
    }

    fun record(key: String, normalizedX: Float, normalizedY: Float) {
        val origin = TransformOrigin(
            pivotFractionX = normalizedX.coerceIn(0.12f, 0.88f),
            pivotFractionY = normalizedY.coerceIn(0.12f, 0.88f)
        )
        lastOrigin = origin
        originByKey[key] = origin
    }

    private fun scopedKey(scopeId: String, key: String): String = "$scopeId|$key"

    fun allocateBoundsToken(): Int = nextBoundsToken++

    fun recordBounds(
        key: String,
        boundsInRoot: Rect,
        rootWidth: Float,
        rootHeight: Float,
        markAsLast: Boolean = false,
        scopeId: String? = null,
        token: Int = 0
    ) {
        if (boundsInRoot.width < 4f || boundsInRoot.height < 4f) return
        if (!boundsInRoot.left.isFinite() || !boundsInRoot.top.isFinite() ||
            !boundsInRoot.right.isFinite() || !boundsInRoot.bottom.isFinite()
        ) return

        val sKey = if (scopeId != null) scopedKey(scopeId, key) else null
        val existing = if (sKey != null) scopedBoundsByKey[sKey]?.rect else boundsByKey[key]
        val meaningfullyChanged = existing == null ||
            kotlin.math.abs(existing.left - boundsInRoot.left) >= 0.5f ||
            kotlin.math.abs(existing.top - boundsInRoot.top) >= 0.5f ||
            kotlin.math.abs(existing.right - boundsInRoot.right) >= 0.5f ||
            kotlin.math.abs(existing.bottom - boundsInRoot.bottom) >= 0.5f
        if (!meaningfullyChanged && !markAsLast) return

        boundsByKey[key] = boundsInRoot
        if (sKey != null) {
            scopedBoundsByKey[sKey] = TrackedBoundsEntry(boundsInRoot, token)
        }
        if (rootWidth > 0f && rootHeight > 0f) {
            val origin = TransformOrigin(
                pivotFractionX = (boundsInRoot.center.x / rootWidth).coerceIn(0.08f, 0.92f),
                pivotFractionY = (boundsInRoot.center.y / rootHeight).coerceIn(0.08f, 0.92f)
            )
            originByKey[key] = origin
            if (markAsLast) {
                lastOrigin = origin
                lastBounds = boundsInRoot
            }
        } else if (markAsLast) {
            lastBounds = boundsInRoot
        }
        if (key == watchedTargetKey ||
            key == activeMorphKey ||
            (scopeId != null && scopeId == watchedChildScopeId && key in watchedChildKeys)
        ) {
            boundsRevision += 1
        }
    }

    /**
     * Clears bounds for an item that scrolled off-screen while its screen was active (`RESUMED`),
     * preventing stale off-screen coordinates from ever hijacking a return morph.
     */
    fun clearBounds(key: String, scopeId: String?, token: Int) {
        if (scopeId != null) {
            val sKey = scopedKey(scopeId, key)
            val existing = scopedBoundsByKey[sKey]
            if (existing != null && existing.token == token) {
                scopedBoundsByKey.remove(sKey)
                if (key == watchedTargetKey ||
                    key == activeMorphKey ||
                    (scopeId == watchedChildScopeId && key in watchedChildKeys)
                ) {
                    boundsRevision += 1
                }
            }
        }
    }

    internal fun trackedBoundsCount(): Int = boundsByKey.size

    companion object {
        internal const val MAX_TRACKED_ENTRIES = 256
    }

    fun originFor(key: String?): TransformOrigin =
        if (key != null) originByKey[key] ?: lastOrigin else lastOrigin

    fun originForOrCenter(key: String?): TransformOrigin =
        if (key != null) originByKey[key] ?: TransformOrigin.Center else TransformOrigin.Center

    fun boundsFor(
        key: String?,
        fallbackToLast: Boolean = false,
        scopeId: String? = null
    ): Rect? {
        if (key != null) {
            if (scopeId != null) {
                scopedBoundsByKey[scopedKey(scopeId, key)]?.rect?.let { return it }
                // If this screen has recorded scoped bounds for other items, do NOT fall back to
                // another screen's stale bounds for the same key!
                val hasAnyScopedEntryForScope = scopedBoundsByKey.keys.any { it.startsWith("$scopeId|") }
                if (hasAnyScopedEntryForScope) {
                    return if (fallbackToLast) lastBounds else null
                }
            }
            boundsByKey[key]?.let { return it }
        }
        return if (fallbackToLast) lastBounds else null
    }

    /**
     * Strict scoped lookup that NEVER falls back to global or another screen's bounds.
     * Used by per-tile collage morphs so Frame 0 before child layout never snaps to stale rects.
     */
    fun strictScopedBoundsFor(scopeId: String, key: String): Rect? =
        scopedBoundsByKey[scopedKey(scopeId, key)]?.rect

    fun hasBoundsFor(key: String?, scopeId: String? = null): Boolean =
        boundsFor(key = key, fallbackToLast = false, scopeId = scopeId) != null
}

val LocalAlbumTransitionOrigin = staticCompositionLocalOf { AlbumTransitionOriginTracker() }

/**
 * Linear 0f (settled / Visible) -> 1f (off-stage) page fraction that runs in lock-step with the
 * HyperOS page slide. It is linear on purpose: during Android predictive back the NavHost seeks the
 * transition with the raw gesture progress, so this value *is* the finger progress. Easing is
 * applied in the draw phase instead (see [PageSlideMotion]).
 * Uses `snap()` when the page is not sliding (e.g. morph open/close) so this helper NEVER keeps
 * NavHost's outer Transition alive past the morph animation's exact duration!
 */
@Composable
private fun AnimatedVisibilityScope.rememberLinearPageFraction(
    tracker: AlbumTransitionOriginTracker
): State<Float> =
    transition.animateFloat(
        transitionSpec = {
            if (tracker.dimBackgroundPage) {
                tween(durationMillis = tracker.activePageSlideDurationMs, easing = LinearEasing)
            } else {
                snap()
            }
        },
        label = "hyperOsPageFraction"
    ) { state -> if (state == EnterExitState.Visible) 0f else 1f }

/**
 * Remembers where a predictive-back gesture was released so the commit animation continues
 * seamlessly from the exact pose the finger left behind (instead of snapping onto the eased curve).
 * Pure draw-phase bookkeeping: idempotent, so several graphicsLayer blocks may call it per frame.
 */
internal class PredictiveSeekHandoff {
    private var wasSeeking = false
    private var lastSeekProgress = 0f

    /** >= 0 once a seek gesture was released into its commit animation, otherwise -1. */
    var releaseProgress = -1f
        private set

    fun update(progress: Float, seeking: Boolean, settled: Boolean) {
        when {
            settled -> {
                wasSeeking = false
                lastSeekProgress = 0f
                releaseProgress = -1f
            }
            seeking -> {
                wasSeeking = true
                lastSeekProgress = progress
                releaseProgress = -1f
            }
            wasSeeking -> {
                wasSeeking = false
                releaseProgress = lastSeekProgress.coerceIn(0f, 0.98f)
            }
        }
    }
}

/**
 * Draw-phase state for non-morph page transitions:
 *  - Regular push / button pop: NavHost already applies [OneUiMotion.PageSlideEasing], so this
 *    class supplies clean eased progress for the depth scrim & fading leading-edge shadow.
 *  - Left-edge predictive back (`PREDICTIVE_LEFT_SLIDE`): NavHost runs linearly so the page tracks
 *    the thumb 1:1 while held, and on release applies a smooth C0-continuous eased settle from the
 *    exact released position.
 *  - Right-edge predictive back (`PREDICTIVE_RIGHT_CARD`): NavHost holds both pages still while
 *    this class renders a HyperOS rounded floating card that follows the right thumb organically
 *    and dissolves/glides smoothly on commit (zero backwards-moving slide!).
 */
private class PageSlideMotion(
    private val transition: Transition<EnterExitState>,
    private val tracker: AlbumTransitionOriginTracker,
    private val fraction: State<Float>
) {
    private val handoff = PredictiveSeekHandoff()

    val isEntering: Boolean get() = transition.targetState == EnterExitState.Visible

    fun linearProgress(): Float? {
        val settled = transition.currentState == transition.targetState
        if (settled || !tracker.dimBackgroundPage) {
            handoff.update(0f, seeking = false, settled = true)
            return null
        }
        val q = fraction.value.coerceIn(0f, 1f)
        val p = if (isEntering) 1f - q else q
        val seeking = tracker.lastNavWasPop && tracker.backGestureActive
        handoff.update(p, seeking, settled = false)
        return p
    }

    val releaseProgress: Float get() = handoff.releaseProgress

    /** Visual progress for horizontal slide modes (0 = settled, 1 = off-stage). */
    fun slideVisualProgress(): Float? {
        val p = linearProgress() ?: return null
        val mode = tracker.activePopMode
        val seeking = tracker.lastNavWasPop && tracker.backGestureActive
        val release = handoff.releaseProgress
        if (mode == PopTransitionMode.PREDICTIVE_LEFT_SLIDE) {
            return when {
                seeking -> p
                release >= 0f && p < release - 0.0005f -> p
                release >= 0f -> {
                    val local = ((p - release) / (1f - release).coerceAtLeast(0.02f)).coerceIn(0f, 1f)
                    release + (1f - release) * OneUiMotion.PageSlideEasing.transform(local)
                }
                else -> OneUiMotion.PageSlideEasing.transform(p)
            }
        }
        return OneUiMotion.PageSlideEasing.transform(p)
    }
}

/**
 * Xiaomi HyperOS / Apple iOS depth scrim, leading-edge shadow, and dual-edge predictive back:
 *  - Push & button pop: crisp horizontal slide with smooth depth scrim on the page underneath and
 *    a soft leading-edge shadow that fades gracefully at both ends (zero pop-off on last frame).
 *  - Left-edge predictive back: exact 1:1 finger-tracked slide with 1/4 parallax & smooth release.
 *  - Right-edge predictive back: HyperOS rounded card lift following the right thumb smoothly
 *    leftward + vertically, with soft emergence on the page underneath and silky commit dissolve.
 */
private fun Modifier.hyperOsPageMotion(
    motion: PageSlideMotion,
    tracker: AlbumTransitionOriginTracker,
    enabled: () -> Boolean = { true }
): Modifier = this
    .graphicsLayer {
        translationX = 0f
        translationY = 0f
        scaleX = 1f
        scaleY = 1f
        alpha = 1f
        shadowElevation = 0f
        clip = false
        if (!enabled() || !tracker.dimBackgroundPage) return@graphicsLayer

        val p = motion.linearProgress() ?: return@graphicsLayer
        val mode = tracker.activePopMode
        val entering = motion.isEntering
        val isUnderneath = if (tracker.lastNavWasPop) entering else !entering

        when (mode) {
            PopTransitionMode.PREDICTIVE_LEFT_SLIDE -> {
                // NavHost drives a linear slide; apply smooth eased commit correction after release.
                val visual = motion.slideVisualProgress() ?: return@graphicsLayer
                if (visual != p) {
                    val span = if (entering) size.width / 4f else size.width
                    translationX = span * (visual - p)
                }
            }

            PopTransitionMode.PREDICTIVE_RIGHT_CARD -> {
                val seeking = tracker.backGestureActive
                val release = motion.releaseProgress
                val cancelling = release >= 0f && p < release - 0.0005f
                val committing = !seeking && !cancelling
                val effectiveRelease = release.coerceAtLeast(0f)

                val previewAmt = if (committing) {
                    OneUiMotion.gestureResistance(effectiveRelease)
                } else {
                    OneUiMotion.gestureResistance(p)
                }
                val commitEased = if (committing) {
                    val local = ((p - effectiveRelease) / (1f - effectiveRelease).coerceAtLeast(0.02f)).coerceIn(0f, 1f)
                    OneUiMotion.PageSlideEasing.transform(local)
                } else {
                    0f
                }

                if (isUnderneath) {
                    val sAtRelease = 0.968f + 0.032f * previewAmt
                    val s = if (committing) {
                        sAtRelease + (1f - sAtRelease) * commitEased
                    } else {
                        sAtRelease
                    }
                    scaleX = s
                    scaleY = s
                } else {
                    val followRamp = (previewAmt / 0.22f).coerceIn(0f, 1f)
                    val follow = followRamp * followRamp * (3f - 2f * followRamp)
                    val dy = (tracker.backGestureDeltaY() * 0.22f)
                        .coerceIn(-size.height * 0.09f, size.height * 0.09f) * follow

                    val scaleStart = 1f - 0.12f * previewAmt
                    val txStart = -size.width * 0.055f * previewAmt
                    val cornerStartPx = RIGHT_CARD_PREVIEW_CORNER.toPx() * previewAmt

                    val s = if (committing) scaleStart * (1f - 0.10f * commitEased) else scaleStart
                    val tx = if (committing) txStart - size.width * 0.06f * commitEased else txStart
                    val cornerPx = if (committing) {
                        cornerStartPx + (RIGHT_CARD_COMMIT_CORNER.toPx() - cornerStartPx) * commitEased
                    } else {
                        cornerStartPx
                    }

                    scaleX = s
                    scaleY = s
                    translationX = tx
                    translationY = dy
                    alpha = if (committing) (1f - commitEased).pow(1.15f).coerceIn(0f, 1f) else 1f
                    shadowElevation = (RIGHT_CARD_SHADOW.toPx() * previewAmt * (1f - commitEased)).coerceAtLeast(0f)
                    ambientShadowColor = Color.Black.copy(alpha = 0.34f)
                    spotShadowColor = Color.Black.copy(alpha = 0.44f)
                    if (cornerPx > 0.5f) {
                        clip = true
                        shape = RoundedCornerShape(cornerPx)
                    }
                }
            }

            PopTransitionMode.NONE,
            PopTransitionMode.SLIDE_BUTTON -> {
                val visual = motion.slideVisualProgress()?.coerceIn(0f, 1f) ?: return@graphicsLayer
                if (isUnderneath) {
                    val coverage = if (entering) 1f - visual else visual
                    val depthScale = HyperOsDepthStackMath.backgroundScale(coverage)
                    val cornerPx = HyperOsDepthStackMath.backgroundCornerPx(
                        coverage = coverage,
                        maxCornerPx = DEPTH_BG_MAX_CORNER.toPx()
                    )
                    scaleX = depthScale
                    scaleY = depthScale
                    if (cornerPx > 0.5f) {
                        clip = true
                        shape = RoundedCornerShape(cornerPx)
                    }
                } else {
                    val cornerPx = HyperOsDepthStackMath.foregroundCornerPx(
                        visualProgress = visual,
                        maxCornerPx = DEPTH_FG_MAX_CORNER.toPx()
                    )
                    if (cornerPx > 0.5f) {
                        clip = true
                        shape = RoundedCornerShape(
                            topStart = cornerPx,
                            bottomStart = cornerPx
                        )
                    }
                }
            }

            else -> Unit
        }
    }
    .drawWithContent {
        if (!enabled() || !tracker.dimBackgroundPage) {
            drawContent()
            return@drawWithContent
        }
        val p = motion.linearProgress()
        if (p == null) {
            drawContent()
            return@drawWithContent
        }
        val mode = tracker.activePopMode
        val entering = motion.isEntering
        val isUnderneath = if (tracker.lastNavWasPop) entering else !entering

        if (mode == PopTransitionMode.PREDICTIVE_RIGHT_CARD) {
            drawContent()
            if (isUnderneath) {
                val seeking = tracker.backGestureActive
                val release = motion.releaseProgress
                val cancelling = release >= 0f && p < release - 0.0005f
                val committing = !seeking && !cancelling
                val effectiveRelease = release.coerceAtLeast(0f)
                val previewAmt = if (committing) {
                    OneUiMotion.gestureResistance(effectiveRelease)
                } else {
                    OneUiMotion.gestureResistance(p)
                }
                val commitEased = if (committing) {
                    val local = ((p - effectiveRelease) / (1f - effectiveRelease).coerceAtLeast(0.02f)).coerceIn(0f, 1f)
                    OneUiMotion.PageSlideEasing.transform(local)
                } else {
                    0f
                }
                val scrimFactor = (1f - 0.65f * previewAmt) * (1f - commitEased)
                val scrimAlpha = (OneUiMotion.PAGE_DIM_ALPHA * scrimFactor).coerceIn(0f, 1f)
                if (scrimAlpha > 0.003f) {
                    drawRect(Color.Black.copy(alpha = scrimAlpha))
                }
            }
            return@drawWithContent
        }

        val visual = motion.slideVisualProgress()
        if (visual == null) {
            drawContent()
            return@drawWithContent
        }
        if (!isUnderneath) {
            // iOS / HyperOS depth cue: soft leading-edge shadow that fades gracefully at both ends
            // so it never pops off abruptly when the page finishes sliding.
            val edgeBell = sin(visual.coerceIn(0f, 1f) * PI.toFloat()).coerceIn(0f, 1f)
            val shadowAlpha = PAGE_EDGE_SHADOW_ALPHA * edgeBell
            if (shadowAlpha > 0.004f) {
                val shadowWidth = PAGE_EDGE_SHADOW_WIDTH.toPx()
                drawRect(
                    brush = Brush.horizontalGradient(
                        colors = listOf(Color.Transparent, Color.Black.copy(alpha = shadowAlpha)),
                        startX = -shadowWidth,
                        endX = 0f
                    ),
                    topLeft = Offset(-shadowWidth, 0f),
                    size = Size(shadowWidth, size.height)
                )
            }
            drawContent()
            return@drawWithContent
        }
        drawContent()
        // Underneath page: smoothly dimmed while covered, clearing as it comes back into focus.
        val f = if (entering) 1f - visual else visual
        if (f > 0.003f) {
            drawRect(Color.Black.copy(alpha = (OneUiMotion.PAGE_DIM_ALPHA * f).coerceIn(0f, 1f)))
        }
    }

private val PAGE_EDGE_SHADOW_WIDTH = 18.dp
private const val PAGE_EDGE_SHADOW_ALPHA = 0.16f
private val DEPTH_FG_MAX_CORNER = 24.dp
private val DEPTH_BG_MAX_CORNER = 18.dp
private val RIGHT_CARD_PREVIEW_CORNER = 26.dp
private val RIGHT_CARD_COMMIT_CORNER = 30.dp
private val RIGHT_CARD_SHADOW = 16.dp
private val FALLBACK_DISMISS_DRIFT = 28.dp
private val FALLBACK_DISMISS_CORNER = 24.dp

/**
 * Pure-Kotlin HyperOS / Apple iOS 3D depth-stack curves for push/pop page transitions
 * (100% deterministic & JVM unit-testable):
 * - Underlying page gently recedes (`1.0f -> 0.958f`) with soft rounded corners as a foreground
 *   page covers it, and smoothly rises back (`0.958f -> 1.0f`) on Back.
 * - Foreground sliding page gains soft rounded leading corners mid-flight (`sin(v * PI)`)
 *   that flatten seamlessly to `0px` at both endpoints (zero pop-off on the final frame).
 */
internal object HyperOsDepthStackMath {
    const val BACKGROUND_MIN_SCALE = 0.958f

    fun backgroundScale(coverage: Float): Float {
        val c = coverage.coerceIn(0f, 1f)
        return 1f - (1f - BACKGROUND_MIN_SCALE) * c
    }

    fun backgroundCornerPx(coverage: Float, maxCornerPx: Float): Float {
        val c = coverage.coerceIn(0f, 1f)
        return maxCornerPx.coerceAtLeast(0f) * c
    }

    fun foregroundCornerPx(visualProgress: Float, maxCornerPx: Float): Float {
        val v = visualProgress.coerceIn(0f, 1f)
        val bell = sin(v * PI.toFloat()).coerceIn(0f, 1f)
        return maxCornerPx.coerceAtLeast(0f) * bell
    }
}

/** Extra time past the open duration before a morph that never settled is treated as finished. */
private const val MORPH_STUCK_GRACE_MS = 650L

/** Non-State container for frame pixel dimensions so `.onSizeChanged` never triggers Frame-1 recomposition. */
private class FrameSizeHolder {
    var value: IntSize = IntSize.Zero
}

/** Draw-phase pose of a rect morph. */
private class MorphPose(
    /** Predictive-back "card preview" amount the card is shrunk by (0 = none). */
    val previewStart: Float,
    /** 0 = at [previewStart] pose / full screen, 1 = landed inside the target tile. */
    val flight: Float,
    val closing: Boolean
) {
    val isRest: Boolean get() = flight <= 0.002f && previewStart <= 0.002f
}

/** Snapshot of where a rect-morph card currently is, shared by the frame and its cover overlays. */
internal class MorphGeometry(
    val current: Rect,
    val contentFrame: Rect,
    val flight: Float,
    val hasTarget: Boolean,
    val sourceProvided: Boolean,
    val dstRect: Rect,
    val startRect: Rect = contentFrame
)

private fun scaleAboutCenter(rect: Rect, scale: Float): Rect {
    val c = rect.center
    val hw = rect.width * scale * 0.5f
    val hh = rect.height * scale * 0.5f
    return Rect(c.x - hw, c.y - hh, c.x + hw, c.y + hh)
}

/**
 * Xiaomi HyperOS / Apple Photos style Rect-to-Rect (and Circle-to-FullScreen) morph frame.
 *  - Open (`PreEnter -> Visible`): vacates the tapped grid tile / album cover / person avatar
 *    and expands smoothly straight out of its exact settled pixel rectangle up to full screen.
 *  - Predictive back (gesture in progress): the page / photo lifts into a rounded "card preview"
 *    that tracks the thumb (horizontally + vertically) with a subtle magnetic lean toward its
 *    destination slot while the real page underneath shows through the fading backdrop.
 *    Cancelling springs it back; releasing flies it seamlessly from that exact pose into its tile.
 *  - Close (`Visible -> PostExit`): vacates the target slot and flies the picture, album, or
 *    person album right back into that exact pixel rectangle/circle at 100% solid opacity.
 *  - All geometry runs strictly in the GPU `graphicsLayer` draw phase at 120Hz with zero
 *    per-frame recomposition of the screen content.
 */
/**
 * Pure-Kotlin Apple iOS / HyperOS corner-safe single-cover album container morph curves.
 * Keeps the album cover centered and cleanly scaled while the outer container widens faster
 * on open (and narrows gracefully on close) so corner-tapped albums never stretch skinny or
 * double-expose squished miniature sidebars.
 */
internal object HyperOsAlbumMorphMath {
    private fun smoothstep(x: Float): Float {
        val t = x.coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    fun containerRect(fullFrame: Rect, targetRect: Rect, flight: Float): Rect {
        val f = flight.coerceIn(0f, 1f)
        if (f <= 0.0005f) return fullFrame
        if (f >= 0.9995f) return targetRect
        val wT = f.pow(1.45f)
        val hT = f.pow(1.20f)
        val curW = (fullFrame.width + (targetRect.width - fullFrame.width) * wT)
            .coerceIn(min(fullFrame.width, targetRect.width), max(fullFrame.width, targetRect.width))
        val curH = (fullFrame.height + (targetRect.height - fullFrame.height) * hT)
            .coerceIn(min(fullFrame.height, targetRect.height), max(fullFrame.height, targetRect.height))
        val cx = fullFrame.center.x + (targetRect.center.x - fullFrame.center.x) * f
        val cy = fullFrame.center.y + (targetRect.center.y - fullFrame.center.y) * f
        val left = (cx - curW * 0.5f).coerceIn(fullFrame.left, (fullFrame.right - curW).coerceAtLeast(fullFrame.left))
        val top = (cy - curH * 0.5f).coerceIn(fullFrame.top, (fullFrame.bottom - curH).coerceAtLeast(fullFrame.top))
        return Rect(left, top, left + curW, top + curH)
    }

    fun coverAlpha(flight: Float, closing: Boolean): Float {
        val f = flight.coerceIn(0f, 1f)
        return if (!closing) {
            val openProgress = 1f - f
            1f - smoothstep((openProgress - 0.22f) / 0.40f)
        } else {
            smoothstep((f - 0.04f) / 0.52f)
        }
    }

    fun contentAlpha(flight: Float, closing: Boolean): Float {
        val f = flight.coerceIn(0f, 1f)
        return if (!closing) {
            val openProgress = 1f - f
            smoothstep((openProgress - 0.12f) / 0.36f)
        } else {
            1f - smoothstep((f - 0.26f) / 0.36f)
        }
    }
}

internal fun shouldBypassMorphContentHitTest(
    isPostExit: Boolean,
    morphEnabled: Boolean,
    isPredictiveClose: Boolean,
    backGestureActive: Boolean,
    canAttemptPerTileCollage: Boolean,
    closeAnimDone: Boolean,
    closeAnimFlight: Float,
    morphProgress: Float,
    predictiveReleaseProgress: Float,
    isDecoupledAlbumCardMorph: Boolean = false
): Boolean {
    if (!isPostExit) return false
    // When morph is disabled for an exiting parent route (e.g. a child route was pushed over it),
    // keep the parent placed & visible so it never blacks out behind the blooming child!
    if (!morphEnabled) return false
    if (isPredictiveClose) {
        if (backGestureActive || predictiveReleaseProgress < 0f) return false
        if (morphProgress < predictiveReleaseProgress - 0.0005f) return false
        if (morphProgress >= 0.94f) return true
        if (canAttemptPerTileCollage) {
            val local = ((morphProgress - predictiveReleaseProgress) /
                (1f - predictiveReleaseProgress).coerceAtLeast(0.02f)).coerceIn(0f, 1f)
            return local >= 0.48f
        }
        return false
    }
    return closeAnimDone ||
        (canAttemptPerTileCollage && closeAnimFlight >= 0.48f) ||
        (isDecoupledAlbumCardMorph && closeAnimFlight >= 0.66f)
}

internal fun shouldBlockInvisibleOpenMorphClicks(
    isEnteringToVisible: Boolean,
    morphEnabled: Boolean,
    openAnimDone: Boolean,
    canAttemptPerTileCollage: Boolean,
    openAnimFlight: Float
): Boolean {
    if (!isEnteringToVisible || !morphEnabled || openAnimDone) return false
    val threshold = if (canAttemptPerTileCollage) 0.50f else 0.65f
    return openAnimFlight > threshold
}

@Composable
fun AnimatedVisibilityScope.HyperOsRectMorphFrame(
    entryId: String,
    targetKey: String?,
    parentScopeId: String? = null,
    targetCornerRadius: Dp = 18.dp,
    circularTarget: Boolean = false,
    verticalCropBias: Float = 0f,
    backdropMaxAlpha: Float = 0.34f,
    fallbackToLastBounds: Boolean = false,
    maxShadowElevation: Dp = 14.dp,
    midFlightCornerBump: Dp = 10.dp,
    hideSourceWhileMorphing: Boolean = true,
    useAlbumCoverCrossfade: Boolean = false,
    previewMinScale: Float = 0.86f,
    previewCornerRadius: Dp = 28.dp,
    previewBackdropDrop: Float = 0.55f,
    previewFollowFinger: Float = 0.3f,
    sourceRectProvider: (() -> Rect?)? = null,
    sourceCornerPxProvider: (() -> Float)? = null,
    backdropAlphaProvider: () -> Float = { 1f },
    content: @Composable (isMorphing: Boolean) -> Unit
) {
    val originTracker = LocalAlbumTransitionOrigin.current
    val density = LocalDensity.current
    val targetCornerPx = with(density) { targetCornerRadius.toPx() }
    val bumpCornerPx = with(density) { midFlightCornerBump.toPx() }
    val maxShadowPx = with(density) { maxShadowElevation.toPx() }
    val previewCornerPx = with(density) { previewCornerRadius.toPx() }
    val fallbackDriftPx = with(density) { FALLBACK_DISMISS_DRIFT.toPx() }
    val fallbackCornerPx = with(density) { FALLBACK_DISMISS_CORNER.toPx() }

    // 0f = full screen (Visible), 1f = fully collapsed inside the target tile/card (PreEnter / PostExit).
    // The close runs LINEAR so predictive-back seeking equals the finger progress; the close easing
    // is applied in the draw phase. Uses `snap()` when morph is disabled for this entry (e.g. an album
    // returning behind a closing photo) so it never extends NavHost's transition duration.
    val morphProgressState = transition.animateFloat(
        transitionSpec = {
            val enabled = originTracker.isMorphEnabled(entryId)
            if (!enabled) {
                snap()
            } else if (targetState == EnterExitState.Visible) {
                tween(durationMillis = OneUiMotion.MORPH_OPEN_HOLD_MS, easing = LinearEasing)
            } else {
                val closeDuration = if (
                    originTracker.isPredictivePopEntry(entryId) || originTracker.backGestureActive
                ) {
                    OneUiMotion.PREDICTIVE_MORPH_CLOSE_MS
                } else {
                    OneUiMotion.MORPH_CLOSE_HOLD_MS
                }
                tween(durationMillis = closeDuration, easing = LinearEasing)
            }
        },
        label = "hyperOsRectMorphProgress"
    ) { state ->
        when (state) {
            EnterExitState.Visible -> 0f
            EnterExitState.PreEnter, EnterExitState.PostExit -> 1f
        }
    }

    val animTransition = transition
    val seekHandoff = remember(entryId) { PredictiveSeekHandoff() }
    val screenCoordsRef = remember(entryId) { ScreenCoordsHolder() }
    val frameSizeRef = remember(entryId) { FrameSizeHolder() }

    val albumCoverInfo = if (useAlbumCoverCrossfade) originTracker.albumCoverFor(targetKey) else null
    val canSolidlyHandOff = !useAlbumCoverCrossfade || albumCoverInfo != null
    val collageCover = albumCoverInfo as? AlbumCoverMorphInfo.Collage
    val collageChildIds = remember(collageCover) {
        collageCover?.previews?.mapNotNull { it.sourceAlbumId }?.take(4).orEmpty()
    }
    val collageChildIdSet = remember(collageChildIds) { collageChildIds.toSet() }
    val nestedCollageChildIdSet = remember(collageCover) {
        collageCover?.previews?.take(4)
            ?.filter { it.isNestedCollage }
            ?.mapNotNull { it.sourceAlbumId }
            ?.toSet()
            .orEmpty()
    }
    val targetOrigin = remember(entryId, targetKey, animTransition.targetState) {
        originTracker.originFor(targetKey)
    }
    val collageWithinReach = CollageMorphMath.isPerTileCollageWithinReach(
        originX = targetOrigin.pivotFractionX,
        originY = targetOrigin.pivotFractionY
    )
    val canAttemptPerTileCollage = collageCover != null &&
        collageCover.previews.size in 2..4 &&
        collageChildIds.size == collageCover.previews.size &&
        collageChildIdSet.size == collageChildIds.size
    val isLongTravelCollage = canAttemptPerTileCollage && !collageWithinReach
    val isDecoupledAlbumCardMorph = useAlbumCoverCrossfade &&
        !canAttemptPerTileCollage &&
        !circularTarget &&
        (albumCoverInfo is AlbumCoverMorphInfo.Single || albumCoverInfo is AlbumCoverMorphInfo.Collage)

    fun hasValidTargetRect(w: Float, h: Float): Boolean {
        if (w <= 1f || h <= 1f) return false
        val target = originTracker.boundsFor(
            key = targetKey,
            fallbackToLast = fallbackToLastBounds,
            scopeId = parentScopeId
        ) ?: return false
        return target.width >= 16f && target.height >= 16f &&
            target.bottom > 0f && target.top < h && target.right > 0f && target.left < w
    }

    fun areAllChildRectsValid(w: Float, h: Float): Boolean {
        if (!canAttemptPerTileCollage || w <= 1f || h <= 1f) return false
        for (i in collageChildIds.indices) {
            val rect = originTracker.strictScopedBoundsFor(entryId, collageChildIds[i]) ?: return false
            if (!rect.left.isFinite() || !rect.top.isFinite() ||
                !rect.right.isFinite() || !rect.bottom.isFinite() ||
                rect.width < 16f || rect.height < 16f ||
                rect.bottom <= 0f || rect.top >= h || rect.right <= 0f || rect.left >= w
            ) {
                return false
            }
        }
        return true
    }

    fun resolveChildRect(index: Int, w: Float, h: Float): Rect? {
        if (!areAllChildRectsValid(w, h)) return null
        val childId = collageChildIds.getOrNull(index) ?: return null
        return originTracker.strictScopedBoundsFor(entryId, childId)
    }

    // Decoupled first-frame-anchored animation clocks for non-predictive open & button-back close.
    // Prevents compose/layout stalls (150–270ms when NavHost mounts the destination or re-mounts
    // HomeScreen) from eating through transition.animateFloat's wall-clock before Frame 1 draws!
    val initiallySettled = remember(entryId) {
        animTransition.currentState == EnterExitState.Visible || !originTracker.isMorphEnabled(entryId)
    }
    val openAnim = remember(entryId) { Animatable(if (initiallySettled) 0f else 1f) }
    var openAnimDone by remember(entryId) { mutableStateOf(initiallySettled) }
    val closeAnim = remember(entryId) { Animatable(0f) }
    var closeSourceRevealed by remember(entryId) { mutableStateOf(false) }
    var closeAnimDone by remember(entryId) { mutableStateOf(false) }

    // Self-healing open: if the enter transition never reports completion (interrupted / stuck
    // NavHost seek), stop treating the screen as "morphing" so the photo renders full-screen and the
    // viewer's controls come back instead of staying hidden forever.
    val openInFlight = animTransition.targetState == EnterExitState.Visible &&
        !openAnimDone &&
        originTracker.isMorphEnabled(entryId)
    var openWatchdogFired by remember(entryId) { mutableStateOf(false) }
    LaunchedEffect(entryId, animTransition.targetState == EnterExitState.Visible) {
        openWatchdogFired = false
        if (animTransition.targetState == EnterExitState.Visible && !openAnimDone) {
            delay(OneUiMotion.MORPH_OPEN_HOLD_MS + MORPH_STUCK_GRACE_MS)
            openWatchdogFired = true
            openAnimDone = true
        }
    }

    LaunchedEffect(entryId, openInFlight) {
        if (!openInFlight) return@LaunchedEffect
        openAnimDone = false
        openAnim.snapTo(1f)
        var firstFrameNanos = Long.MIN_VALUE
        var ready = false
        while (!ready) {
            withFrameNanos { nanos ->
                if (firstFrameNanos == Long.MIN_VALUE) firstFrameNanos = nanos
                val s = frameSizeRef.value
                val sw = s.width.toFloat()
                val sh = s.height.toFloat()
                val hasTarget = hasValidTargetRect(sw, sh)
                val childrenReady = !canAttemptPerTileCollage || areAllChildRectsValid(sw, sh)
                val elapsedNs = nanos - firstFrameNanos
                if ((sw > 1f && sh > 1f && hasTarget && childrenReady) || elapsedNs >= 48_000_000L) {
                    ready = true
                }
            }
        }
        val openDurationMs = if (isLongTravelCollage) 350 else OneUiMotion.MORPH_OPEN_MS
        openAnim.animateTo(
            targetValue = 0f,
            animationSpec = tween(
                durationMillis = openDurationMs,
                easing = OneUiMotion.MorphOpenEasing
            )
        )
        openAnimDone = true
    }

    val isClosingState = animTransition.targetState == EnterExitState.PostExit
    val isPredictiveClose = originTracker.backGestureActive ||
        originTracker.isPredictivePopEntry(entryId) ||
        seekHandoff.releaseProgress >= 0f
    val buttonCloseInFlight = isClosingState &&
        originTracker.isMorphEnabled(entryId) &&
        !isPredictiveClose

    LaunchedEffect(entryId, buttonCloseInFlight) {
        if (!buttonCloseInFlight) {
            if (!isClosingState) {
                closeSourceRevealed = false
                closeAnimDone = false
            }
            return@LaunchedEffect
        }
        closeSourceRevealed = false
        closeAnimDone = false
        val startFlight = if (!openAnimDone) openAnim.value.coerceIn(0f, 0.98f) else 0f
        closeAnim.snapTo(startFlight)
        // Wait one rendered frame so CollagePerTileMorphOverlay is composed & HomeScreen is ready before t=0.
        withFrameNanos { }
        val baseCloseMs = if (isLongTravelCollage) 360 else OneUiMotion.MORPH_CLOSE_MS
        val dur = (baseCloseMs * (1f - startFlight))
            .toInt()
            .coerceIn(140, baseCloseMs)
        closeAnim.animateTo(
            targetValue = 1f,
            animationSpec = tween(
                durationMillis = dur,
                easing = OneUiMotion.MorphCloseEasing
            )
        )
        // Reveal the underlying Home/parent card for 1 rendered frame underneath the landed overlay
        // before unmounting the overlay — eliminates the 1-frame empty-slot landing flicker!
        closeSourceRevealed = true
        withFrameNanos { }
        closeAnimDone = true
    }

    val morphActiveFor: () -> Boolean = {
        originTracker.isMorphEnabled(entryId) &&
            !(openWatchdogFired && animTransition.targetState == EnterExitState.Visible)
    }

    val openActive by remember(entryId, animTransition) {
        derivedStateOf {
            animTransition.targetState == EnterExitState.Visible &&
                !openAnimDone &&
                morphActiveFor()
        }
    }
    val closeActive by remember(entryId, animTransition) {
        derivedStateOf {
            animTransition.targetState == EnterExitState.PostExit &&
                morphActiveFor()
        }
    }
    val isTransitionActive by remember(entryId, animTransition) {
        derivedStateOf {
            openActive || closeActive
        }
    }
    val isMorphing by remember(entryId, animTransition) {
        derivedStateOf {
            openActive || (closeActive && !closeAnimDone)
        }
    }

    val shouldHideSource by remember(entryId, targetKey, parentScopeId, hideSourceWhileMorphing, canSolidlyHandOff, animTransition) {
        derivedStateOf {
            if (!hideSourceWhileMorphing || !canSolidlyHandOff || targetKey == null) return@derivedStateOf false
            if (!morphActiveFor()) return@derivedStateOf false
            // Subscribe to targeted bounds updates when ReturnMorphScrollEffect scrolls an item into view.
            val rev = originTracker.boundsRevision
            if (rev < 0) return@derivedStateOf false
            val hasBounds = originTracker.boundsFor(
                key = targetKey,
                fallbackToLast = false,
                scopeId = parentScopeId
            ) != null
            if (!hasBounds) return@derivedStateOf false
            if (animTransition.targetState == EnterExitState.PostExit) {
                val predictive = originTracker.backGestureActive || originTracker.isPredictivePopEntry(entryId)
                if (predictive) morphProgressState.value.coerceIn(0f, 1f) < 0.985f else (!closeSourceRevealed && !closeAnimDone)
            } else {
                openActive
            }
        }
    }

    SideEffect {
        if (isTransitionActive && targetKey != null) {
            originTracker.watchTargetKey(entryId, targetKey)
        } else {
            originTracker.clearWatchedTargetKey(entryId)
        }
        if (isTransitionActive && canAttemptPerTileCollage) {
            originTracker.watchChildKeys(entryId, entryId, collageChildIdSet)
        } else {
            originTracker.clearWatchedChildKeys(entryId)
        }
        if (shouldHideSource && targetKey != null) {
            originTracker.setActiveMorph(
                entryId = entryId,
                key = targetKey,
                scopeId = parentScopeId,
                isEntering = animTransition.targetState == EnterExitState.Visible
            )
        } else {
            originTracker.clearActiveMorph(entryId)
        }
    }

    val bypassContentHitTest by remember(entryId, animTransition, canAttemptPerTileCollage, isDecoupledAlbumCardMorph) {
        derivedStateOf {
            val predictive = originTracker.backGestureActive ||
                originTracker.isPredictivePopEntry(entryId) ||
                seekHandoff.releaseProgress >= 0f
            shouldBypassMorphContentHitTest(
                isPostExit = animTransition.targetState == EnterExitState.PostExit,
                morphEnabled = originTracker.isMorphEnabled(entryId),
                isPredictiveClose = predictive,
                backGestureActive = originTracker.backGestureActive,
                canAttemptPerTileCollage = canAttemptPerTileCollage,
                closeAnimDone = closeAnimDone,
                closeAnimFlight = closeAnim.value.coerceIn(0f, 1f),
                morphProgress = morphProgressState.value.coerceIn(0f, 1f),
                predictiveReleaseProgress = seekHandoff.releaseProgress,
                isDecoupledAlbumCardMorph = isDecoupledAlbumCardMorph
            )
        }
    }

    val blockInvisibleOpenClicks by remember(entryId, animTransition, canAttemptPerTileCollage, isDecoupledAlbumCardMorph) {
        derivedStateOf {
            shouldBlockInvisibleOpenMorphClicks(
                isEnteringToVisible = animTransition.targetState == EnterExitState.Visible,
                morphEnabled = originTracker.isMorphEnabled(entryId),
                openAnimDone = openAnimDone,
                canAttemptPerTileCollage = canAttemptPerTileCollage || isDecoupledAlbumCardMorph,
                openAnimFlight = openAnim.value.coerceIn(0f, 1f)
            )
        }
    }

    DisposableEffect(entryId) {
        onDispose {
            originTracker.clearActiveMorph(entryId)
            originTracker.clearWatchedTargetKey(entryId)
            originTracker.clearWatchedChildKeys(entryId)
            originTracker.clearActiveCollageChildren(entryId)
            originTracker.setPredictivePopEntry(entryId, false)
        }
    }

    val pageFraction = rememberLinearPageFraction(originTracker)
    val pageMotion = remember(animTransition, pageFraction) {
        PageSlideMotion(animTransition, originTracker, pageFraction)
    }

    fun resolvePose(): MorphPose {
        val raw = morphProgressState.value.coerceIn(0f, 1f)
        val closing = animTransition.targetState == EnterExitState.PostExit
        if (!closing) {
            seekHandoff.update(raw, seeking = false, settled = true)
            if (animTransition.currentState == EnterExitState.Visible) {
                originTracker.setPredictivePopEntry(entryId, false)
            }
            val flight = if (openAnimDone) 0f else openAnim.value.coerceIn(0f, 1f)
            return MorphPose(previewStart = 0f, flight = flight, closing = false)
        }
        val seeking = originTracker.backGestureActive ||
            (originTracker.isPredictivePopEntry(entryId) && raw <= 0.002f && seekHandoff.releaseProgress < 0f)
        val predictive = seeking ||
            originTracker.isPredictivePopEntry(entryId) ||
            seekHandoff.releaseProgress >= 0f
        if (!predictive) {
            val flight = if (closeAnimDone) 1f else closeAnim.value.coerceIn(0f, 1f)
            return MorphPose(previewStart = 0f, flight = flight, closing = true)
        }
        seekHandoff.update(raw, seeking, settled = false)
        val release = seekHandoff.releaseProgress
        return when {
            seeking -> MorphPose(OneUiMotion.gestureResistance(raw), 0f, closing = true)
            // Gesture cancelled: the NavHost seeks back to 0, so the card preview grows back to full.
            release >= 0f && raw < release - 0.0005f ->
                MorphPose(OneUiMotion.gestureResistance(raw), 0f, closing = true)
            release >= 0f -> {
                val local = ((raw - release) / (1f - release).coerceAtLeast(0.02f)).coerceIn(0f, 1f)
                MorphPose(
                    previewStart = OneUiMotion.gestureResistance(release),
                    flight = OneUiMotion.MorphCloseEasing.transform(local),
                    closing = true
                )
            }
            else -> MorphPose(0f, OneUiMotion.MorphCloseEasing.transform(raw), closing = true)
        }
    }

    fun computeGeometry(w: Float, h: Float, pose: MorphPose): MorphGeometry {
        // Read boundsRevision so graphicsLayer invalidates the exact frame a scrolled tile lays out.
        @Suppress("UNUSED_VARIABLE")
        val rev = originTracker.boundsRevision

        val providedSource = sourceRectProvider?.invoke()?.takeIf {
            // A dragged viewer can extend beyond the viewport at the start of its close.
            it.width > 8f && it.height > 8f &&
                it.left.isFinite() && it.top.isFinite() && it.right.isFinite() && it.bottom.isFinite()
        }
        val contentFrame = providedSource ?: Rect(0f, 0f, w, h)

        // Live scoped lookup: even if the underlying grid just scrolled to a newly viewed photo,
        // album, or person, we lock straight onto its exact on-screen settled pixel rectangle!
        val target = originTracker.boundsFor(
            key = targetKey,
            fallbackToLast = fallbackToLastBounds,
            scopeId = parentScopeId
        )?.takeIf {
            it.width >= 16f && it.height >= 16f &&
                it.bottom > 0f && it.top < h && it.right > 0f && it.left < w
        }

        val start = if (pose.previewStart > 0f) {
            // HyperOS card preview: shrinks with the thumb, drifts away from the swiped edge,
            // follows finger Y smoothly, and softly leans toward the destination tile.
            val edgeDirection = when (originTracker.backGestureEdge) {
                NavigationEvent.EDGE_LEFT -> 1f
                NavigationEvent.EDGE_RIGHT -> -1f
                else -> 0f
            }
            val scaled = scaleAboutCenter(contentFrame, 1f - (1f - previewMinScale) * pose.previewStart)
            val followRamp = (pose.previewStart / 0.22f).coerceIn(0f, 1f)
            val follow = followRamp * followRamp * (3f - 2f * followRamp)
            val dy = (originTracker.backGestureDeltaY() * previewFollowFinger)
                .coerceIn(-h * 0.14f, h * 0.14f) * follow
            val drifted = scaled.translate(w * 0.045f * pose.previewStart * edgeDirection, dy)
            if (target != null) {
                lerp(drifted, target, 0.12f * pose.previewStart)
            } else {
                drifted
            }
        } else {
            contentFrame
        }

        // Graceful Apple Photos / HyperOS fallback when target is off-screen or deleted:
        // gentle scale down to 84% with subtle downward drift & soft dissolve.
        val dst = target ?: scaleAboutCenter(start, 0.84f).translate(0f, fallbackDriftPx)
        val currentRect = if (isDecoupledAlbumCardMorph && target != null && pose.previewStart <= 0f) {
            HyperOsAlbumMorphMath.containerRect(start, dst, pose.flight)
        } else {
            lerp(start, dst, pose.flight)
        }
        return MorphGeometry(
            current = currentRect,
            contentFrame = contentFrame,
            flight = pose.flight,
            hasTarget = target != null,
            sourceProvided = providedSource != null,
            dstRect = dst,
            startRect = start
        )
    }

    // Zero-recomposition draw-phase predicate registered ONCE per transition (never reads morphProgress in composition!).
    val drawPhaseCollageHidePredicate: (String) -> Boolean = remember(
        entryId,
        targetKey,
        parentScopeId,
        collageChildIds,
        nestedCollageChildIdSet,
        canAttemptPerTileCollage
    ) {
        { childId ->
            if (!canAttemptPerTileCollage || !morphActiveFor()) {
                false
            } else {
                @Suppress("UNUSED_VARIABLE")
                val rev = originTracker.boundsRevision
                val s = frameSizeRef.value
                if (s.width <= 1 || s.height <= 1) {
                    false
                } else {
                    val pose = resolvePose()
                    if (pose.flight <= 0.006f) {
                        false
                    } else if (childId in nestedCollageChildIdSet && pose.flight <= 0.14f) {
                        false
                    } else {
                        val target = originTracker.boundsFor(
                            key = targetKey,
                            fallbackToLast = fallbackToLastBounds,
                            scopeId = parentScopeId
                        )
                        val targetValid = target != null &&
                            target.width >= 16f && target.height >= 16f &&
                            target.bottom > 0f && target.top < s.height &&
                            target.right > 0f && target.left < s.width
                        targetValid && areAllChildRectsValid(s.width.toFloat(), s.height.toFloat())
                    }
                }
            }
        }
    }

    SideEffect {
        if (isTransitionActive && canAttemptPerTileCollage) {
            originTracker.setActiveCollageChildren(
                entryId = entryId,
                scopeId = entryId,
                keys = collageChildIdSet,
                drawPhaseHidePredicate = drawPhaseCollageHidePredicate
            )
        } else {
            originTracker.clearActiveCollageChildren(entryId)
        }
    }

    val overlayGeometry: () -> MorphGeometry? = {
        val s = frameSizeRef.value
        if (s.width <= 1 || s.height <= 1) {
            null
        } else {
            computeGeometry(s.width.toFloat(), s.height.toFloat(), resolvePose())
        }
    }

    val surfaceBg = MaterialTheme.colorScheme.background
    val subtleLiftPx = with(density) { 10.dp.toPx() }
    val albumLiftPx = with(density) { 8.dp.toPx() }
    val albumMaxShadowPx = min(maxShadowPx, with(density) { 8.dp.toPx() })

    Box(
        modifier = Modifier
            .fillMaxSize()
            .hyperOsPageMotion(pageMotion, originTracker, enabled = { !originTracker.isMorphEnabled(entryId) })
    ) {
        // Full-screen depth / theater backdrop behind the flying photo, album, or person card.
        if (backdropMaxAlpha > 0f || canAttemptPerTileCollage) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .drawBehind {
                        if (!morphActiveFor()) return@drawBehind
                        val pose = resolvePose()
                        if (pose.closing && closeAnimDone &&
                            !originTracker.backGestureActive &&
                            !originTracker.isPredictivePopEntry(entryId)
                        ) return@drawBehind
                        if (pose.isRest && !isTransitionActive) return@drawBehind
                        val e = pose.flight
                        if (canAttemptPerTileCollage && pose.previewStart <= 0f) {
                            // Unclipped full-screen surface crossover for collage open/close:
                            // Open: covers Albums cleanly before Trips title/labels reach full opacity.
                            // Close: stays solid until Trips title/labels dissolve, then melts back to Albums.
                            val bgAlpha = if (!pose.closing) {
                                ((1f - e) / 0.48f).coerceIn(0f, 1f)
                            } else {
                                val t = ((e - 0.12f) / 0.76f).coerceIn(0f, 1f)
                                1f - t * t * (3f - 2f * t)
                            }
                            if (bgAlpha > 0.003f) drawRect(surfaceBg.copy(alpha = bgAlpha))
                            return@drawBehind
                        }
                        if (backdropMaxAlpha <= 0f) return@drawBehind
                        val curve = if (pose.closing) (1f - e).pow(1.25f) else (1f - e).pow(0.75f)
                        val startFactor = 1f - previewBackdropDrop * pose.previewStart
                        val a = (curve * startFactor * backdropMaxAlpha * backdropAlphaProvider().coerceIn(0f, 1f))
                            .coerceIn(0f, 1f)
                        if (a > 0.003f) drawRect(Color.Black.copy(alpha = a))
                    }
            )
        }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .onSizeChanged { frameSizeRef.value = it }
                .graphicsLayer {
                    if (!morphActiveFor()) return@graphicsLayer
                    val pose = resolvePose()
                    if (pose.closing && closeAnimDone &&
                        !originTracker.backGestureActive &&
                        !originTracker.isPredictivePopEntry(entryId)
                    ) {
                        alpha = 0f
                        return@graphicsLayer
                    }
                    if (pose.isRest) return@graphicsLayer

                    val w = size.width
                    val h = size.height
                    if (w <= 1f || h <= 1f) return@graphicsLayer

                    val g = computeGeometry(w, h, pose)
                    val cur = g.current
                    val e = g.flight
                    val bell = sin(e * PI.toFloat()).coerceIn(0f, 1f)
                    val draggedStartCornerPx = sourceCornerPxProvider?.invoke()?.coerceAtLeast(0f) ?: 0f
                    val startCornerPx = max(draggedStartCornerPx, previewCornerPx * pose.previewStart)
                    val endCornerPx = when {
                        !g.hasTarget -> fallbackCornerPx
                        circularTarget -> min(g.dstRect.width, g.dstRect.height) * 0.5f
                        else -> targetCornerPx
                    }
                    val cornerProgress = if (circularTarget && g.hasTarget) {
                        // Stay sleek rounded card through expansion, then round into exact circle on arrival
                        e.pow(1.25f)
                    } else {
                        e
                    }
                    val effectiveBump = if (circularTarget && g.hasTarget) 0f else bumpCornerPx
                    val maxVisualCorner = min(cur.width, cur.height) * 0.5f
                    val visualCornerPx = (startCornerPx + (endCornerPx - startCornerPx) * cornerProgress + effectiveBump * bell)
                        .coerceIn(0f, maxVisualCorner)

                    // True Apple / HyperOS 1:1 unclipped decoupled collage bloom:
                    // On normal open/close, keep the full-screen surface unclipped at scale = 1f so
                    // TopAppBar, breadcrumbs, and labels NEVER get sliced in half by the growing card rect;
                    // the 4 hero cover tiles fly freely above while the full-screen surface backdrop handles
                    // the seamless fade crossover. Keep rounded card clipping only for predictive-back preview.
                    if (canAttemptPerTileCollage && g.hasTarget) {
                        scaleX = 1f
                        scaleY = 1f
                        translationX = 0f
                        translationY = 0f
                        shadowElevation = 0f
                        if (pose.previewStart > 0f) {
                            clip = true
                            shape = MorphRoundRectShape(
                                left = cur.left,
                                top = cur.top,
                                right = cur.right,
                                bottom = cur.bottom,
                                radius = visualCornerPx
                            )
                        } else {
                            clip = false
                        }
                        alpha = 1f
                        return@graphicsLayer
                    }
                    // Decoupled Apple / HyperOS corner-safe single-cover album container morph:
                    // Clips the expanding/collapsing card cleanly without ever squishing FolderScreen
                    // or flying its left sidebar sideways from a right-corner album tap.
                    if (isDecoupledAlbumCardMorph && g.hasTarget && pose.previewStart <= 0f) {
                        val cardCornerPx = (startCornerPx + (endCornerPx - startCornerPx) * e)
                            .coerceIn(0f, maxVisualCorner)
                        scaleX = 1f
                        scaleY = 1f
                        translationX = 0f
                        translationY = 0f
                        shadowElevation = albumMaxShadowPx * bell
                        ambientShadowColor = Color.Black.copy(alpha = 0.18f)
                        spotShadowColor = Color.Black.copy(alpha = 0.24f)
                        clip = true
                        shape = MorphRoundRectShape(
                            left = cur.left,
                            top = cur.top,
                            right = cur.right,
                            bottom = cur.bottom,
                            radius = cardCornerPx
                        )
                        alpha = 1f
                        return@graphicsLayer
                    }

                    val cropBias = if (g.sourceProvided) 0.5f else verticalCropBias.coerceIn(0f, 1f)
                    // Uniform aspect-preserving scale so the photo / album fills cur with zero stretch
                    val uniformScale = morphScale(g.contentFrame, cur)
                    // Exact local clip window that projects pixel-for-pixel onto `cur`
                    val localClip = morphClipRect(g.contentFrame, cur, uniformScale, cropBias)

                    scaleX = uniformScale
                    scaleY = uniformScale
                    translationX = cur.center.x - w * 0.5f - (localClip.center.x - w * 0.5f) * uniformScale
                    translationY = cur.center.y - h * 0.5f - (localClip.center.y - h * 0.5f) * uniformScale

                    val localRadius = (visualCornerPx / uniformScale).coerceAtLeast(0f)

                    val previewShadowPx = maxShadowPx * 0.55f * pose.previewStart * (1f - e)
                    shadowElevation = if (canAttemptPerTileCollage) {
                        0f
                    } else {
                        max(previewShadowPx, if (g.hasTarget) maxShadowPx * bell else 0f)
                    }
                    ambientShadowColor = Color.Black.copy(alpha = 0.36f)
                    spotShadowColor = Color.Black.copy(alpha = 0.45f)

                    clip = true
                    shape = MorphRoundRectShape(
                        left = localClip.left,
                        top = localClip.top,
                        right = localClip.right,
                        bottom = localClip.bottom,
                        radius = localRadius
                    )

                    // Keep the morphing photo or album/person-with-cover 100% solid throughout the flight
                    // (since the source slot is vacated and the visuals match pixel-for-pixel!).
                    // Fade gracefully when there is no cover (locked/empty) or target is off-screen.
                    alpha = when {
                        !g.hasTarget -> (1f - e).pow(1.15f).coerceIn(0f, 1f)
                        canSolidlyHandOff -> 1f
                        else -> ((1f - e) / 0.35f).coerceIn(0f, 1f)
                    }
                }
        ) {
            if (canAttemptPerTileCollage || isDecoupledAlbumCardMorph) {
                // Opaque surface backing during decoupled album card morph (and collage predictive
                // preview) so crossfading content never flashes dark holes mid-flight.
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .drawBehind {
                            if (!morphActiveFor()) return@drawBehind
                            val p = resolvePose()
                            val showBacking = (canAttemptPerTileCollage && p.previewStart > 0f) ||
                                (isDecoupledAlbumCardMorph && p.previewStart <= 0f && !p.isRest)
                            if (showBacking) {
                                drawRect(surfaceBg)
                            }
                        }
                )
            }
            Box(
                modifier = Modifier
                    .layout { measurable, constraints ->
                        if (bypassContentHitTest) {
                            layout(0, 0) {}
                        } else {
                            val placeable = measurable.measure(constraints)
                            layout(placeable.width, placeable.height) {
                                placeable.place(0, 0)
                            }
                        }
                    }
                    .fillMaxSize()
                    .then(
                        if (blockInvisibleOpenClicks) {
                            Modifier.pointerInput(entryId) {
                                awaitPointerEventScope {
                                    while (true) {
                                        awaitPointerEvent(PointerEventPass.Initial).changes.forEach { it.consume() }
                                    }
                                }
                            }
                        } else {
                            Modifier
                        }
                    )
                    .onGloballyPositioned { screenCoordsRef.coords = it }
                    .graphicsLayer {
                        if ((!canAttemptPerTileCollage && !isDecoupledAlbumCardMorph) || !morphActiveFor()) return@graphicsLayer
                        val pose = resolvePose()
                        if (pose.isRest) {
                            scaleX = 1f
                            scaleY = 1f
                            translationX = 0f
                            translationY = 0f
                            alpha = 1f
                            return@graphicsLayer
                        }
                        val w = size.width
                        val h = size.height
                        if (w <= 1f || h <= 1f) return@graphicsLayer
                        val g = computeGeometry(w, h, pose)
                        if (!g.hasTarget) {
                            scaleX = 1f
                            scaleY = 1f
                            translationX = 0f
                            translationY = 0f
                            alpha = 1f
                            return@graphicsLayer
                        }
                        if (isDecoupledAlbumCardMorph && pose.previewStart <= 0f) {
                            // Subtle Apple-style liquid zoom & center drift so corner-clipped single-album
                            // morphs glide smoothly with the card instead of guillotining a rigid edge.
                            val s = 1f - 0.08f * pose.flight
                            scaleX = s
                            scaleY = s
                            translationX = (g.current.center.x - w * 0.5f) * 0.18f
                            translationY = (g.current.center.y - h * 0.5f) * 0.16f
                            alpha = HyperOsAlbumMorphMath.contentAlpha(pose.flight, pose.closing)
                            return@graphicsLayer
                        }
                        if (!pose.closing) {
                            // Open: true 1:1 crisp fade-in with whisper-subtle lift settle while the 4 hero covers glide out!
                            val openProgress = (1f - pose.flight).coerceIn(0f, 1f)
                            scaleX = 1f
                            scaleY = 1f
                            translationX = 0f
                            translationY = (1f - openProgress).pow(1.4f) * subtleLiftPx
                            alpha = ((openProgress - 0.22f) / 0.44f).coerceIn(0f, 1f)
                        } else if (pose.previewStart > 0f) {
                            // Predictive-back preview & release: match card preview scale centered on startRect
                            val startScale = morphScale(g.contentFrame, g.startRect)
                            scaleX = startScale
                            scaleY = startScale
                            translationX = g.startRect.center.x - w * 0.5f
                            translationY = g.startRect.center.y - h * 0.5f
                            alpha = if (pose.flight <= 0.002f) {
                                1f
                            } else {
                                (1f - pose.flight / 0.48f).coerceIn(0f, 1f)
                            }
                        } else {
                            // Button-back close: labels/chrome/leftovers dissolve cleanly BEFORE Albums fades back in
                            scaleX = 1f
                            scaleY = 1f
                            translationX = 0f
                            translationY = 0f
                            val t = (pose.flight / 0.44f).coerceIn(0f, 1f)
                            alpha = 1f - t * t * (3f - 2f * t)
                        }
                    }
            ) {
                CompositionLocalProvider(
                    LocalNavScopeId provides entryId,
                    LocalScreenRootCoords provides screenCoordsRef
                ) {
                    content(isMorphing)
                }
            }

            if (isMorphing) {
                when (albumCoverInfo) {
                    is AlbumCoverMorphInfo.Single -> AlbumCoverMorphOverlay(
                        coverInfo = albumCoverInfo,
                        geometry = overlayGeometry,
                        isDecoupledContainer = isDecoupledAlbumCardMorph,
                        isClosingProvider = { animTransition.targetState == EnterExitState.PostExit },
                        modifier = Modifier.align(
                            if (isDecoupledAlbumCardMorph) AbsoluteAlignment.TopLeft else Alignment.TopCenter
                        )
                    )
                    is AlbumCoverMorphInfo.Person -> PersonAvatarMorphOverlay(
                        coverInfo = albumCoverInfo,
                        geometry = overlayGeometry,
                        modifier = Modifier.align(Alignment.TopCenter)
                    )
                    is AlbumCoverMorphInfo.Collage -> if (!canAttemptPerTileCollage) {
                        val target = originTracker.boundsFor(targetKey, fallbackToLastBounds, scopeId = parentScopeId)
                        if (isDecoupledAlbumCardMorph || (target != null && target.width >= 16f && target.height >= 16f)) {
                            DecoupledCollageCoverMorphOverlay(
                                coverInfo = albumCoverInfo,
                                geometry = overlayGeometry,
                                isDecoupledContainer = isDecoupledAlbumCardMorph,
                                isClosingProvider = { animTransition.targetState == EnterExitState.PostExit },
                                isPredictiveProvider = {
                                    originTracker.backGestureActive ||
                                        originTracker.isPredictivePopEntry(entryId) ||
                                        seekHandoff.releaseProgress >= 0f
                                },
                                verticalCropBias = verticalCropBias,
                                fallbackTargetWidthDp = if (target != null && target.width >= 16f) {
                                    with(density) { target.width.toDp() }
                                } else {
                                    156.dp
                                },
                                modifier = Modifier.align(AbsoluteAlignment.TopLeft)
                            )
                        }
                    }
                    null -> Unit
                }
            }
        }

        if (isMorphing && canAttemptPerTileCollage) {
            CollagePerTileMorphOverlay(
                coverInfo = collageCover,
                originTracker = originTracker,
                geometry = overlayGeometry,
                isClosingProvider = { animTransition.targetState == EnterExitState.PostExit },
                areChildRectsValid = { w, h -> areAllChildRectsValid(w, h) },
                resolveChildRect = { idx, w, h -> resolveChildRect(idx, w, h) },
                frameSizeRef = frameSizeRef,
                targetCornerPx = targetCornerPx,
                verticalCropBias = verticalCropBias
            )
        }
    }
}

/**
 * Draws each tile of a collapsed 2/3/4 split album cover in full-screen untransformed space
 * with ZERO dynamic shadow blurs, ZERO per-frame allocations, and uniform aspect-preserving
 * cropping. Reuses the exact same 4 tiles for both per-tile flight AND packed-collage fallback
 * so there are zero duplicate `AsyncImage` composables or flicker frames.
 */
@Composable
private fun CollagePerTileMorphOverlay(
    coverInfo: AlbumCoverMorphInfo.Collage,
    originTracker: AlbumTransitionOriginTracker,
    geometry: () -> MorphGeometry?,
    isClosingProvider: () -> Boolean,
    areChildRectsValid: (Float, Float) -> Boolean,
    resolveChildRect: (Int, Float, Float) -> Rect?,
    frameSizeRef: FrameSizeHolder,
    targetCornerPx: Float,
    verticalCropBias: Float
) {
    val context = LocalContext.current
    val imageLoader = LocalGalleryImageLoader.current
    val density = LocalDensity.current
    val gapPx = with(density) { 2.dp.toPx() }
    val previews = remember(coverInfo.previews) { coverInfo.previews.take(4) }
    val count = previews.size
    // Fixed constant tile base size avoids Frame-1 re-measure/recomposition
    val tileBaseDp = 156.dp

    val tileRequests = remember(previews, coverInfo.isUnmeteredWifi) {
        previews.map { preview ->
            if (preview.isLocal) {
                val uri = preview.thumbnailLink ?: return@map null
                val key = DriveConstants.stableThumbMemoryKey(preview.itemId)
                ImageRequest.Builder(context)
                    .data(LocalThumbnailRequest(uri, preview.isVideo))
                    .size(360)
                    .scale(Scale.FILL)
                    .precision(Precision.INEXACT)
                    .allowRgb565(false)
                    .memoryCacheKey(key)
                    .placeholderMemoryCacheKey(key)
                    .crossfade(false)
                    .build()
            } else {
                val key = DriveConstants.stableThumbMemoryKey(preview.itemId)
                ImageRequest.Builder(context)
                    .data(
                        com.luminagallery.drive.data.repository.DriveThumbnailRequest(
                            fileId = preview.itemId,
                            thumbnailLink = preview.thumbnailLink,
                            isUnmeteredWifi = coverInfo.isUnmeteredWifi,
                            isVideo = preview.isVideo,
                            sizeBytes = preview.sizeBytes,
                            requestedMaxPx = 360
                        )
                    )
                    .size(360)
                    .scale(Scale.FILL)
                    .precision(Precision.INEXACT)
                    .allowRgb565(false)
                    .memoryCacheKey(key)
                    .placeholderMemoryCacheKey(key)
                    .diskCacheKey(DriveConstants.stableThumbDiskKey(preview.itemId))
                    .crossfade(false)
                    .build()
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        for (idx in 0 until count) {
            val preview = previews[idx]
            val request = tileRequests[idx]
            Box(
                modifier = Modifier
                    .align(AbsoluteAlignment.TopLeft)
                    .size(tileBaseDp)
                    .graphicsLayer {
                        @Suppress("UNUSED_VARIABLE")
                        val rev = originTracker.boundsRevision
                        val g = geometry()
                        val s = frameSizeRef.value
                        if (g == null || !g.hasTarget || g.flight <= 0.002f ||
                            s.width <= 1 || s.height <= 1 ||
                            size.width <= 0f || size.height <= 0f
                        ) {
                            alpha = 0f
                            return@graphicsLayer
                        }
                        val sw = s.width.toFloat()
                        val sh = s.height.toFloat()
                        val settledChild = resolveChildRect(idx, sw, sh)
                        val baseFrame = Rect(0f, 0f, size.width, size.height)

                        if (settledChild != null) {
                            val openRect = CollageMorphMath.projectLocalRectThroughMorph(
                                localRect = settledChild,
                                contentFrame = g.contentFrame,
                                startFrame = g.startRect,
                                cropBias = verticalCropBias.coerceIn(0f, 1f)
                            )
                            val collapsedRect = CollageMorphMath.tileSourceRect(
                                collageRect = g.dstRect,
                                index = idx,
                                count = count,
                                gapPx = gapPx
                            )
                            val isLongTravel = !CollageMorphMath.isPerTileCollageWithinReach(
                                originX = (g.dstRect.center.x / sw).coerceIn(0f, 1f),
                                originY = (g.dstRect.center.y / sh).coerceIn(0f, 1f)
                            )
                            val cur = CollageMorphMath.interpolateTileRect(
                                openRect = openRect,
                                collapsedRect = collapsedRect,
                                flight = g.flight,
                                isLongTravel = isLongTravel,
                                closing = isClosingProvider()
                            )
                            val uScale = morphScale(baseFrame, cur)
                            val localClip = morphClipRect(baseFrame, cur, uScale, cropBias = 0.5f)

                            transformOrigin = TransformOrigin(0.5f, 0.5f)
                            scaleX = uScale
                            scaleY = uScale
                            translationX = cur.center.x - size.width * 0.5f
                            translationY = cur.center.y - size.height * 0.5f

                            val openScale = morphScale(g.contentFrame, g.startRect)
                            val openCornerPx = targetCornerPx * openScale
                            val corners = CollageMorphMath.tileCornersPx(
                                index = idx,
                                count = count,
                                outerRadiusPx = targetCornerPx,
                                openProgress = 1f - g.flight,
                                openRadiusPx = openCornerPx
                            )
                            val maxCorner = min(cur.width, cur.height) * 0.5f
                            val inv = 1f / uScale
                            clip = true
                            shape = MorphAsymmetricRoundRectShape(
                                left = localClip.left,
                                top = localClip.top,
                                right = localClip.right,
                                bottom = localClip.bottom,
                                topStart = corners.topStart.coerceIn(0f, maxCorner) * inv,
                                topEnd = corners.topEnd.coerceIn(0f, maxCorner) * inv,
                                bottomEnd = corners.bottomEnd.coerceIn(0f, maxCorner) * inv,
                                bottomStart = corners.bottomStart.coerceIn(0f, maxCorner) * inv
                            )
                            shadowElevation = 0f
                            alpha = if (preview.isNestedCollage) {
                                val t = (g.flight / 0.14f).coerceIn(0f, 1f)
                                t * t * (3f - 2f * t)
                            } else {
                                1f
                            }
                        } else {
                            // Seamless packed-collage fallback reusing the exact same 4 tiles
                            val coverAlpha = albumCoverAlpha(g.flight)
                            if (coverAlpha <= 0.002f) {
                                alpha = 0f
                                return@graphicsLayer
                            }
                            val gapScale = (g.current.width / g.dstRect.width.coerceAtLeast(1f)).coerceIn(0.5f, 2f)
                            val cur = CollageMorphMath.tileSourceRect(
                                collageRect = g.current,
                                index = idx,
                                count = count,
                                gapPx = gapPx * gapScale
                            )
                            val uScale = morphScale(baseFrame, cur)
                            val localClip = morphClipRect(baseFrame, cur, uScale, cropBias = 0.5f)
                            transformOrigin = TransformOrigin(0.5f, 0.5f)
                            scaleX = uScale
                            scaleY = uScale
                            translationX = cur.center.x - size.width * 0.5f
                            translationY = cur.center.y - size.height * 0.5f

                            val outerPx = (targetCornerPx * gapScale).coerceIn(0f, min(cur.width, cur.height) * 0.5f)
                            val corners = CollageMorphMath.tileCornersPx(
                                index = idx,
                                count = count,
                                outerRadiusPx = outerPx,
                                openProgress = 0f,
                                openRadiusPx = outerPx
                            )
                            val inv = 1f / uScale
                            clip = true
                            shape = MorphAsymmetricRoundRectShape(
                                left = localClip.left,
                                top = localClip.top,
                                right = localClip.right,
                                bottom = localClip.bottom,
                                topStart = corners.topStart * inv,
                                topEnd = corners.topEnd * inv,
                                bottomEnd = corners.bottomEnd * inv,
                                bottomStart = corners.bottomStart * inv
                            )
                            shadowElevation = 0f
                            alpha = coverAlpha
                        }
                    }
                    .background(MaterialTheme.colorScheme.surfaceContainer)
            ) {
                if (request != null) {
                    AsyncImage(
                        model = request,
                        imageLoader = imageLoader,
                        contentDescription = null,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize()
                    )
                }
            }
        }

        if (coverInfo.showDriveBadge) {
            val badgePaddingPx = with(density) { 6.dp.toPx() }
            Box(
                modifier = Modifier
                    .align(AbsoluteAlignment.TopLeft)
                    .graphicsLayer {
                        @Suppress("UNUSED_VARIABLE")
                        val rev = originTracker.boundsRevision
                        val g = geometry()
                        val s = frameSizeRef.value
                        if (g == null || !g.hasTarget || s.width <= 1 || s.height <= 1) {
                            alpha = 0f
                            return@graphicsLayer
                        }
                        val fade = ((g.flight - 0.72f) / 0.28f).coerceIn(0f, 1f)
                        alpha = fade
                        if (fade <= 0.002f) return@graphicsLayer
                        val anchor = if (areChildRectsValid(s.width.toFloat(), s.height.toFloat())) g.dstRect else g.current
                        translationX = anchor.right - size.width - badgePaddingPx
                        translationY = anchor.top + badgePaddingPx
                    }
            ) {
                GoogleDriveBadge(badgeSize = 22.dp)
            }
        }
    }
}

internal fun morphScale(source: Rect, current: Rect): Float =
    max(
        current.width.coerceAtLeast(1f) / source.width,
        current.height.coerceAtLeast(1f) / source.height
    ).coerceIn(0.02f, 6f)

internal fun morphClipRect(source: Rect, current: Rect, scale: Float, cropBias: Float): Rect {
    val width = (current.width.coerceAtLeast(1f) / scale).coerceIn(1f, source.width)
    val height = (current.height.coerceAtLeast(1f) / scale).coerceIn(1f, source.height)
    val left = source.left + (source.width - width) * 0.5f
    val top = source.top + (source.height - height) * cropBias
    return Rect(left, top, left + width, top + height)
}

private fun albumCoverAlpha(progress: Float): Float = ((progress - 0.24f) / 0.56f).coerceIn(0f, 1f)

/**
 * Seamless circular person portrait crossfade drawn strictly inside [HyperOsRectMorphFrame]
 * while a Person's album expands out of or collapses back into its circular avatar.
 * Reuses the exact Coil memory-cache key as `PersonAvatar` so frame 0 is synchronous & crisp.
 */
@Composable
private fun PersonAvatarMorphOverlay(
    coverInfo: AlbumCoverMorphInfo.Person,
    geometry: () -> MorphGeometry?,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val imageLoader = LocalGalleryImageLoader.current
    val cropFile = remember(coverInfo.cropPath) {
        coverInfo.cropPath?.takeIf { it.isNotBlank() }?.let { File(it) }?.takeIf { it.exists() }
    }
    val fileStamp = remember(cropFile) { cropFile?.lastModified() ?: 0L }
    val avatarRequest = remember(cropFile, fileStamp) {
        cropFile?.let { file ->
            ImageRequest.Builder(context)
                .data(file)
                .memoryCacheKey("person_avatar_${file.name}_$fileStamp")
                .placeholderMemoryCacheKey("person_avatar_${file.name}_$fileStamp")
                .size(256)
                .crossfade(false)
                .build()
        }
    }

    Box(
        modifier = modifier
            .fillMaxWidth()
            .aspectRatio(1f)
            .graphicsLayer {
                val g = geometry()
                if (g == null) {
                    alpha = 0f
                    return@graphicsLayer
                }
                val coverAlpha = albumCoverAlpha(g.flight)
                alpha = coverAlpha
                if (coverAlpha <= 0.002f) return@graphicsLayer

                val coverSide = size.width
                if (g.hasTarget && coverSide > 1f) {
                    val uScale = morphScale(g.contentFrame, g.current)
                    val localH = (g.current.height.coerceAtLeast(1f) / uScale).coerceAtLeast(coverSide)
                    val extra = (localH / coverSide).coerceIn(1f, 3f)
                    transformOrigin = TransformOrigin(0.5f, 0f)
                    scaleX = extra
                    scaleY = extra
                }
            }
            .background(MaterialTheme.colorScheme.surfaceContainerHighest),
        contentAlignment = Alignment.Center
    ) {
        if (avatarRequest != null) {
            AsyncImage(
                model = avatarRequest,
                imageLoader = imageLoader,
                contentDescription = null,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
            )
        } else {
            Icon(
                imageVector = if (coverInfo.isPet) Icons.Rounded.Pets else Icons.Rounded.Person,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.7f),
                modifier = Modifier.size(96.dp)
            )
        }
    }
}

/**
 * Seamless album cover crossfade drawn strictly inside [HyperOsRectMorphFrame] while an album is
 * expanding out of or collapsing back into its rounded cover card on Home/Collections.
 * Uses the exact Coil memory-cache key as `FolderCoverArtwork` so frame 0 is synchronous & crisp.
 */
@Composable
private fun AlbumCoverMorphOverlay(
    coverInfo: AlbumCoverMorphInfo.Single,
    geometry: () -> MorphGeometry?,
    isDecoupledContainer: Boolean = false,
    isClosingProvider: () -> Boolean = { false },
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val imageLoader = LocalGalleryImageLoader.current
    val coverRequest = remember(coverInfo) {
        val preview = coverInfo.preview
        if (preview.isLocal) {
            val uriStr = preview.thumbnailLink ?: return@remember null
            ImageRequest.Builder(context)
                .data(LocalThumbnailRequest(uriStr, preview.isVideo))
                .size(360)
                .scale(Scale.FILL)
                .precision(Precision.INEXACT)
                .allowRgb565(false)
                .memoryCacheKey(DriveConstants.stableThumbMemoryKey(preview.itemId))
                .placeholderMemoryCacheKey(DriveConstants.stableThumbMemoryKey(preview.itemId))
                .crossfade(false)
                .build()
        } else {
            ImageRequest.Builder(context)
                .data(
                    com.luminagallery.drive.data.repository.DriveThumbnailRequest(
                        fileId = preview.itemId,
                        thumbnailLink = preview.thumbnailLink,
                        isUnmeteredWifi = coverInfo.isUnmeteredWifi,
                        isVideo = preview.isVideo,
                        sizeBytes = preview.sizeBytes,
                        requestedMaxPx = 360
                    )
                )
                .size(360)
                .scale(Scale.FILL)
                .precision(Precision.INEXACT)
                .allowRgb565(false)
                .memoryCacheKey(DriveConstants.stableThumbMemoryKey(preview.itemId))
                .placeholderMemoryCacheKey(DriveConstants.stableThumbMemoryKey(preview.itemId))
                .diskCacheKey(DriveConstants.stableThumbDiskKey(preview.itemId))
                .crossfade(false)
                .build()
        }
    } ?: return

    val sizeMod = if (isDecoupledContainer) {
        Modifier.size(156.dp)
    } else {
        Modifier
            .fillMaxWidth()
            .aspectRatio(1f)
    }
    Box(
        modifier = modifier
            .then(sizeMod)
            .graphicsLayer {
                val g = geometry()
                if (g == null) {
                    alpha = 0f
                    return@graphicsLayer
                }
                if (isDecoupledContainer) {
                    val coverAlpha = HyperOsAlbumMorphMath.coverAlpha(g.flight, isClosingProvider())
                    alpha = coverAlpha
                    if (coverAlpha <= 0.002f || size.width <= 1f || size.height <= 1f) return@graphicsLayer
                    val baseFrame = Rect(0f, 0f, size.width, size.height)
                    val uScale = morphScale(baseFrame, g.current)
                    transformOrigin = TransformOrigin(0.5f, 0.5f)
                    scaleX = uScale
                    scaleY = uScale
                    translationX = g.current.center.x - size.width * 0.5f
                    translationY = g.current.center.y - size.height * 0.5f
                    return@graphicsLayer
                }
                // 100% opaque right at the card (flight >= 0.80), dissolving cleanly into the album grid
                // between 0.80 and 0.24 so the transition feels like a single living card.
                val coverAlpha = albumCoverAlpha(g.flight)
                alpha = coverAlpha
                if (coverAlpha <= 0.002f) return@graphicsLayer

                // Smoothly keep the cover filling the morphing clip height as it stretches from
                // 1:1 square toward full screen so no bottom edge is ever exposed mid-crossfade.
                val coverSide = size.width
                if (g.hasTarget && coverSide > 1f) {
                    val uScale = morphScale(g.contentFrame, g.current)
                    val localH = (g.current.height.coerceAtLeast(1f) / uScale).coerceAtLeast(coverSide)
                    val extra = (localH / coverSide).coerceIn(1f, 3f)
                    transformOrigin = TransformOrigin(0.5f, 0f)
                    scaleX = extra
                    scaleY = extra
                }
            }
    ) {
        AsyncImage(
            model = coverRequest,
            imageLoader = imageLoader,
            contentDescription = null,
            contentScale = ContentScale.Crop,
            modifier = Modifier.fillMaxSize()
        )
    }
}

@Composable
private fun DecoupledCollageCoverMorphOverlay(
    coverInfo: AlbumCoverMorphInfo.Collage,
    geometry: () -> MorphGeometry?,
    isDecoupledContainer: Boolean,
    isClosingProvider: () -> Boolean,
    isPredictiveProvider: () -> Boolean,
    verticalCropBias: Float,
    fallbackTargetWidthDp: Dp,
    modifier: Modifier = Modifier
) {
    val density = LocalDensity.current
    val useDecoupled = isDecoupledContainer && !isPredictiveProvider()
    val sizeDp = if (useDecoupled) 156.dp else fallbackTargetWidthDp
    CollectionCoverArtwork(
        previewCovers = coverInfo.previews,
        hasDriveChild = if (useDecoupled) false else coverInfo.showDriveBadge,
        isUnmeteredWifi = coverInfo.isUnmeteredWifi,
        cornerRadius = 0.dp,
        showBorder = false,
        modifier = modifier
            .size(sizeDp)
            .graphicsLayer {
                val g = geometry()
                if (g == null || size.width <= 1f || size.height <= 1f) {
                    alpha = 0f
                    return@graphicsLayer
                }
                if (useDecoupled) {
                    val coverAlpha = HyperOsAlbumMorphMath.coverAlpha(g.flight, isClosingProvider())
                    alpha = coverAlpha
                    if (coverAlpha <= 0.002f) return@graphicsLayer
                    val baseFrame = Rect(0f, 0f, size.width, size.height)
                    val uScale = morphScale(baseFrame, g.current)
                    transformOrigin = TransformOrigin(0.5f, 0.5f)
                    scaleX = uScale
                    scaleY = uScale
                    translationX = g.current.center.x - size.width * 0.5f
                    translationY = g.current.center.y - size.height * 0.5f
                    return@graphicsLayer
                }
                alpha = albumCoverAlpha(g.flight)
                if (alpha <= 0f) return@graphicsLayer

                val clip = morphClipRect(
                    g.contentFrame,
                    g.current,
                    morphScale(g.contentFrame, g.current),
                    verticalCropBias.coerceIn(0f, 1f)
                )
                val scale = max(clip.width / size.width, clip.height / size.height)
                transformOrigin = TransformOrigin(0f, 0f)
                scaleX = scale
                scaleY = scale
                translationX = clip.center.x - size.width * scale * 0.5f
                translationY = clip.center.y - size.height * scale * 0.5f
            }
    )
    if (useDecoupled && coverInfo.showDriveBadge) {
        val badgePaddingPx = with(density) { 6.dp.toPx() }
        Box(
            modifier = modifier.graphicsLayer {
                val g = geometry()
                if (g == null || !g.hasTarget) {
                    alpha = 0f
                    return@graphicsLayer
                }
                val fade = ((g.flight - 0.65f) / 0.35f).coerceIn(0f, 1f)
                alpha = fade
                if (fade <= 0.002f) return@graphicsLayer
                translationX = g.current.right - size.width - badgePaddingPx
                translationY = g.current.top + badgePaddingPx
            }
        ) {
            GoogleDriveBadge(badgeSize = 22.dp)
        }
    }
}

/**
 * Xiaomi HyperOS page frame for regular (non-morph) screens, synchronised with the
 * Navigation Compose transition:
 *  - Push / back-button pop: crisp horizontal slide with smooth depth scrim & fading edge shadow.
 *  - Left-edge predictive back: tracks the thumb 1:1 with parallax, continuing smoothly on release.
 *  - Right-edge predictive back: HyperOS rounded floating card lift with zero backwards motion.
 *  - Provides settled [LocalScreenRootCoords] + [LocalNavScopeId] so any child tile/card/avatar
 *    records exact full-screen pixel coordinates even mid-transition.
 */
@Composable
fun AnimatedVisibilityScope.HyperOsTransitionFrame(
    entryId: String? = null,
    content: @Composable () -> Unit
) {
    val tracker = LocalAlbumTransitionOrigin.current
    val animTransition = transition
    val pageFraction = rememberLinearPageFraction(tracker)
    val pageMotion = remember(animTransition, pageFraction) {
        PageSlideMotion(animTransition, tracker, pageFraction)
    }
    val screenCoordsRef = remember(entryId) { ScreenCoordsHolder() }
    Box(
        modifier = Modifier
            .fillMaxSize()
            .hyperOsPageMotion(pageMotion, tracker)
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .onGloballyPositioned { screenCoordsRef.coords = it }
        ) {
            CompositionLocalProvider(
                LocalNavScopeId provides entryId,
                LocalScreenRootCoords provides screenCoordsRef
            ) {
                content()
            }
        }
    }
}

/**
 * Fires immediate background Coil pre-decoding for the top visible tiles of an album right on
 * tap — before the navigation transition even reaches frame 2!
 */
fun prefetchAlbumThumbnails(
    context: Context,
    imageLoader: ImageLoader,
    items: List<MediaItem>,
    isUnmeteredWifi: Boolean,
    maxItems: Int = 16,
    isTrashed: Boolean = false
) {
    if (items.isEmpty()) return
    val count = items.size.coerceAtMost(maxItems)
    for (i in 0 until count) {
        val item = items[i]
        val mime = item.mimeType.lowercase()
        val useRgb565 = item.isVideo || (!mime.contains("png") && !mime.contains("webp") && !mime.contains("gif"))
        val request = if (item.isLocal && !item.localContentUri.isNullOrBlank()) {
            ImageRequest.Builder(context)
                .data(LocalThumbnailRequest(item.localContentUri, item.isVideo, isTrashed = isTrashed))
                .size(360)
                .scale(Scale.FILL)
                .precision(Precision.INEXACT)
                .allowRgb565(useRgb565)
                .memoryCacheKey(DriveConstants.stableThumbMemoryKey(item.id))
                .crossfade(false)
                .build()
        } else {
            ImageRequest.Builder(context)
                .data(
                    com.luminagallery.drive.data.repository.DriveThumbnailRequest(
                        fileId = item.id,
                        thumbnailLink = item.thumbnailLink,
                        isUnmeteredWifi = isUnmeteredWifi,
                        isVideo = item.isVideo,
                        sizeBytes = item.sizeBytes,
                        requestedMaxPx = 360
                    )
                )
                .size(360)
                .scale(Scale.FILL)
                .precision(Precision.INEXACT)
                .allowRgb565(useRgb565)
                .memoryCacheKey(DriveConstants.stableThumbMemoryKey(item.id))
                .diskCacheKey(DriveConstants.stableThumbDiskKey(item.id))
                .crossfade(false)
                .build()
        }
        imageLoader.enqueue(request)
    }
}

/**
 * Pre-warms circular person face avatars into Coil's memory cache right before navigating to
 * People so every person circle paints cleanly on Frame 0 without disk-decode pop-in.
 */
fun prefetchPersonAvatars(
    context: Context,
    imageLoader: ImageLoader,
    cropPaths: List<String>,
    maxAvatars: Int = 24
) {
    if (cropPaths.isEmpty()) return
    val count = cropPaths.size.coerceAtMost(maxAvatars)
    for (i in 0 until count) {
        val path = cropPaths[i]
        if (path.isBlank()) continue
        val file = java.io.File(path)
        if (!file.exists()) continue
        val stamp = file.lastModified()
        val req = ImageRequest.Builder(context)
            .data(file)
            .memoryCacheKey("person_avatar_${file.name}_$stamp")
            .size(256)
            .crossfade(false)
            .build()
        imageLoader.enqueue(req)
    }
}

/**
 * Pre-warms visible Google Drive album covers (including split collage tiles) right after
 * pinned roots load from Room so Drive album cards paint immediately without gray delays.
 */
fun prefetchDriveAlbumCovers(
    context: Context,
    imageLoader: ImageLoader,
    folders: List<com.luminagallery.drive.domain.model.DriveFolder>,
    isUnmeteredWifi: Boolean,
    maxCovers: Int = 16
) {
    if (folders.isEmpty()) return
    val enqueuedIds = HashSet<String>(maxCovers)
    for (folder in folders) {
        if (enqueuedIds.size >= maxCovers) break
        if (folder.isLocal || folder.isLocked) continue

        if (folder.subfolderCount > 0 && folder.previewCovers.size >= 2) {
            for (preview in folder.previewCovers.take(4)) {
                if (enqueuedIds.size >= maxCovers) break
                if (preview.isLocal || !enqueuedIds.add(preview.itemId)) continue
                val req = ImageRequest.Builder(context)
                    .data(
                        com.luminagallery.drive.data.repository.DriveThumbnailRequest(
                            fileId = preview.itemId,
                            thumbnailLink = preview.thumbnailLink,
                            isUnmeteredWifi = isUnmeteredWifi,
                            isVideo = preview.isVideo,
                            sizeBytes = preview.sizeBytes,
                            requestedMaxPx = 360
                        )
                    )
                    .size(360)
                    .precision(Precision.INEXACT)
                    .allowRgb565(false)
                    .memoryCacheKey(DriveConstants.stableThumbMemoryKey(preview.itemId))
                    .placeholderMemoryCacheKey(DriveConstants.stableThumbMemoryKey(preview.itemId))
                    .diskCacheKey(DriveConstants.stableThumbDiskKey(preview.itemId))
                    .crossfade(false)
                    .build()
                imageLoader.enqueue(req)
            }
        } else {
            val coverId = folder.coverItemId ?: continue
            if (!enqueuedIds.add(coverId)) continue
            val req = ImageRequest.Builder(context)
                .data(
                    com.luminagallery.drive.data.repository.DriveThumbnailRequest(
                        fileId = coverId,
                        thumbnailLink = folder.coverThumbnailLink,
                        isUnmeteredWifi = isUnmeteredWifi,
                        isVideo = folder.coverIsVideo,
                        sizeBytes = folder.coverSizeBytes,
                        requestedMaxPx = 360
                    )
                )
                .size(360)
                .precision(Precision.INEXACT)
                .allowRgb565(false)
                .memoryCacheKey(DriveConstants.stableThumbMemoryKey(coverId))
                .placeholderMemoryCacheKey(DriveConstants.stableThumbMemoryKey(coverId))
                .diskCacheKey(DriveConstants.stableThumbDiskKey(coverId))
                .crossfade(false)
                .build()
            imageLoader.enqueue(req)
        }
    }
}

/**
 * Pre-warms child covers (local albums, Drive folders, and nested collection preview tiles)
 * into Coil's memory cache right on collection tap so Frame 0 of the expand morph paints crisply.
 */
fun prefetchCollectionChildCovers(
    context: Context,
    imageLoader: ImageLoader,
    items: List<com.luminagallery.drive.domain.model.AlbumGridItem>,
    isUnmeteredWifi: Boolean,
    maxCovers: Int = 16
) {
    if (items.isEmpty()) return
    val enqueued = HashSet<String>(maxCovers)
    fun enqueuePreview(preview: AlbumCoverPreview, targetPx: Int) {
        if (enqueued.size >= maxCovers || !enqueued.add(preview.itemId)) return
        val key = DriveConstants.stableThumbMemoryKey(preview.itemId)
        val req = if (preview.isLocal) {
            val uri = preview.thumbnailLink ?: return
            ImageRequest.Builder(context)
                .data(LocalThumbnailRequest(uri, preview.isVideo))
                .size(targetPx)
                .scale(Scale.FILL)
                .precision(Precision.INEXACT)
                .allowRgb565(false)
                .memoryCacheKey(key)
                .placeholderMemoryCacheKey(key)
                .crossfade(false)
                .build()
        } else {
            ImageRequest.Builder(context)
                .data(
                    com.luminagallery.drive.data.repository.DriveThumbnailRequest(
                        fileId = preview.itemId,
                        thumbnailLink = preview.thumbnailLink,
                        isUnmeteredWifi = isUnmeteredWifi,
                        isVideo = preview.isVideo,
                        sizeBytes = preview.sizeBytes,
                        requestedMaxPx = targetPx
                    )
                )
                .size(targetPx)
                .scale(Scale.FILL)
                .precision(Precision.INEXACT)
                .allowRgb565(false)
                .memoryCacheKey(key)
                .placeholderMemoryCacheKey(key)
                .diskCacheKey(DriveConstants.stableThumbDiskKey(preview.itemId))
                .crossfade(false)
                .build()
        }
        imageLoader.enqueue(req)
    }

    for (entry in items) {
        if (enqueued.size >= maxCovers) break
        when (entry) {
            is com.luminagallery.drive.domain.model.AlbumGridItem.AlbumEntry -> {
                val f = entry.folder
                if (f.isLocked) continue
                if (!f.isLocal && f.subfolderCount > 0 && f.previewCovers.size >= 2) {
                    f.previewCovers.take(4).forEach { enqueuePreview(it, 360) }
                } else {
                    val coverId = f.coverItemId ?: continue
                    enqueuePreview(
                        AlbumCoverPreview(
                            itemId = coverId,
                            thumbnailLink = f.coverThumbnailLink,
                            isLocal = f.isLocal,
                            isVideo = f.coverIsVideo,
                            sizeBytes = f.coverSizeBytes
                        ),
                        360
                    )
                }
            }
            is com.luminagallery.drive.domain.model.AlbumGridItem.CollectionEntry -> {
                entry.previewCovers.take(4).forEach { enqueuePreview(it, 360) }
            }
        }
    }
}

internal const val SYSTEM_EDGE_BACK_GUARD_DP = 28f

/**
 * Returns true when a touch begins inside the left or right Android system gesture back-arrow strip.
 * Used to prevent horizontal pagers, sidebars, and swipe-dismiss detectors from shifting the current
 * page sideways while the user pulls the system `<` back arrow from the screen edge.
 */
internal fun isInSystemEdgeBackZone(
    touchX: Float,
    viewportWidthPx: Float,
    edgeWidthPx: Float
): Boolean {
    if (viewportWidthPx <= 0f || edgeWidthPx <= 0f) return false
    val clampedEdge = edgeWidthPx.coerceAtMost(viewportWidthPx * 0.25f)
    return touchX <= clampedEdge || touchX >= (viewportWidthPx - clampedEdge)
}

/**
 * Pure-Kotlin state tracker for [blockSystemEdgeBackHorizontalScroll] (100% JVM unit-testable).
 * Keeps horizontal scroll/fling blocked during an active edge-strip touch AND for a short grace
 * window on release/cancel so the final lift frame never flings the pager, while instantly
 * unblocking the moment the user touches anywhere in the interior.
 */
internal class EdgeBackTouchGuardState(
    private val releaseGraceMs: Long = 120L
) {
    private var activeEdgeTouch: Boolean = false
    private var lastEdgeEndUptimeMs: Long = Long.MIN_VALUE

    fun onEdgeDown() {
        activeEdgeTouch = true
    }

    fun onEdgeEnd(nowUptimeMs: Long) {
        activeEdgeTouch = false
        lastEdgeEndUptimeMs = nowUptimeMs
    }

    fun onInteriorDown() {
        activeEdgeTouch = false
        lastEdgeEndUptimeMs = Long.MIN_VALUE
    }

    fun isBlockingHorizontal(nowUptimeMs: Long): Boolean {
        if (activeEdgeTouch) return true
        if (lastEdgeEndUptimeMs == Long.MIN_VALUE) return false
        val elapsed = nowUptimeMs - lastEdgeEndUptimeMs
        return elapsed in 0L..releaseGraceMs
    }
}

/**
 * Blocks horizontal scroll & fling deltas on child pagers/carousels whenever a touch starts inside
 * the left or right Android system gesture back-arrow zone, without interfering with normal taps or
 * interior swipes.
 */
internal fun Modifier.blockSystemEdgeBackHorizontalScroll(
    edgeWidthDp: Dp = SYSTEM_EDGE_BACK_GUARD_DP.dp
): Modifier = composed {
    val edgeWidthPx = with(LocalDensity.current) { edgeWidthDp.toPx() }
    val guardState = remember { EdgeBackTouchGuardState() }
    val nestedConnection = remember(guardState) {
        object : NestedScrollConnection {
            override fun onPreScroll(available: Offset, source: NestedScrollSource): Offset {
                return if (source == NestedScrollSource.UserInput &&
                    guardState.isBlockingHorizontal(SystemClock.uptimeMillis())
                ) {
                    Offset(available.x, 0f)
                } else {
                    Offset.Zero
                }
            }

            override suspend fun onPreFling(available: Velocity): Velocity {
                return if (guardState.isBlockingHorizontal(SystemClock.uptimeMillis())) {
                    Velocity(available.x, 0f)
                } else {
                    Velocity.Zero
                }
            }
        }
    }
    this
        .nestedScroll(nestedConnection)
        .pointerInput(edgeWidthPx, guardState) {
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false, pass = PointerEventPass.Initial)
                val inEdge = isInSystemEdgeBackZone(
                    touchX = down.position.x,
                    viewportWidthPx = size.width.toFloat(),
                    edgeWidthPx = edgeWidthPx
                )
                if (!inEdge) {
                    guardState.onInteriorDown()
                    return@awaitEachGesture
                }
                guardState.onEdgeDown()
                try {
                    while (true) {
                        val event = awaitPointerEvent(PointerEventPass.Initial)
                        if (event.changes.none { it.pressed }) break
                    }
                } finally {
                    guardState.onEdgeEnd(SystemClock.uptimeMillis())
                }
            }
        }
}

/**
 * Instant, queue-free back-navigation guard:
 * - Every deliberate back press pops immediately (0 ms delay, zero queued multi-pop bursts).
 * - Blocks accidental rapid duplicate taps on the *same* closing screen from popping the parent
 *   route underneath it during its exit animation.
 */
internal class BackNavigationGuard(
    private val sameEntryCooldownMs: Long = 350L,
    private val minInterPopMs: Long = 140L
) {
    private var lastPoppedEntryId: String? = null
    private var lastPopUptimeMs: Long = Long.MIN_VALUE

    fun recordExternalPop(poppedEntryId: String?, nowUptimeMs: Long) {
        if (poppedEntryId != null) {
            lastPoppedEntryId = poppedEntryId
        }
        lastPopUptimeMs = nowUptimeMs
    }

    fun tryPop(
        currentEntryId: String?,
        hasPrevious: Boolean,
        nowUptimeMs: Long,
        expectedEntryId: String? = null
    ): Boolean {
        if (!hasPrevious || currentEntryId == null) return false
        if (expectedEntryId != null && expectedEntryId != currentEntryId) return false
        val elapsed = if (lastPopUptimeMs == Long.MIN_VALUE) {
            Long.MAX_VALUE
        } else {
            nowUptimeMs - lastPopUptimeMs
        }
        if (currentEntryId == lastPoppedEntryId && elapsed in 0L until sameEntryCooldownMs) {
            return false
        }
        if (elapsed in 0L until minInterPopMs) {
            return false
        }
        lastPoppedEntryId = currentEntryId
        lastPopUptimeMs = nowUptimeMs
        return true
    }
}

/**
 * Pure-Kotlin timing and gating math for subtle, HyperOS / Apple Photos–grade staggered entrances.
 * Designed to feel crisp and editorial while NEVER blocking navigation, touch input, or scrolling.
 */
internal object LuminaStaggerMath {
    const val DEFAULT_STEP_MS = 22L
    const val DEFAULT_MAX_STEPS = 7
    const val DEFAULT_REVEAL_WINDOW_MS = 520L

    fun computeDelayMs(
        index: Int,
        stepMs: Long = DEFAULT_STEP_MS,
        maxSteps: Int = DEFAULT_MAX_STEPS,
        initialDelayMs: Long = 0L
    ): Long {
        val safeInitial = initialDelayMs.coerceAtLeast(0L)
        val safeStep = stepMs.coerceAtLeast(0L)
        val safeMax = maxSteps.coerceAtLeast(0)
        val clampedIndex = index.coerceIn(0, safeMax)
        return safeInitial + clampedIndex * safeStep
    }

    fun isWithinRevealWindow(
        firstRevealUptimeMs: Long,
        nowUptimeMs: Long,
        windowMs: Long = DEFAULT_REVEAL_WINDOW_MS
    ): Boolean {
        if (firstRevealUptimeMs == Long.MIN_VALUE) return true
        val elapsed = nowUptimeMs - firstRevealUptimeMs
        return elapsed in 0L..windowMs.coerceAtLeast(0L)
    }

    /**
     * Computes card alpha during a staggered reveal. When [startAlpha] is `1f` (used inside
     * decoupled container morphs where `HyperOsAlbumMorphMath.contentAlpha` already owns the
     * master crossfade), cards remain 100% opaque throughout so combined opacity never dips or
     * flickers on AMOLED backgrounds while still gliding smoothly with staggered motion/scale.
     */
    fun computeRevealAlpha(
        progress: Float,
        fadeFraction: Float = 1f,
        startAlpha: Float = 0f
    ): Float {
        val safeStart = startAlpha.coerceIn(0f, 1f)
        if (safeStart >= 0.999f) return 1f
        val p = progress.coerceIn(0f, 1f)
        val safeFade = fadeFraction.coerceIn(0.25f, 1f)
        val fadeProgress = if (safeFade >= 0.999f) {
            p
        } else {
            val t = (p / safeFade).coerceIn(0f, 1f)
            t * t * (3f - 2f * t)
        }
        return (safeStart + (1f - safeStart) * fadeProgress).coerceIn(0f, 1f)
    }
}

/**
 * One-shot entrance memory for a screen, tab, or folder level:
 *  - Animates only the initial above-the-fold wave once on first appearance.
 *  - Never re-animates items when scrolling back/forth or returning from detail screens via morphs.
 *  - Automatically disables entrance animation once [windowMs] has elapsed so fast scrolling stays
 *    100% instant with zero pop-in lag.
 */
@Stable
class LuminaStaggerState(
    private val windowMs: Long = LuminaStaggerMath.DEFAULT_REVEAL_WINDOW_MS,
    alreadyRevealed: Boolean = false
) {
    private val revealedKeys = HashSet<Any>()
    private var firstRevealUptimeMs: Long = Long.MIN_VALUE
    private var sealed: Boolean = alreadyRevealed

    val hasStartedReveal: Boolean
        get() = sealed || firstRevealUptimeMs != Long.MIN_VALUE

    fun claimEntrance(
        key: Any,
        index: Int,
        maxAnimatedIndex: Int,
        nowUptimeMs: Long
    ): Boolean {
        if (sealed) return false
        if (!revealedKeys.add(key)) return false
        if (index < 0 || index > maxAnimatedIndex) {
            if (firstRevealUptimeMs == Long.MIN_VALUE) {
                firstRevealUptimeMs = nowUptimeMs
            }
            return false
        }
        if (firstRevealUptimeMs == Long.MIN_VALUE) {
            firstRevealUptimeMs = nowUptimeMs
            return true
        }
        return LuminaStaggerMath.isWithinRevealWindow(firstRevealUptimeMs, nowUptimeMs, windowMs)
    }

    companion object {
        fun saver(
            windowMs: Long = LuminaStaggerMath.DEFAULT_REVEAL_WINDOW_MS
        ): Saver<LuminaStaggerState, Boolean> = Saver(
            save = { it.hasStartedReveal },
            restore = { restoredRevealed ->
                LuminaStaggerState(
                    windowMs = windowMs,
                    alreadyRevealed = restoredRevealed
                )
            }
        )
    }
}

@Composable
fun rememberLuminaStaggerState(
    vararg keys: Any?,
    windowMs: Long = LuminaStaggerMath.DEFAULT_REVEAL_WINDOW_MS
): LuminaStaggerState {
    val saver = remember(windowMs) { LuminaStaggerState.saver(windowMs) }
    return rememberSaveable(*keys, saver = saver) {
        LuminaStaggerState(windowMs = windowMs)
    }
}

/**
 * Restrained, GPU-only staggered reveal modifier:
 *  - Subtle fade + gentle slide (`10–14.dp`) + micro scale (`0.97f -> 1f`) on `FluidEasing`.
 *  - Zero pointer interception or layout shift — items are immediately interactive at frame 0.
 *  - Plays once per initial reveal via [state]; never re-runs on scroll recycling or back navigation.
 */
fun Modifier.luminaStaggeredReveal(
    key: Any,
    index: Int,
    state: LuminaStaggerState,
    initialDelayMs: Long = 0L,
    stepMs: Long = LuminaStaggerMath.DEFAULT_STEP_MS,
    maxSteps: Int = LuminaStaggerMath.DEFAULT_MAX_STEPS,
    maxAnimatedIndex: Int = maxSteps + 3,
    slideY: Dp = 12.dp,
    slideX: Dp = 0.dp,
    startScale: Float = 0.97f,
    durationMs: Int = 250,
    easing: Easing = OneUiMotion.MorphOpenEasing,
    fadeFraction: Float = 1f,
    startAlpha: Float = 0f
): Modifier = composed {
    val shouldAnimate = remember(state, key) {
        state.claimEntrance(
            key = key,
            index = index,
            maxAnimatedIndex = maxAnimatedIndex,
            nowUptimeMs = SystemClock.uptimeMillis()
        )
    }
    if (!shouldAnimate) return@composed this

    val progress = remember(state, key) { Animatable(0f) }
    val density = LocalDensity.current
    val slideYPx = with(density) { slideY.toPx() }
    val slideXPx = with(density) { slideX.toPx() }

    LaunchedEffect(state, key) {
        // Anchor stagger to the first rendered frame so initial compose/layout stalls never collapse waves 0..2.
        withFrameNanos { }
        val delayMs = LuminaStaggerMath.computeDelayMs(
            index = index,
            stepMs = stepMs,
            maxSteps = maxSteps,
            initialDelayMs = initialDelayMs
        )
        if (delayMs > 0L) delay(delayMs)
        progress.animateTo(
            targetValue = 1f,
            animationSpec = tween(durationMillis = durationMs, easing = easing)
        )
    }

    this.graphicsLayer {
        val p = progress.value.coerceIn(0f, 1f)
        val inv = 1f - p
        alpha = LuminaStaggerMath.computeRevealAlpha(
            progress = p,
            fadeFraction = fadeFraction,
            startAlpha = startAlpha
        )
        translationY = slideYPx * inv
        translationX = slideXPx * inv
        val s = startScale + (1f - startScale) * p
        scaleX = s
        scaleY = s
    }
}
