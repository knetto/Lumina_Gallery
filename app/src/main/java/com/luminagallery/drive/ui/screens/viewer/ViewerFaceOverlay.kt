package com.luminagallery.drive.ui.screens.viewer

import androidx.activity.compose.BackHandler
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.AnimationSpec
import androidx.compose.animation.core.AnimationVector3D
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.TwoWayConverter
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.awaitTouchSlopOrCancellation
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.drag
import androidx.compose.foundation.gestures.snapping.rememberSnapFlingBehavior
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.OpenInNew
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Block
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.CropFree
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.MotionPhotosOn
import androidx.compose.material.icons.rounded.Person
import androidx.compose.material.icons.rounded.Pets
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Remove
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.TextFields
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.Paint
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChange
import androidx.compose.ui.input.pointer.positionChanged
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil3.compose.AsyncImage
import com.luminagallery.drive.LocalGalleryImageLoader
import com.luminagallery.drive.data.local.entity.DetectedFaceEntity
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.InteractiveFaceCandidateMatch
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.SubjectPixelMask
import com.luminagallery.drive.data.repository.ai.TargetedFaceScanResult
import com.luminagallery.drive.ui.components.OneUiMotion
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.launch
import java.io.File
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

@Immutable
data class OverlayFaceItem(
    val faceId: String,
    val personId: String?,
    val displayName: String,
    val isNamed: Boolean,
    val isPet: Boolean,
    val entityKind: String,
    val cropPath: String?,
    val normalizedBox: PersonMemoryEngine.FaceBox
) {
    /**
     * Only legacy whole-photo manual tags (`[0,0,1,1]` or `_manual_` full-frame tags) render as
     * bottom chips; real close-up pets & close-up portraits always keep their on-photo mask outline!
     */
    val isFullFrameManualTag: Boolean
        get() = (!isPet && normalizedBox.isLegacyWholePhotoPlaceholder) ||
            (faceId.contains("_manual") && normalizedBox.width >= 0.85f && normalizedBox.height >= 0.85f)
}

@Stable
internal class PhotoZoomTransformState {
    data class Transform(val scale: Float = 1f, val offset: Offset = Offset.Zero)

    private val animation = Animatable(
        Transform(),
        TwoWayConverter(
            convertToVector = { AnimationVector3D(it.scale, it.offset.x, it.offset.y) },
            convertFromVector = { Transform(it.v1, Offset(it.v2, it.v3)) }
        )
    )
    val value: Transform get() = animation.value

    suspend fun snapTo(transform: Transform) {
        animation.snapTo(transform)
    }

    suspend fun animateTo(
        transform: Transform = Transform(),
        spec: AnimationSpec<Transform> = spring(visibilityThreshold = Transform(0.001f, Offset(0.5f, 0.5f)))
    ) {
        animation.animateTo(transform, spec)
    }
}

/**
 * Pure-Kotlin coordinate mapping, hit-testing, zoom sync, and safe label positioning math for the
 * interactive Viewer Face & Pet highlight overlay (100% JVM unit-testable).
 */
internal object FaceOverlayGeometry {

    fun transformImageRectForZoom(
        baseImageRect: Rect,
        viewportWidth: Float,
        viewportHeight: Float,
        scale: Float,
        offsetX: Float,
        offsetY: Float
    ): Rect {
        if (kotlin.math.abs(scale - 1f) < 1e-4f && kotlin.math.abs(offsetX) < 1e-2f && kotlin.math.abs(offsetY) < 1e-2f) {
            return baseImageRect
        }
        val cx = viewportWidth * 0.5f
        val cy = viewportHeight * 0.5f
        return Rect(
            left = cx + (baseImageRect.left - cx) * scale + offsetX,
            top = cy + (baseImageRect.top - cy) * scale + offsetY,
            right = cx + (baseImageRect.right - cx) * scale + offsetX,
            bottom = cy + (baseImageRect.bottom - cy) * scale + offsetY
        )
    }

    fun clampZoomOffset(
        baseImageRect: Rect,
        viewportWidth: Float,
        viewportHeight: Float,
        scale: Float,
        x: Float,
        y: Float
    ): Offset {
        val contentW = if (baseImageRect.width > 1f) baseImageRect.width else viewportWidth
        val contentH = if (baseImageRect.height > 1f) baseImageRect.height else viewportHeight
        val maxX = ((contentW * scale - viewportWidth) / 2f).coerceAtLeast(0f)
        val maxY = ((contentH * scale - viewportHeight) / 2f).coerceAtLeast(0f)
        return Offset(x.coerceIn(-maxX, maxX), y.coerceIn(-maxY, maxY))
    }

    /**
     * Returns the item index in a horizontally scrollable strip whose center is closest to the
     * midpoint of `[viewportStart, viewportEnd]`. [visibleItems] contains `(index, offset, size)`.
     */
    fun findCenteredStripIndex(
        visibleItems: List<Triple<Int, Int, Int>>,
        viewportStart: Int,
        viewportEnd: Int
    ): Int? {
        if (visibleItems.isEmpty()) return null
        val mid = (viewportStart + viewportEnd) * 0.5f
        var bestIdx: Int? = null
        var bestDist = Float.MAX_VALUE
        for ((index, offset, size) in visibleItems) {
            val dist = kotlin.math.abs((offset + size * 0.5f) - mid)
            if (dist < bestDist) {
                bestDist = dist
                bestIdx = index
            }
        }
        return bestIdx
    }

    fun mapNormalizedBoxToScreen(
        box: PersonMemoryEngine.FaceBox,
        imageRect: Rect
    ): Rect {
        val left = imageRect.left + box.left.coerceIn(0f, 1f) * imageRect.width
        val top = imageRect.top + box.top.coerceIn(0f, 1f) * imageRect.height
        val right = imageRect.left + box.right.coerceIn(0f, 1f) * imageRect.width
        val bottom = imageRect.top + box.bottom.coerceIn(0f, 1f) * imageRect.height
        return Rect(
            left = minOf(left, right),
            top = minOf(top, bottom),
            right = maxOf(left, right),
            bottom = maxOf(top, bottom)
        )
    }

    /**
     * Converts a screen tap inside [imageRect] to normalized `[0..1]` photo coordinates,
     * returning `null` if the user tapped outside the photo (e.g. in black letterbox bars).
     */
    fun mapScreenTapToNormalized(
        tap: Offset,
        imageRect: Rect
    ): Offset? {
        if (imageRect.width <= 1f || imageRect.height <= 1f) return null
        if (tap.x < imageRect.left || tap.x > imageRect.right ||
            tap.y < imageRect.top || tap.y > imageRect.bottom
        ) {
            return null
        }
        return Offset(
            x = ((tap.x - imageRect.left) / imageRect.width).coerceIn(0f, 1f),
            y = ((tap.y - imageRect.top) / imageRect.height).coerceIn(0f, 1f)
        )
    }

    /**
     * Hit-tests localized face/pet regions with generous [touchPaddingPx], using exact contour
     * bounds when available (so stale oversized pet boxes never hijack taps on nearby people or
     * empty background!) and preferring exact-interior hits over padded hits, breaking ties by
     * smallest area.
     */
    fun hitTestFaceBox(
        tap: Offset,
        items: List<OverlayFaceItem>,
        imageRect: Rect,
        touchPaddingPx: Float,
        faceContoursByFaceId: Map<String, List<FaceClusteringEngine.Point2D>> = emptyMap(),
        preferNearestCenter: Boolean = false
    ): OverlayFaceItem? {
        var best: OverlayFaceItem? = null
        var bestExactInterior = false
        var bestArea = Float.MAX_VALUE
        var bestDistance = Float.MAX_VALUE
        for (item in items) {
            if (item.isFullFrameManualTag) continue
            val contourPts = faceContoursByFaceId[item.faceId]?.takeIf { it.size >= 12 }
            val contourRect = contourPts?.let { pts ->
                val screenPts = mapNormalizedContourToScreen(pts, imageRect)
                if (screenPts.isNotEmpty()) {
                    Rect(
                        left = screenPts.minOf { it.x },
                        top = screenPts.minOf { it.y },
                        right = screenPts.maxOf { it.x },
                        bottom = screenPts.maxOf { it.y }
                    )
                } else null
            }
            val r = contourRect ?: mapNormalizedBoxToScreen(item.normalizedBox, imageRect)
            val isSidewaysHumanFallback = !item.isPet && contourRect == null && r.width > r.height * 1.10f
            val foreheadPad = if (!preferNearestCenter && !item.isPet && contourRect == null && !isSidewaysHumanFallback) r.height * 0.22f else 0f
            val inExactInterior = tap.x >= r.left &&
                tap.x <= r.right &&
                tap.y >= (r.top - foreheadPad) &&
                tap.y <= r.bottom
            val inPadded = inExactInterior || (
                tap.x >= r.left - touchPaddingPx &&
                    tap.x <= r.right + touchPaddingPx &&
                    tap.y >= r.top - touchPaddingPx - foreheadPad &&
                    tap.y <= r.bottom + touchPaddingPx
                )
            if (inPadded) {
                val area = (r.width * r.height).coerceAtLeast(1f)
                val distance = (tap - r.center).getDistanceSquared()
                val isBetter = when {
                    best == null -> true
                    inExactInterior && !bestExactInterior -> true
                    !inExactInterior && bestExactInterior -> false
                    preferNearestCenter && distance != bestDistance -> distance < bestDistance
                    else -> area < bestArea
                }
                if (isBetter) {
                    bestExactInterior = inExactInterior
                    bestArea = area
                    bestDistance = distance
                    best = item
                }
            }
        }
        return best
    }

    /**
     * Resolves which face(s) receive the hero **Samsung Blue shimmer + blue tag** highlight:
     *  - If a specific face is focused/scanning (`activeFaceId` / `scanningFaceId`), highlight it.
     *  - Else if viewing from a Person's album (`activePersonIds`), highlight that person's face(s).
     *  - Else highlight the single most prominent foreground subject (preferring named subjects,
     *    then largest centered visual prominence) so the main person stands out cleanly in blue
     *    while secondary people stay subtle frosted white/dark glass.
     */
    fun resolveMainFaceIds(
        faces: List<OverlayFaceItem>,
        activePersonIds: Set<String> = emptySet(),
        activeFaceId: String? = null,
        scanningFaceId: String? = null
    ): Set<String> {
        val localized = faces.filterNot { it.isFullFrameManualTag }
        if (localized.isEmpty()) return emptySet()

        val explicit = buildSet {
            if (activeFaceId != null) add(activeFaceId)
            if (scanningFaceId != null) add(scanningFaceId)
            if (activePersonIds.isNotEmpty()) {
                for (f in localized) {
                    if (f.personId != null && f.personId in activePersonIds) add(f.faceId)
                }
            }
        }
        if (explicit.isNotEmpty()) return explicit

        if (localized.size == 1) return setOf(localized[0].faceId)

        val named = localized.filter { it.isNamed }
        val pool = if (named.isNotEmpty()) named else localized
        val main = pool.maxByOrNull { item ->
            val centerBias = 1f - kotlin.math.abs(item.normalizedBox.centerX - 0.5f) * 0.35f
            item.normalizedBox.area * centerBias
        }
        return if (main != null) setOf(main.faceId) else emptySet()
    }

    data class TagConnector(
        val faceAnchor: Offset,
        val pillAnchor: Offset,
        val controlPoint: Offset
    )

    /**
     * Computes a crisp callout connector linking [faceRect] cleanly to its floating [pillRect] so
     * users can instantly tell which name tag belongs to which face even in tight group photos.
     */
    fun computeTagConnector(
        faceRect: Rect,
        pillRect: Rect
    ): TagConnector {
        val fw = faceRect.width.coerceAtLeast(1f)
        val fh = faceRect.height.coerceAtLeast(1f)
        val pillCornerInset = (pillRect.height * 0.45f).coerceAtMost(pillRect.width * 0.35f)
        val pillMinX = (pillRect.left + pillCornerInset).coerceAtMost(pillRect.center.x)
        val pillMaxX = (pillRect.right - pillCornerInset).coerceAtLeast(pillRect.center.x)
        val faceMinX = faceRect.left + fw * 0.24f
        val faceMaxX = faceRect.right - fw * 0.24f

        val isBelow = pillRect.top >= faceRect.bottom - fh * 0.15f
        val isAbove = pillRect.bottom <= faceRect.top + fh * 0.15f

        val faceAnchor: Offset
        val pillAnchor: Offset
        val controlPoint: Offset
        when {
            isBelow -> {
                val fx = pillRect.center.x.coerceIn(faceMinX, faceMaxX)
                faceAnchor = Offset(fx, faceRect.bottom)
                val px = fx.coerceIn(pillMinX, pillMaxX)
                pillAnchor = Offset(px, pillRect.top)
                controlPoint = Offset(fx, (faceAnchor.y + pillAnchor.y) * 0.5f)
            }
            isAbove -> {
                val fx = pillRect.center.x.coerceIn(faceMinX, faceMaxX)
                faceAnchor = Offset(fx, faceRect.top)
                val px = fx.coerceIn(pillMinX, pillMaxX)
                pillAnchor = Offset(px, pillRect.bottom)
                controlPoint = Offset(fx, (faceAnchor.y + pillAnchor.y) * 0.5f)
            }
            else -> {
                val pillRightOfFace = pillRect.center.x >= faceRect.center.x
                val fy = pillRect.center.y.coerceIn(faceRect.top + fh * 0.2f, faceRect.bottom - fh * 0.2f)
                faceAnchor = Offset(if (pillRightOfFace) faceRect.right else faceRect.left, fy)
                pillAnchor = Offset(
                    if (pillRightOfFace) pillRect.left else pillRect.right,
                    fy.coerceIn(pillRect.top + pillRect.height * 0.25f, pillRect.bottom - pillRect.height * 0.25f)
                )
                controlPoint = Offset((faceAnchor.x + pillAnchor.x) * 0.5f, fy)
            }
        }
        return TagConnector(
            faceAnchor = faceAnchor,
            pillAnchor = pillAnchor,
            controlPoint = controlPoint
        )
    }

    data class PillLayoutRequest(
        val faceId: String,
        val faceRect: Rect,
        val pillWidthPx: Float,
        val pillHeightPx: Float,
        val priority: Int = 0
    )

    /**
     * Computes collision-free screen anchors for all floating name pills on a photo (especially
     * tightly packed group shots like 3-5 side-by-side friends):
     *  - Higher-priority pills (active selection, then named subjects) keep the spot closest to
     *    their own face/animal.
     *  - Colliding pills cleanly flip above their face, nudge sideways, or stack with breathing
     *    clearance while staying strictly inside viewport safe bounds.
     */
    fun layoutNamePillAnchors(
        requests: List<PillLayoutRequest>,
        viewportWidth: Float,
        viewportHeight: Float,
        gapPx: Float,
        topSafePx: Float,
        bottomSafePx: Float,
        sideMarginPx: Float = 16f,
        pillSpacingPx: Float = 8f
    ): Map<String, Offset> {
        if (requests.isEmpty()) return emptyMap()
        if (requests.size == 1) {
            val req = requests[0]
            return mapOf(
                req.faceId to computeNamePillAnchor(
                    faceRect = req.faceRect,
                    pillWidthPx = req.pillWidthPx,
                    pillHeightPx = req.pillHeightPx,
                    viewportWidth = viewportWidth,
                    viewportHeight = viewportHeight,
                    gapPx = gapPx,
                    topSafePx = topSafePx,
                    bottomSafePx = bottomSafePx,
                    sideMarginPx = sideMarginPx
                )
            )
        }

        val ordered = requests.sortedWith(
            compareByDescending<PillLayoutRequest> { it.priority }
                .thenBy { it.faceRect.center.x }
                .thenBy { it.faceRect.top }
        )
        val allFaceRects = requests.map { it.faceId to it.faceRect }
        val placed = ArrayList<Rect>(requests.size)
        val result = LinkedHashMap<String, Offset>(requests.size)

        fun overlapArea(a: Rect, b: Rect, pad: Float = 0f): Float {
            val l = maxOf(a.left - pad, b.left)
            val t = maxOf(a.top - pad, b.top)
            val r = minOf(a.right + pad, b.right)
            val bt = minOf(a.bottom + pad, b.bottom)
            return if (r > l && bt > t) (r - l) * (bt - t) else 0f
        }

        for (req in ordered) {
            val maxX = (viewportWidth - req.pillWidthPx - sideMarginPx).coerceAtLeast(sideMarginPx)
            val maxAllowedY = (viewportHeight - bottomSafePx - req.pillHeightPx).coerceAtLeast(topSafePx)
            val centerX = (req.faceRect.center.x - req.pillWidthPx * 0.5f).coerceIn(sideMarginPx, maxX)
            val belowY = (req.faceRect.bottom + gapPx).coerceIn(topSafePx, maxAllowedY)
            val aboveY = (req.faceRect.top - gapPx - req.pillHeightPx).coerceIn(topSafePx, maxAllowedY)
            val naturalAnchor = computeNamePillAnchor(
                faceRect = req.faceRect,
                pillWidthPx = req.pillWidthPx,
                pillHeightPx = req.pillHeightPx,
                viewportWidth = viewportWidth,
                viewportHeight = viewportHeight,
                gapPx = gapPx,
                topSafePx = topSafePx,
                bottomSafePx = bottomSafePx,
                sideMarginPx = sideMarginPx
            )

            val candidates = ArrayList<Offset>(18)
            fun addCand(x: Float, y: Float) {
                val cx = x.coerceIn(sideMarginPx, maxX)
                val cy = y.coerceIn(topSafePx, maxAllowedY)
                if (candidates.none { kotlin.math.abs(it.x - cx) < 2f && kotlin.math.abs(it.y - cy) < 2f }) {
                    candidates.add(Offset(cx, cy))
                }
            }

            // 1. Primary spots: directly below, directly above
            addCand(naturalAnchor.x, naturalAnchor.y)
            addCand(centerX, belowY)
            addCand(centerX, aboveY)

            // 2. Staggered horizontal nudges below & above
            val stepX = (req.pillWidthPx * 0.58f).coerceAtLeast(48f)
            val stepY = req.pillHeightPx + pillSpacingPx
            for (mult in floatArrayOf(1f, -1f, 1.85f, -1.85f)) {
                addCand(centerX + stepX * mult, belowY)
                addCand(centerX + stepX * mult, aboveY)
            }

            // 3. Vertical stacking slots below/above any already-placed colliding pill
            addCand(centerX, belowY + stepY)
            addCand(centerX, aboveY - stepY)
            for (existing in placed) {
                if (kotlin.math.abs(existing.center.x - (centerX + req.pillWidthPx * 0.5f)) < (existing.width + req.pillWidthPx) * 0.75f) {
                    addCand(centerX, existing.bottom + pillSpacingPx)
                    addCand(centerX, existing.top - pillSpacingPx - req.pillHeightPx)
                }
            }

            var bestAnchor = naturalAnchor
            var bestCost = Float.POSITIVE_INFINITY
            for (cand in candidates) {
                val candRect = Rect(cand.x, cand.y, cand.x + req.pillWidthPx, cand.y + req.pillHeightPx)
                var pillOverlap = 0f
                for (existing in placed) {
                    pillOverlap += overlapArea(candRect, existing, pad = pillSpacingPx * 0.5f)
                }
                var faceCoverOverlap = 0f
                for ((otherId, fRect) in allFaceRects) {
                    val weight = if (otherId == req.faceId) 0.45f else 0.70f
                    faceCoverOverlap += overlapArea(candRect, fRect) * weight
                }
                val dx = cand.x - naturalAnchor.x
                val dy = cand.y - naturalAnchor.y
                val distCost = kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat() * 0.35f
                // Heavily penalize pill-on-pill collisions so zero pills ever cover each other when room exists
                val cost = pillOverlap * 40f + faceCoverOverlap * 1.6f + distCost
                if (cost < bestCost) {
                    bestCost = cost
                    bestAnchor = cand
                }
            }

            placed.add(Rect(bestAnchor.x, bestAnchor.y, bestAnchor.x + req.pillWidthPx, bestAnchor.y + req.pillHeightPx))
            result[req.faceId] = bestAnchor
        }
        return result
    }

    /**
     * Computes the top-left screen anchor for a floating frosted name pill directly beneath
     * [faceRect] (or flipped cleanly above if near the bottom safe zone), clamped within the viewport.
     */
    fun computeNamePillAnchor(
        faceRect: Rect,
        pillWidthPx: Float,
        pillHeightPx: Float,
        viewportWidth: Float,
        viewportHeight: Float,
        gapPx: Float,
        topSafePx: Float,
        bottomSafePx: Float,
        sideMarginPx: Float = 16f
    ): Offset {
        val maxX = (viewportWidth - pillWidthPx - sideMarginPx).coerceAtLeast(sideMarginPx)
        val x = (faceRect.center.x - pillWidthPx * 0.5f).coerceIn(sideMarginPx, maxX)
        val preferredBelowY = faceRect.bottom + gapPx
        val maxAllowedY = (viewportHeight - bottomSafePx - pillHeightPx).coerceAtLeast(topSafePx)
        val y = if (preferredBelowY <= maxAllowedY) {
            preferredBelowY
        } else {
            (faceRect.top - gapPx - pillHeightPx).coerceIn(topSafePx, maxAllowedY)
        }
        return Offset(x, y)
    }

    enum class BoxDragHandle { MOVE, TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT }

    /**
     * Classifies which corner handle (or interior move zone) a touch [point] hits on [boxRect]
     * during on-photo Adjust Box mode.
     */
    fun hitTestAdjustHandle(
        point: Offset,
        boxRect: Rect,
        handleRadiusPx: Float
    ): BoxDragHandle {
        val corners = listOf(
            BoxDragHandle.TOP_LEFT to Offset(boxRect.left, boxRect.top),
            BoxDragHandle.TOP_RIGHT to Offset(boxRect.right, boxRect.top),
            BoxDragHandle.BOTTOM_LEFT to Offset(boxRect.left, boxRect.bottom),
            BoxDragHandle.BOTTOM_RIGHT to Offset(boxRect.right, boxRect.bottom)
        )
        var best: BoxDragHandle? = null
        var bestDist = handleRadiusPx
        for ((handle, corner) in corners) {
            val d = kotlin.math.hypot((point.x - corner.x).toDouble(), (point.y - corner.y).toDouble()).toFloat()
            if (d <= bestDist) {
                bestDist = d
                best = handle
            }
        }
        return best ?: BoxDragHandle.MOVE
    }

    /**
     * Applies a screen-pixel drag delta to a normalized `[0..1]` face box while strictly preserving
     * minimum (`0.035f`) and maximum (`0.88f`) dimensions and keeping the box inside `[0..1]`.
     */
    fun applyBoxDragDelta(
        box: PersonMemoryEngine.FaceBox,
        handle: BoxDragHandle,
        deltaScreen: Offset,
        imageRect: Rect,
        minSpan: Float = 0.035f,
        maxSpan: Float = 0.88f
    ): PersonMemoryEngine.FaceBox {
        if (imageRect.width <= 1f || imageRect.height <= 1f) return box
        val dx = deltaScreen.x / imageRect.width
        val dy = deltaScreen.y / imageRect.height
        return when (handle) {
            BoxDragHandle.MOVE -> {
                val w = box.width.coerceIn(minSpan, maxSpan)
                val h = box.height.coerceIn(minSpan, maxSpan)
                val nl = (box.left + dx).coerceIn(0f, (1f - w).coerceAtLeast(0f))
                val nt = (box.top + dy).coerceIn(0f, (1f - h).coerceAtLeast(0f))
                PersonMemoryEngine.FaceBox(nl, nt, (nl + w).coerceAtMost(1f), (nt + h).coerceAtMost(1f))
            }
            BoxDragHandle.TOP_LEFT -> {
                val nl = (box.left + dx).coerceIn((box.right - maxSpan).coerceAtLeast(0f), (box.right - minSpan).coerceAtLeast(0f))
                val nt = (box.top + dy).coerceIn((box.bottom - maxSpan).coerceAtLeast(0f), (box.bottom - minSpan).coerceAtLeast(0f))
                PersonMemoryEngine.FaceBox(nl, nt, box.right, box.bottom)
            }
            BoxDragHandle.TOP_RIGHT -> {
                val nr = (box.right + dx).coerceIn((box.left + minSpan).coerceAtMost(1f), (box.left + maxSpan).coerceAtMost(1f))
                val nt = (box.top + dy).coerceIn((box.bottom - maxSpan).coerceAtLeast(0f), (box.bottom - minSpan).coerceAtLeast(0f))
                PersonMemoryEngine.FaceBox(box.left, nt, nr, box.bottom)
            }
            BoxDragHandle.BOTTOM_LEFT -> {
                val nl = (box.left + dx).coerceIn((box.right - maxSpan).coerceAtLeast(0f), (box.right - minSpan).coerceAtLeast(0f))
                val nb = (box.bottom + dy).coerceIn((box.top + minSpan).coerceAtMost(1f), (box.top + maxSpan).coerceAtMost(1f))
                PersonMemoryEngine.FaceBox(nl, box.top, box.right, nb)
            }
            BoxDragHandle.BOTTOM_RIGHT -> {
                val nr = (box.right + dx).coerceIn((box.left + minSpan).coerceAtMost(1f), (box.left + maxSpan).coerceAtMost(1f))
                val nb = (box.bottom + dy).coerceIn((box.top + minSpan).coerceAtMost(1f), (box.top + maxSpan).coerceAtMost(1f))
                PersonMemoryEngine.FaceBox(box.left, box.top, nr, nb)
            }
        }
    }

    /** Scales a normalized face box uniformly around its center for quick `-` / `+` fine tuning. */
    fun scaleBoxCentered(
        box: PersonMemoryEngine.FaceBox,
        factor: Float,
        minSpan: Float = 0.035f,
        maxSpan: Float = 0.88f
    ): PersonMemoryEngine.FaceBox {
        val nw = (box.width * factor).coerceIn(minSpan, maxSpan)
        val nh = (box.height * factor).coerceIn(minSpan, maxSpan)
        val nl = (box.centerX - nw * 0.5f).coerceIn(0f, (1f - nw).coerceAtLeast(0f))
        val nt = (box.centerY - nh * 0.5f).coerceIn(0f, (1f - nh).coerceAtLeast(0f))
        return PersonMemoryEngine.FaceBox(nl, nt, (nl + nw).coerceAtMost(1f), (nt + nh).coerceAtMost(1f))
    }

    /** Returns true if [point] touches the interior or any corner handle of [boxRect]. */
    fun isPointOnBoxOrHandles(
        point: Offset,
        boxRect: Rect,
        handleRadiusPx: Float
    ): Boolean {
        val pad = handleRadiusPx.coerceAtLeast(14f)
        return point.x >= (boxRect.left - pad) &&
            point.x <= (boxRect.right + pad) &&
            point.y >= (boxRect.top - pad) &&
            point.y <= (boxRect.bottom + pad)
    }

    /**
     * Places a visually square normalized `[0..1]` box centered at a screen click [tapScreen]
     * inside [imageRect] (used when the user clicks after tapping `+ Add`).
     */
    fun createBoxCenteredAtTap(
        tapScreen: Offset,
        imageRect: Rect,
        defaultRelShortSide: Float = 0.16f
    ): PersonMemoryEngine.FaceBox? {
        val norm = mapScreenTapToNormalized(tapScreen, imageRect) ?: return null
        val shortPx = minOf(imageRect.width, imageRect.height)
        val sidePx = shortPx * defaultRelShortSide
        val w = (sidePx / imageRect.width).coerceIn(0.06f, 0.42f)
        val h = (sidePx / imageRect.height).coerceIn(0.06f, 0.42f)
        val l = (norm.x - w * 0.5f).coerceIn(0f, (1f - w).coerceAtLeast(0f))
        val t = (norm.y - h * 0.5f).coerceIn(0f, (1f - h).coerceAtLeast(0f))
        return PersonMemoryEngine.FaceBox(l, t, (l + w).coerceAtMost(1f), (t + h).coerceAtMost(1f))
    }

    /**
     * Converts a corner-to-corner screen drag `[startScreen -> endScreen]` inside [imageRect] into
     * a clamped normalized `[0..1]` square/rectangle (used when drawing a box in `+ Add` mode).
     */
    fun createBoxFromDragPoints(
        startScreen: Offset,
        endScreen: Offset,
        imageRect: Rect,
        minSpan: Float = 0.035f,
        maxSpan: Float = 0.88f
    ): PersonMemoryEngine.FaceBox? {
        if (imageRect.width <= 1f || imageRect.height <= 1f) return null
        val sx = ((startScreen.x - imageRect.left) / imageRect.width).coerceIn(0f, 1f)
        val sy = ((startScreen.y - imageRect.top) / imageRect.height).coerceIn(0f, 1f)
        val ex = ((endScreen.x - imageRect.left) / imageRect.width).coerceIn(0f, 1f)
        val ey = ((endScreen.y - imageRect.top) / imageRect.height).coerceIn(0f, 1f)
        val rawL = minOf(sx, ex)
        val rawR = maxOf(sx, ex)
        val rawT = minOf(sy, ey)
        val rawB = maxOf(sy, ey)
        val w = (rawR - rawL).coerceIn(minSpan, maxSpan)
        val h = (rawB - rawT).coerceIn(minSpan, maxSpan)
        val cx = (rawL + rawR) * 0.5f
        val cy = (rawT + rawB) * 0.5f
        val l = (cx - w * 0.5f).coerceIn(0f, (1f - w).coerceAtLeast(0f))
        val t = (cy - h * 0.5f).coerceIn(0f, (1f - h).coerceAtLeast(0f))
        return PersonMemoryEngine.FaceBox(l, t, (l + w).coerceAtMost(1f), (t + h).coerceAtMost(1f))
    }

    /** Maps normalized `[0..1]` ML Kit face contour vertices into screen coordinates inside [imageRect]. */
    fun mapNormalizedContourToScreen(
        points: List<FaceClusteringEngine.Point2D>,
        imageRect: Rect
    ): List<Offset> {
        if (points.isEmpty() || imageRect.width <= 1f || imageRect.height <= 1f) return emptyList()
        return points.map { pt ->
            Offset(
                x = imageRect.left + pt.x.coerceIn(0f, 1f) * imageRect.width,
                y = imageRect.top + pt.y.coerceIn(0f, 1f) * imageRect.height
            )
        }
    }

    /**
     * Generates a smooth organic silhouette polygon inscribed inside [rect] used as an instant
     * frame-0 face mask (and fallback for pets, manual boxes, or extreme side angles):
     *  - Humans: gently domed forehead, full temples/cheekbones, and smoothly tapered jawline/chin.
     *  - Pets: clean organic rounded oval hugging the subject without harsh box corners.
     */
    fun generateAnatomicalFaceSilhouette(
        rect: Rect,
        isPet: Boolean = false,
        sampleCount: Int = 24
    ): List<Offset> {
        val count = sampleCount.coerceAtLeast(12)
        val cx = rect.center.x
        val cy = rect.center.y
        val halfW = rect.width * 0.5f
        val halfH = rect.height * 0.5f
        if (halfW <= 0.5f || halfH <= 0.5f) return emptyList()

        val isSidewaysHuman = !isPet && rect.width > rect.height * 1.10f
        return List(count) { i ->
            val angle = (2.0 * PI * i) / count.toDouble()
            val sinA = sin(angle).toFloat()
            val v = (-cos(angle)).toFloat() // -1 at top forehead/crown -> +1 at bottom chin
            val widthProfile = when {
                isPet -> 0.94f
                isSidewaysHuman -> 1.04f // clean symmetric horizontal ellipse when face is lying sideways (±90°)
                v < 0f -> 0.97f - 0.10f * (v * v) // full rounded forehead dome
                else -> 0.97f - 0.24f * (v * v) // smooth jawline taper toward chin
            }
            // ML Kit / BlazeFace upright boxes start near eyebrows — lift upright human crown over full forehead,
            // but NEVER stretch screen-UP onto a shoulder/ear when the face box is rotated sideways!
            val heightScale = when {
                isPet -> 0.94f
                isSidewaysHuman -> 0.96f
                v < 0f -> 1.18f
                else -> 1.03f
            }
            Offset(
                x = cx + sinA * halfW * widthProfile,
                y = cy + v * halfH * heightScale
            )
        }
    }

    /**
     * Builds a `C¹`-smooth closed Compose [Path] through [points] via midpoint quadratic splines,
     * eliminating sharp polygonal corners and mesh dots for a sleek plain-color mask silhouette.
     */
    fun buildSmoothClosedMaskPath(points: List<Offset>): Path {
        val path = Path()
        val n = points.size
        if (n < 3) return path
        val last = points[n - 1]
        val first = points[0]
        path.moveTo((last.x + first.x) * 0.5f, (last.y + first.y) * 0.5f)
        for (i in 0 until n) {
            val cur = points[i]
            val next = points[(i + 1) % n]
            val midX = (cur.x + next.x) * 0.5f
            val midY = (cur.y + next.y) * 0.5f
            path.quadraticTo(cur.x, cur.y, midX, midY)
        }
        path.close()
        return path
    }

    /** Builds the final screen-space mask [Path] using exact ML Kit contour points when available. */
    fun buildFaceMaskPath(
        faceRect: Rect,
        contourScreenPoints: List<Offset>? = null,
        isPet: Boolean = false
    ): Path {
        // A pet box without a segmentation mask only establishes location. Mark
        // the corners without filling the owner's hands or the surrounding scene.
        if (isPet && (contourScreenPoints?.size ?: 0) < 12) {
            val length = minOf(faceRect.width, faceRect.height) * 0.18f
            return Path().apply {
                for (x in listOf(faceRect.left, faceRect.right)) {
                    for (y in listOf(faceRect.top, faceRect.bottom)) {
                        moveTo(x, y)
                        lineTo(if (x == faceRect.left) x + length else x - length, y)
                        moveTo(x, y)
                        lineTo(x, if (y == faceRect.top) y + length else y - length)
                    }
                }
            }
        }
        val pts = if (!contourScreenPoints.isNullOrEmpty() && contourScreenPoints.size >= 12) {
            contourScreenPoints
        } else {
            generateAnatomicalFaceSilhouette(faceRect, isPet = isPet)
        }
        return buildSmoothClosedMaskPath(pts)
    }

    /** Geometry parameters for rounded pro-camera autofocus corner brackets (`⌜ ⌝ ⌞ ⌟`). */
    data class FocusBracketSpec(
        val rect: Rect,
        val armLengthPx: Float,
        val cornerRadiusPx: Float
    )

    /**
     * Gently expands a tight face/pet box into a balanced viewfinder frame so rounded corner
     * brackets hug the forehead, cheeks, and chin cleanly (like a camera AF reticle) without
     * clipping off the image edge or spilling into adjacent faces in crowded group shots.
     */
    fun expandFocusBracketRect(
        faceRect: Rect,
        bounds: Rect? = null,
        isPet: Boolean = false
    ): Rect {
        val w = faceRect.width
        val h = faceRect.height
        if (w <= 1f || h <= 1f) return faceRect
        val padX = if (isPet) w * 0.025f else w * 0.055f
        val padTop = if (isPet) h * 0.025f else h * 0.105f
        val padBottom = if (isPet) h * 0.025f else h * 0.045f
        var l = faceRect.left - padX
        var t = faceRect.top - padTop
        var r = faceRect.right + padX
        var b = faceRect.bottom + padBottom
        if (bounds != null && bounds.width > 2f && bounds.height > 2f) {
            l = l.coerceIn(bounds.left, bounds.right - 2f)
            r = r.coerceIn(l + 2f, bounds.right)
            t = t.coerceIn(bounds.top, bounds.bottom - 2f)
            b = b.coerceIn(t + 2f, bounds.bottom)
        }
        return Rect(l, t, r, b)
    }

    /**
     * Computes balanced arm lengths and smooth elbow corner radii for viewfinder corner brackets,
     * guaranteeing opposing corners always leave an open breathing gap along every side — from
     * tiny 20px preview faces up to giant close-up selfies.
     */
    fun computeFocusBracketSpec(
        rect: Rect,
        minArmPx: Float,
        maxArmPx: Float,
        minRadiusPx: Float,
        maxRadiusPx: Float
    ): FocusBracketSpec {
        val shortSide = minOf(rect.width, rect.height).coerceAtLeast(1f)
        val maxNonOverlappingArm = shortSide * 0.34f
        val desiredArm = (shortSide * 0.24f).coerceIn(minArmPx, maxArmPx)
        val armLen = desiredArm.coerceAtMost(maxNonOverlappingArm)
        val cornerR = (armLen * 0.42f)
            .coerceIn(minRadiusPx.coerceAtMost(armLen * 0.65f), maxRadiusPx)
            .coerceAtMost(armLen * 0.65f)
        return FocusBracketSpec(
            rect = rect,
            armLengthPx = armLen,
            cornerRadiusPx = cornerR
        )
    }

    /** Builds a single Compose [Path] containing all four smooth rounded corner arcs (`⌜ ⌝ ⌞ ⌟`). */
    fun buildFocusBracketPath(spec: FocusBracketSpec): Path {
        val r = spec.rect
        val arm = spec.armLengthPx
        val cr = spec.cornerRadiusPx
        return Path().apply {
            // Top-Left ⌜
            moveTo(r.left, r.top + arm)
            lineTo(r.left, r.top + cr)
            quadraticTo(r.left, r.top, r.left + cr, r.top)
            lineTo(r.left + arm, r.top)
            // Top-Right ⌝
            moveTo(r.right - arm, r.top)
            lineTo(r.right - cr, r.top)
            quadraticTo(r.right, r.top, r.right, r.top + cr)
            lineTo(r.right, r.top + arm)
            // Bottom-Right ⌟
            moveTo(r.right, r.bottom - arm)
            lineTo(r.right, r.bottom - cr)
            quadraticTo(r.right, r.bottom, r.right - cr, r.bottom)
            lineTo(r.right - arm, r.bottom)
            // Bottom-Left ⌞
            moveTo(r.left + arm, r.bottom)
            lineTo(r.left + cr, r.bottom)
            quadraticTo(r.left, r.bottom, r.left, r.bottom - cr)
            lineTo(r.left, r.bottom - arm)
        }
    }
}

/**
 * Draws flagship pro-camera autofocus corner brackets (`⌜ ⌝ ⌞ ⌟`) around a detected face or pet:
 *  - Zero translucent fog or paint over the person's eyes, skin, or hair.
 *  - Soft dark contrast casing so the corners stay razor-sharp over bright skies, backlit windows,
 *    and dim indoor scenes alike.
 *  - Vivid electric-blue luminous sheen with a subtle diagonal specular glint (and soft outer glow)
 *    for the active/tapped subject; crisp frosted white corners for secondary faces.
 *  - Solid white corners with a darker casing for the selected face in the group strip.
 */
internal fun DrawScope.drawCameraFocusBrackets(
    rect: Rect,
    isAccent: Boolean,
    isPet: Boolean = false,
    isScanning: Boolean = false,
    shimmerPhase: Float = 0.5f,
    pulsePhase: Float = 0.5f,
    bounds: Rect? = null,
    expandRect: Boolean = true,
    neutralSelection: Boolean = false
) {
    if (rect.width < 4f || rect.height < 4f) return
    val baseRect = if (expandRect) {
        FaceOverlayGeometry.expandFocusBracketRect(rect, bounds = bounds, isPet = isPet)
    } else {
        rect
    }
    val finalRect = if (isScanning) {
        val maxInsetPx = minOf(baseRect.width, baseRect.height) * 0.18f
        val breathePx = (-1.2f + 2.8f * pulsePhase).dp.toPx().coerceAtLeast(-maxInsetPx)
        Rect(
            left = baseRect.left - breathePx,
            top = baseRect.top - breathePx,
            right = baseRect.right + breathePx,
            bottom = baseRect.bottom + breathePx
        )
    } else {
        baseRect
    }

    val spec = FaceOverlayGeometry.computeFocusBracketSpec(
        rect = finalRect,
        minArmPx = 7.dp.toPx(),
        maxArmPx = 26.dp.toPx(),
        minRadiusPx = 3.dp.toPx(),
        maxRadiusPx = 11.dp.toPx()
    )
    val path = FaceOverlayGeometry.buildFocusBracketPath(spec)

    val shortSideDp = minOf(finalRect.width, finalRect.height) / density
    val strokePx = when {
        isAccent || neutralSelection -> (if (shortSideDp < 54f) 1.95f else 2.4f).dp.toPx()
        else -> (if (shortSideDp < 54f) 1.45f else 1.8f).dp.toPx()
    }
    val casingPx = strokePx + (if (isAccent || neutralSelection) 2.2f else 1.8f).dp.toPx()
    val strokeStyle = Stroke(width = strokePx, cap = StrokeCap.Round, join = StrokeJoin.Round)

    // 1. Subtle dark contrast shadow casing for 100% crispness over bright windows/sunlight
    // Keep the album accent visible around the white selection when both refer to the same face.
    if (neutralSelection && isAccent) {
        drawPath(
            path = path,
            color = Color(0xFF3A92FF),
            style = Stroke(width = casingPx + 2.8.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
        )
    }
    drawPath(
        path = path,
        color = Color.Black.copy(alpha = if (neutralSelection) 0.75f else if (isAccent) 0.44f else 0.36f),
        style = Stroke(width = casingPx, cap = StrokeCap.Round, join = StrokeJoin.Round)
    )
    if (neutralSelection) {
        drawPath(path = path, color = Color.White, style = strokeStyle)
        return
    }

    // 2. Soft luminous outer bloom for active/selected focus lock
    if (isAccent || isScanning) {
        val bloomColor = if (isScanning) Color(0xFF56CCF2) else Color(0xFF3A92FF)
        val bloomAlpha = if (isScanning) 0.24f + 0.16f * pulsePhase else 0.26f
        drawPath(
            path = path,
            color = bloomColor.copy(alpha = bloomAlpha),
            style = Stroke(width = strokePx + 4.4.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
        )
    }

    // 3. Crisp diagonal traveling specular sheen along the 4 corner brackets
    val w = finalRect.width.coerceAtLeast(1f)
    val h = finalRect.height.coerceAtLeast(1f)
    val sweep = shimmerPhase * 2.2f - 0.6f
    val startOff = Offset(finalRect.left + (sweep - 0.55f) * w, finalRect.top + (sweep - 0.55f) * h)
    val endOff = Offset(finalRect.left + (sweep + 0.55f) * w, finalRect.top + (sweep + 0.55f) * h)

    val mainBrush = when {
        isScanning -> {
            val a = (0.76f + 0.24f * pulsePhase).coerceIn(0f, 1f)
            Brush.linearGradient(
                colorStops = arrayOf(
                    0.00f to Color(0xFF2B8AFF).copy(alpha = a * 0.85f),
                    0.50f to Color(0xFFE8FAFF).copy(alpha = a),
                    1.00f to Color(0xFF56CCF2).copy(alpha = a * 0.85f)
                ),
                start = startOff,
                end = endOff
            )
        }
        isAccent -> Brush.linearGradient(
            colorStops = arrayOf(
                0.00f to Color(0xFF2575FF).copy(alpha = 0.92f),
                0.32f to Color(0xFF5AB2FF).copy(alpha = 0.97f),
                0.50f to Color(0xFFF2FAFF),
                0.68f to Color(0xFF84CCFF).copy(alpha = 0.97f),
                1.00f to Color(0xFF2575FF).copy(alpha = 0.92f)
            ),
            start = startOff,
            end = endOff
        )
        isPet -> Brush.linearGradient(
            colorStops = arrayOf(
                0.00f to Color(0xFFE6A93B).copy(alpha = 0.84f),
                0.50f to Color(0xFFFFF5D6).copy(alpha = 0.96f),
                1.00f to Color(0xFFE6A93B).copy(alpha = 0.84f)
            ),
            start = startOff,
            end = endOff
        )
        else -> Brush.linearGradient(
            colorStops = arrayOf(
                0.00f to Color.White.copy(alpha = 0.72f),
                0.50f to Color.White.copy(alpha = 0.95f),
                1.00f to Color.White.copy(alpha = 0.72f)
            ),
            start = startOff,
            end = endOff
        )
    }
    drawPath(path = path, brush = mainBrush, style = strokeStyle)
}

/**
 * Draws an Apple/Samsung-style whisper-thin shimmery subject highlight — translucent iridescent
 * diagonal sheen across the subject + delicate luminous hairline perimeter (ZERO chunky marker
 * outlines or heavy opaque blue blobs!). Shared across Viewer, People, and Person Detail.
 */
internal fun DrawScope.drawPlainFaceMask(
    maskPath: Path,
    fillColor: Color,
    rimColor: Color,
    fillAlpha: Float,
    rimAlpha: Float,
    haloAlpha: Float,
    rimWidthPx: Float,
    haloWidthPx: Float,
    shimmerPhase: Float = 0.5f,
    boundsRect: Rect? = null
) {
    val softFillAlpha = if (fillColor != Color(0xFFA8B0BC)) {
        (fillAlpha * 0.68f).coerceIn(0f, 0.30f)
    } else {
        (fillAlpha * 0.40f).coerceIn(0f, 0.16f)
    }
    val bounds = boundsRect ?: maskPath.getBounds()
    val w = bounds.width.coerceAtLeast(1f)
    val h = bounds.height.coerceAtLeast(1f)
    val sweep = (shimmerPhase * 2.2f - 0.6f)
    val startOff = Offset(bounds.left + (sweep - 0.55f) * w, bounds.top + (sweep - 0.55f) * h)
    val endOff = Offset(bounds.left + (sweep + 0.55f) * w, bounds.top + (sweep + 0.55f) * h)

    val deepBlue = Color(0xFF2575FF)
    val electricBlue = Color(0xFF4CA2FF)
    val iceBlue = Color(0xFFA8DCFF)
    val specWhite = Color(0xFFEAF6FF)
    val isAccent = fillColor != Color(0xFFA8B0BC)

    val fillBrush = if (isAccent) {
        Brush.linearGradient(
            colorStops = arrayOf(
                0.00f to deepBlue.copy(alpha = softFillAlpha * 0.72f),
                0.32f to electricBlue.copy(alpha = softFillAlpha * 1.00f),
                0.50f to iceBlue.copy(alpha = (softFillAlpha * 1.38f).coerceAtMost(0.36f)),
                0.68f to electricBlue.copy(alpha = softFillAlpha * 1.00f),
                1.00f to deepBlue.copy(alpha = softFillAlpha * 0.72f)
            ),
            start = startOff,
            end = endOff
        )
    } else {
        Brush.linearGradient(
            colorStops = arrayOf(
                0.00f to Color.White.copy(alpha = softFillAlpha * 0.32f),
                0.50f to Color.White.copy(alpha = softFillAlpha * 0.90f),
                1.00f to Color.White.copy(alpha = softFillAlpha * 0.32f)
            ),
            start = startOff,
            end = endOff
        )
    }
    drawPath(path = maskPath, brush = fillBrush)

    val subtleHaloPx = haloWidthPx.coerceAtMost(3.2.dp.toPx())
    val subtleHaloAlpha = (haloAlpha * 0.65f).coerceIn(0f, 0.24f)
    if (subtleHaloAlpha > 0.005f && subtleHaloPx > 0.5f) {
        drawPath(
            path = maskPath,
            color = (if (isAccent) electricBlue else Color.White).copy(alpha = subtleHaloAlpha),
            style = Stroke(width = subtleHaloPx, join = StrokeJoin.Round, cap = StrokeCap.Round)
        )
    }

    val crispRimPx = rimWidthPx.coerceAtMost(1.35.dp.toPx())
    val crispRimAlpha = (rimAlpha * 0.92f).coerceIn(0f, 0.96f)
    if (crispRimAlpha > 0.005f && crispRimPx > 0.3f) {
        val rimBrush = if (isAccent) {
            Brush.linearGradient(
                colorStops = arrayOf(
                    0.00f to deepBlue.copy(alpha = crispRimAlpha * 0.72f),
                    0.34f to electricBlue.copy(alpha = crispRimAlpha * 0.94f),
                    0.50f to specWhite.copy(alpha = crispRimAlpha),
                    0.66f to iceBlue.copy(alpha = crispRimAlpha * 0.94f),
                    1.00f to deepBlue.copy(alpha = crispRimAlpha * 0.72f)
                ),
                start = startOff,
                end = endOff
            )
        } else {
            Brush.linearGradient(
                colorStops = arrayOf(
                    0.00f to Color.White.copy(alpha = crispRimAlpha * 0.30f),
                    0.50f to Color.White.copy(alpha = crispRimAlpha * 0.72f),
                    1.00f to Color.White.copy(alpha = crispRimAlpha * 0.30f)
                ),
                start = startOff,
                end = endOff
            )
        }
        drawPath(
            path = maskPath,
            brush = rimBrush,
            style = Stroke(width = crispRimPx, join = StrokeJoin.Round, cap = StrokeCap.Round)
        )
    }
}

/**
 * Renders a pixel-exact whole-pet (`EdgeSAM 3x`) silhouette with a **clean rim-only** luminous
 * perimeter sweep and an ultra-subtle glass specular glint (~3–9% interior sheen, zero muddy tint
 * over fur or eyes) — vivid electric blue for the active pet and soft pearl-gold for secondary pets.
 */
internal fun DrawScope.drawShimmerPixelMask(
    mask: SubjectPixelMask,
    imageRect: Rect,
    shimmerPhase: Float,
    isAccent: Boolean,
    isScanning: Boolean = false
) {
    if (mask.alphaBitmap.isRecycled || mask.edgeBitmap.isRecycled) return
    val dstRect = FaceOverlayGeometry.mapNormalizedBoxToScreen(mask.cropBox, imageRect)
    if (dstRect.width < 4f || dstRect.height < 4f) return

    val dstOffset = IntOffset(dstRect.left.roundToInt(), dstRect.top.roundToInt())
    val dstSize = IntSize(
        dstRect.width.roundToInt().coerceAtLeast(1),
        dstRect.height.roundToInt().coerceAtLeast(1)
    )
    val sweep = shimmerPhase * 2.2f - 0.6f
    val startOff = Offset(
        dstRect.left + (sweep - 0.55f) * dstRect.width,
        dstRect.top + (sweep - 0.55f) * dstRect.height
    )
    val endOff = Offset(
        dstRect.left + (sweep + 0.55f) * dstRect.width,
        dstRect.top + (sweep + 0.55f) * dstRect.height
    )

    val deepBlue = Color(0xFF2575FF)
    val electricBlue = Color(0xFF56B0FF)
    val iceBlue = Color(0xFFAEE0FF)
    val specWhite = Color(0xFFF2FAFF)
    val petGold = Color(0xFFFFCA6B)
    val petCream = Color(0xFFFFF7DE)
    // Whisper-light rim-only interior glass sheen (never washes out fur, eyes, or natural coat tones)
    val baseAlpha = when {
        isScanning -> 0.06f + 0.04f * shimmerPhase
        isAccent -> 0.045f
        else -> 0.02f
    }

    val interiorBrush = if (isAccent) {
        Brush.linearGradient(
            colorStops = arrayOf(
                0.00f to deepBlue.copy(alpha = baseAlpha * 0.25f),
                0.38f to electricBlue.copy(alpha = baseAlpha * 0.70f),
                0.50f to specWhite.copy(alpha = (baseAlpha * 2.1f).coerceAtMost(0.10f)),
                0.62f to iceBlue.copy(alpha = baseAlpha * 0.70f),
                1.00f to deepBlue.copy(alpha = baseAlpha * 0.25f)
            ),
            start = startOff,
            end = endOff
        )
    } else {
        Brush.linearGradient(
            colorStops = arrayOf(
                0.00f to petCream.copy(alpha = baseAlpha * 0.20f),
                0.50f to petCream.copy(alpha = (baseAlpha * 2.0f).coerceAtMost(0.05f)),
                1.00f to petCream.copy(alpha = baseAlpha * 0.20f)
            ),
            start = startOff,
            end = endOff
        )
    }

    val edgeAlpha = if (isAccent) 0.98f else 0.78f
    val edgeBrush = if (isAccent) {
        Brush.linearGradient(
            colorStops = arrayOf(
                0.00f to deepBlue.copy(alpha = edgeAlpha * 0.80f),
                0.34f to electricBlue.copy(alpha = edgeAlpha * 0.96f),
                0.50f to specWhite.copy(alpha = edgeAlpha),
                0.66f to iceBlue.copy(alpha = edgeAlpha * 0.96f),
                1.00f to deepBlue.copy(alpha = edgeAlpha * 0.80f)
            ),
            start = startOff,
            end = endOff
        )
    } else {
        Brush.linearGradient(
            colorStops = arrayOf(
                0.00f to petGold.copy(alpha = edgeAlpha * 0.65f),
                0.50f to petCream.copy(alpha = edgeAlpha),
                1.00f to petGold.copy(alpha = edgeAlpha * 0.65f)
            ),
            start = startOff,
            end = endOff
        )
    }

    val layerPaint = Paint()
    // Layer 1: Ultra-subtle glass sheen across the silhouette
    drawIntoCanvas { canvas ->
        canvas.saveLayer(dstRect, layerPaint)
        drawImage(
            image = mask.alphaBitmap.asImageBitmap(),
            dstOffset = dstOffset,
            dstSize = dstSize,
            filterQuality = FilterQuality.High
        )
        drawRect(
            brush = interiorBrush,
            topLeft = dstRect.topLeft,
            size = dstRect.size,
            blendMode = BlendMode.SrcIn
        )
        canvas.restore()
    }
    // Layer 2: Crisp glowing shimmering perimeter rim
    drawIntoCanvas { canvas ->
        canvas.saveLayer(dstRect, layerPaint)
        drawImage(
            image = mask.edgeBitmap.asImageBitmap(),
            dstOffset = dstOffset,
            dstSize = dstSize,
            filterQuality = FilterQuality.High
        )
        drawRect(
            brush = edgeBrush,
            topLeft = dstRect.topLeft,
            size = dstRect.size,
            blendMode = BlendMode.SrcIn
        )
        canvas.restore()
    }
}

internal fun buildOverlayFaceItems(
    faces: List<DetectedFaceEntity>,
    personsById: Map<String, PersonClusterEntity>
): List<OverlayFaceItem> = faces
    .filterNot { f ->
        f.isExcludedByUser || (f.personId != null && personsById[f.personId]?.isHidden == true)
    }
    .map { face ->
        val person = face.personId?.let { personsById[it] }
        val kind = person?.entityKind ?: PersonClusterEntity.KIND_HUMAN
        val isPet = kind != PersonClusterEntity.KIND_HUMAN
        val rawName = person?.name?.trim().orEmpty()
        val displayName = rawName.ifBlank {
            when {
                isPet -> PetRecognitionEngine.PetSpecies.labelForEntityKind(kind)
                face.personId == null -> "Tap to tag"
                else -> "Unnamed"
            }
        }
        OverlayFaceItem(
            faceId = face.faceId,
            personId = face.personId,
            displayName = displayName,
            isNamed = rawName.isNotEmpty(),
            isPet = isPet,
            entityKind = kind,
            cropPath = face.cropPath ?: person?.coverCropPath,
            normalizedBox = PersonMemoryEngine.FaceBox(
                left = face.bboxLeft,
                top = face.bboxTop,
                right = face.bboxRight,
                bottom = face.bboxBottom
            )
        )
    }

@Composable
internal fun ViewerFaceHighlightOverlay(
    faces: List<OverlayFaceItem>,
    imageRect: Rect,
    viewportWidthPx: Float,
    viewportHeightPx: Float,
    isRescanningPhoto: Boolean,
    isInitialScanningPhoto: Boolean = false,
    scanningFaceId: String?,
    scanningTapNorm: Offset?,
    previewLockedBox: PersonMemoryEngine.FaceBox? = null,
    previewLockedContour: List<FaceClusteringEngine.Point2D>? = null,
    previewLockedIsPet: Boolean = false,
    activePersonIds: Set<String> = emptySet(),
    activeFaceId: String? = null,
    faceContoursByFaceId: Map<String, List<FaceClusteringEngine.Point2D>> = emptyMap(),
    subjectPixelMasksByFaceId: Map<String, SubjectPixelMask> = emptyMap(),
    isAddBoxMode: Boolean = false,
    adjustingBox: PersonMemoryEngine.FaceBox? = null,
    onAdjustingBoxChanged: (PersonMemoryEngine.FaceBox) -> Unit = {},
    onConfirmAdjustedBox: (PersonMemoryEngine.FaceBox) -> Unit = {},
    onCancelAdjustBox: () -> Unit = {},
    onStartAddFaceBox: () -> Unit = {},
    hasMotionPhoto: Boolean,
    onPlayMotionPhoto: () -> Unit,
    onRescanWholePhoto: () -> Unit,
    onSwitchToLiveText: (() -> Unit)? = null,
    onTapExistingFace: (OverlayFaceItem) -> Unit,
    onTapMissedFace: (normX: Float, normY: Float) -> Unit,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier,
    zoomState: PhotoZoomTransformState? = null,
    onZoomStateChanged: (Boolean) -> Unit = {}
) {
    val isBoxEditorActive = isAddBoxMode || adjustingBox != null
    val isBusyScanning = isRescanningPhoto || isInitialScanningPhoto
    BackHandler(enabled = true) {
        if (isBoxEditorActive) onCancelAdjustBox() else onDismiss()
    }

    val density = LocalDensity.current
    val haptic = LocalHapticFeedback.current
    val coroutineScope = rememberCoroutineScope()
    val imageLoader = LocalGalleryImageLoader.current
    val effectiveImageRect = zoomState?.value?.let { transform ->
        FaceOverlayGeometry.transformImageRectForZoom(
            baseImageRect = imageRect,
            viewportWidth = viewportWidthPx,
            viewportHeight = viewportHeightPx,
            scale = transform.scale,
            offsetX = transform.offset.x,
            offsetY = transform.offset.y
        )
    } ?: imageRect

    val isOverlayAnimating = scanningFaceId != null ||
        scanningTapNorm != null ||
        previewLockedBox != null ||
        adjustingBox != null
    val pulsePhaseState = if (isOverlayAnimating) {
        val pulseTransition = rememberInfiniteTransition(label = "faceOverlayPulse")
        pulseTransition.animateFloat(
            initialValue = 0.45f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(
                animation = tween(720, easing = FastOutSlowInEasing),
                repeatMode = RepeatMode.Reverse
            ),
            label = "facePulseAlpha"
        )
    } else {
        remember { mutableStateOf(0.5f) }
    }
    val shimmerPhaseState = if (isOverlayAnimating) {
        val shimmerTransition = rememberInfiniteTransition(label = "faceOverlayShimmer")
        shimmerTransition.animateFloat(
            initialValue = 0f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(
                animation = tween(2600, easing = LinearEasing),
                repeatMode = RepeatMode.Restart
            ),
            label = "faceShimmerSweep"
        )
    } else {
        remember { mutableStateOf(0.5f) }
    }

    val localizedFaces = remember(faces) { faces.filterNot { it.isFullFrameManualTag } }
    val manualTagFaces = remember(faces) { faces.filter { it.isFullFrameManualTag } }
    val useGroupLayout = localizedFaces.size >= 7
    val orderedGroupFaces = remember(localizedFaces) {
        localizedFaces.sortedWith(
            compareBy<OverlayFaceItem> { it.normalizedBox.centerX }
                .thenBy { it.normalizedBox.centerY }
        )
    }
    val stripListState = rememberLazyListState()
    var requestedGroupFaceId by remember { mutableStateOf<String?>(null) }
    val centeredGroupFaceId by remember(useGroupLayout, orderedGroupFaces) {
        derivedStateOf {
            if (!useGroupLayout) return@derivedStateOf null
            val layout = stripListState.layoutInfo
            val visible = layout.visibleItemsInfo
            val index = FaceOverlayGeometry.findCenteredStripIndex(
                visibleItems = visible.map { Triple(it.index, it.offset, it.size) },
                viewportStart = layout.viewportStartOffset,
                viewportEnd = layout.viewportEndOffset
            )
            (visible.firstOrNull { it.index == index }?.key as? String)
                ?: orderedGroupFaces.firstOrNull()?.faceId
        }
    }
    val highlightedGroupFaceId = requestedGroupFaceId ?: centeredGroupFaceId
    LaunchedEffect(centeredGroupFaceId) {
        if (requestedGroupFaceId == null && centeredGroupFaceId != null && stripListState.isScrollInProgress) {
            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        }
    }
    LaunchedEffect(requestedGroupFaceId, orderedGroupFaces, isBoxEditorActive) {
        val faceId = requestedGroupFaceId ?: return@LaunchedEffect
        val index = orderedGroupFaces.indexOfFirst { it.faceId == faceId }
        try {
            if (index >= 0 && !isBoxEditorActive) stripListState.animateScrollToItem(index)
        } finally {
            if (requestedGroupFaceId == faceId) requestedGroupFaceId = null
        }
    }
    val latestOnTapExistingFace by rememberUpdatedState(onTapExistingFace)
    val latestOnTapMissedFace by rememberUpdatedState(onTapMissedFace)
    val latestOnZoomStateChanged by rememberUpdatedState(onZoomStateChanged)
    val latestOnDismiss by rememberUpdatedState(onDismiss)
    val touchPaddingPx = with(density) { (if (useGroupLayout) 7.dp else 18.dp).toPx() }
    val handleRadiusPx = with(density) { 30.dp.toPx() }
    val gapPx = with(density) { 12.dp.toPx() }
    val topSafePx = with(density) { 88.dp.toPx() }
    val bottomSafePx = with(density) { 112.dp.toPx() }
    val estPillHeightPx = with(density) { 32.dp.toPx() }
    val activePersonBlue = Color(0xFF2B7CFF)
    val inactiveFaceGray = Color(0xFFA8B0BC)
    val cyanHighlight = Color(0xFF56CCF2)
    val petAccent = Color(0xFFFFCA6B)
    val albumFaceIds = remember(localizedFaces, activePersonIds) {
        localizedFaces.mapNotNullTo(mutableSetOf()) { face ->
            face.faceId.takeIf { face.personId != null && face.personId in activePersonIds }
        }
    }
    val mainFaceIds = remember(useGroupLayout, localizedFaces, albumFaceIds, activePersonIds, activeFaceId, scanningFaceId) {
        if (useGroupLayout) albumFaceIds else FaceOverlayGeometry.resolveMainFaceIds(
            faces = localizedFaces,
            activePersonIds = activePersonIds,
            activeFaceId = activeFaceId,
            scanningFaceId = scanningFaceId
        )
    }
    val orderedLocalizedFaces = remember(localizedFaces, mainFaceIds, highlightedGroupFaceId) {
        localizedFaces.sortedBy { face ->
            when (face.faceId) {
                highlightedGroupFaceId -> 2
                in mainFaceIds -> 1
                else -> 0
            }
        }
    }
    val measuredPillSizes = remember(faces) { androidx.compose.runtime.mutableStateMapOf<String, IntSize>() }
    val measuredPillSizesSnapshot = measuredPillSizes.toMap()

    // Precompute collision-free tag anchors once so Canvas callout tethers & Floating Pills align 1:1
    val pillVisualSpecs = remember(
        orderedLocalizedFaces,
        effectiveImageRect,
        faceContoursByFaceId,
        subjectPixelMasksByFaceId,
        mainFaceIds,
        scanningFaceId,
        density,
        useGroupLayout,
        measuredPillSizesSnapshot
    ) {
        if (useGroupLayout) return@remember emptyList()
        orderedLocalizedFaces.mapNotNull { item ->
            val r = FaceOverlayGeometry.mapNormalizedBoxToScreen(item.normalizedBox, effectiveImageRect)
            if (r.width < 4f || r.height < 4f) return@mapNotNull null
            val anchorRect = FaceOverlayGeometry.expandFocusBracketRect(
                r,
                bounds = effectiveImageRect,
                isPet = item.isPet
            )
            val isScanningThis = scanningFaceId == item.faceId
            val isMainSubject = item.faceId in mainFaceIds
            val measuredSize = measuredPillSizes[item.faceId]
            val extraBadgePx = if (item.isPet && !item.cropPath.isNullOrBlank()) 14f else 0f
            val estPillWidthPx = measuredSize?.width?.toFloat()?.takeIf { it > 0f } ?: with(density) {
                ((item.displayName.length.coerceIn(5, 16) * 8.2f + 48f + extraBadgePx).coerceAtMost(168f)).dp.toPx()
            }
            val actualPillHeightPx = measuredSize?.height?.toFloat()?.takeIf { it > 0f } ?: estPillHeightPx
            val priority = when {
                isMainSubject -> 3
                item.isNamed -> 2
                item.isPet -> 1
                else -> 0
            }
            Triple(
                item,
                Pair(isScanningThis, isMainSubject),
                FaceOverlayGeometry.PillLayoutRequest(
                    faceId = item.faceId,
                    faceRect = anchorRect,
                    pillWidthPx = estPillWidthPx,
                    pillHeightPx = actualPillHeightPx,
                    priority = priority
                )
            )
        }
    }
    val pillAnchorsById = remember(pillVisualSpecs, viewportWidthPx, viewportHeightPx, gapPx, topSafePx, bottomSafePx) {
        FaceOverlayGeometry.layoutNamePillAnchors(
            requests = pillVisualSpecs.map { it.third },
            viewportWidth = viewportWidthPx,
            viewportHeight = viewportHeightPx,
            gapPx = gapPx,
            topSafePx = topSafePx,
            bottomSafePx = bottomSafePx,
            pillSpacingPx = with(density) { 8.dp.toPx() }
        )
    }

    var latestAdjustBoxRef by remember { mutableStateOf(adjustingBox) }
    latestAdjustBoxRef = adjustingBox

    Box(modifier.fillMaxSize()) {
        Box(
            Modifier.fillMaxSize()
            .background(Color.Black.copy(alpha = when {
                isBoxEditorActive -> 0.34f
                useGroupLayout -> 0.06f
                else -> 0.26f
            }))
            .then(
                if (isBoxEditorActive) {
                    Modifier.pointerInput(imageRect, effectiveImageRect, isAddBoxMode) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = true)
                            val downPos = down.position
                            val activeRectNow = effectiveImageRect
                            val existingBox = latestAdjustBoxRef
                            val existingScreenRect = existingBox?.let {
                                FaceOverlayGeometry.mapNormalizedBoxToScreen(it, activeRectNow)
                            }
                            val touchingExisting = existingScreenRect != null &&
                                FaceOverlayGeometry.isPointOnBoxOrHandles(downPos, existingScreenRect, handleRadiusPx)
                            val drawingFresh = existingBox == null || (isAddBoxMode && !touchingExisting)
                            val dragHandle = if (!drawingFresh && existingScreenRect != null) {
                                FaceOverlayGeometry.hitTestAdjustHandle(
                                    point = downPos,
                                    boxRect = existingScreenRect,
                                    handleRadiusPx = handleRadiusPx
                                )
                            } else {
                                FaceOverlayGeometry.BoxDragHandle.MOVE
                            }

                            var dragged = false
                            val slopChange = awaitTouchSlopOrCancellation(down.id) { change, overSlop ->
                                change.consume()
                                dragged = true
                                if (drawingFresh) {
                                    val drawn = FaceOverlayGeometry.createBoxFromDragPoints(
                                        startScreen = downPos,
                                        endScreen = change.position,
                                        imageRect = activeRectNow
                                    )
                                    if (drawn != null) {
                                        latestAdjustBoxRef = drawn
                                        onAdjustingBoxChanged(drawn)
                                    }
                                } else {
                                    val cur = latestAdjustBoxRef
                                    if (cur != null) {
                                        val updated = FaceOverlayGeometry.applyBoxDragDelta(
                                            box = cur,
                                            handle = dragHandle,
                                            deltaScreen = overSlop,
                                            imageRect = activeRectNow
                                        )
                                        latestAdjustBoxRef = updated
                                        onAdjustingBoxChanged(updated)
                                    }
                                }
                            }
                            if (slopChange != null) {
                                drag(slopChange.id) { change ->
                                    val delta = change.positionChange()
                                    change.consume()
                                    if (drawingFresh) {
                                        val drawn = FaceOverlayGeometry.createBoxFromDragPoints(
                                            startScreen = downPos,
                                            endScreen = change.position,
                                            imageRect = activeRectNow
                                        )
                                        if (drawn != null) {
                                            latestAdjustBoxRef = drawn
                                            onAdjustingBoxChanged(drawn)
                                        }
                                    } else {
                                        val cur = latestAdjustBoxRef
                                        if (cur != null) {
                                            val updated = FaceOverlayGeometry.applyBoxDragDelta(
                                                box = cur,
                                                handle = dragHandle,
                                                deltaScreen = delta,
                                                imageRect = activeRectNow
                                            )
                                            latestAdjustBoxRef = updated
                                            onAdjustingBoxChanged(updated)
                                        }
                                    }
                                }
                            } else if (!dragged && isAddBoxMode) {
                                // Click/tap in "+ Add" mode -> place a crisp square right where user tapped!
                                val tappedBox = FaceOverlayGeometry.createBoxCenteredAtTap(downPos, activeRectNow)
                                if (tappedBox != null) {
                                    latestAdjustBoxRef = tappedBox
                                    onAdjustingBoxChanged(tappedBox)
                                }
                            }
                        }
                    }
                } else {
                    Modifier.pointerInput(
                        localizedFaces, orderedGroupFaces, faceContoursByFaceId, imageRect,
                        viewportWidthPx, viewportHeightPx, isBusyScanning,
                        scanningFaceId, scanningTapNorm, touchPaddingPx, useGroupLayout, zoomState
                    ) {
                        val slopSq = viewConfiguration.touchSlop * viewConfiguration.touchSlop
                        val viewportCenter = Offset(viewportWidthPx / 2f, viewportHeightPx / 2f)
                        awaitEachGesture {
                            val firstDown = awaitFirstDown()
                            val downPos = firstDown.position
                            var isDrag = false
                            var hadMultiplePointers = false
                            var transform = zoomState?.value ?: PhotoZoomTransformState.Transform()

                            do {
                                val event = awaitPointerEvent()
                                if (event.changes.any { it.isConsumed }) return@awaitEachGesture
                                val pointers = event.changes.count { it.pressed }
                                if (pointers >= 2) hadMultiplePointers = true
                                val displacement = event.changes.firstOrNull { it.id == firstDown.id }?.position
                                    ?.minus(downPos) ?: Offset.Zero
                                if (displacement.getDistanceSquared() > slopSq) isDrag = true
                                val isPinch = pointers >= 2
                                if (zoomState != null && pointers > 0 &&
                                    (isPinch || ((isDrag || hadMultiplePointers) && transform.scale > 1f))
                                ) {
                                    val scale = (transform.scale * event.calculateZoom()).coerceIn(1f, 5f)
                                    val ratio = scale / transform.scale
                                    val centroid = event.calculateCentroid(useCurrent = false)
                                    if (centroid == Offset.Unspecified) continue
                                    val offset = transform.offset * ratio + event.calculatePan() +
                                        (centroid - viewportCenter) * (1f - ratio)
                                    transform = PhotoZoomTransformState.Transform(
                                        scale,
                                        FaceOverlayGeometry.clampZoomOffset(
                                            imageRect, viewportWidthPx, viewportHeightPx, scale, offset.x, offset.y
                                        )
                                    )
                                    val nextTransform = transform
                                    coroutineScope.launch(start = CoroutineStart.UNDISPATCHED) {
                                        zoomState.snapTo(nextTransform)
                                    }
                                    latestOnZoomStateChanged(scale > 1.02f)
                                    event.changes.forEach { if (it.positionChanged()) it.consume() }
                                }
                            } while (event.changes.any { it.pressed })

                            if (zoomState != null && hadMultiplePointers && transform.scale <= 1.05f) {
                                latestOnZoomStateChanged(false)
                                if (transform.scale > 1.0001f || transform.offset != Offset.Zero) {
                                    coroutineScope.launch { zoomState.animateTo() }
                                }
                            }

                            val isTap = !hadMultiplePointers && !isDrag
                            if (isTap && !isBusyScanning && scanningFaceId == null && scanningTapNorm == null) {
                                val tapTransform = zoomState?.value ?: transform
                                val tapRect = FaceOverlayGeometry.transformImageRectForZoom(
                                    imageRect, viewportWidthPx, viewportHeightPx,
                                    tapTransform.scale, tapTransform.offset.x, tapTransform.offset.y
                                )
                                val hit = FaceOverlayGeometry.hitTestFaceBox(
                                    tap = downPos,
                                    items = localizedFaces,
                                    imageRect = tapRect,
                                    touchPaddingPx = touchPaddingPx,
                                    faceContoursByFaceId = faceContoursByFaceId,
                                    preferNearestCenter = useGroupLayout
                                )
                                if (hit != null) {
                                    if (useGroupLayout) {
                                        requestedGroupFaceId = hit.faceId
                                    } else {
                                        latestOnTapExistingFace(hit)
                                    }
                                } else {
                                    val norm = FaceOverlayGeometry.mapScreenTapToNormalized(downPos, tapRect)
                                    if (norm != null) {
                                        latestOnTapMissedFace(norm.x, norm.y)
                                    } else if (tapTransform.scale <= 1.05f) {
                                        latestOnDismiss()
                                    }
                                }
                            }
                        }
                    }
                }
            )
        )
        // 1. Pro Camera Focus Brackets (People — 0 ms instant, zero smudge) + Clean Rim-Only Whole-Pet Shimmer
        // Read animated phases ONLY inside Canvas draw scope so the overlay never recomposes at 60-120fps!
        Canvas(modifier = Modifier.fillMaxSize()) {
            val pulsePhase = pulsePhaseState.value
            val shimmerPhase = shimmerPhaseState.value
            for (item in orderedLocalizedFaces) {
                val r = FaceOverlayGeometry.mapNormalizedBoxToScreen(item.normalizedBox, effectiveImageRect)
                if (r.width < 4f || r.height < 4f) continue
                val isScanningThis = scanningFaceId == item.faceId
                val isMainSubject = item.faceId in mainFaceIds
                val isGroupSelection = useGroupLayout && item.faceId == highlightedGroupFaceId && !isScanningThis

                drawCameraFocusBrackets(
                    rect = r,
                    isAccent = isMainSubject,
                    isPet = item.isPet,
                    isScanning = isScanningThis,
                    shimmerPhase = shimmerPhase,
                    pulsePhase = pulsePhase,
                    bounds = effectiveImageRect,
                    expandRect = !useGroupLayout,
                    neutralSelection = isGroupSelection
                )
            }

            // Crisp callout tethers + glowing anchor dots connecting every tag unambiguously to its face
            if (!isBoxEditorActive) {
                val casingW = 3.2.dp.toPx()
                val stemW = 1.6.dp.toPx()
                val dotOuterR = 4.2.dp.toPx()
                val dotInnerR = 2.9.dp.toPx()
                val dotRingW = 1.1.dp.toPx()
                val pillBeadR = 2.0.dp.toPx()
                for ((item, flags, req) in pillVisualSpecs) {
                    val isMainSubject = flags.second
                    val anchor = pillAnchorsById[item.faceId] ?: continue
                    val measured = measuredPillSizes[item.faceId]
                    val pillW = if (measured != null && measured.width > 0) measured.width.toFloat() else req.pillWidthPx
                    val pillH = if (measured != null && measured.height > 0) measured.height.toFloat() else req.pillHeightPx
                    val pillRect = Rect(anchor.x, anchor.y, anchor.x + pillW, anchor.y + pillH)
                    val conn = FaceOverlayGeometry.computeTagConnector(
                        faceRect = req.faceRect,
                        pillRect = pillRect
                    )
                    val stemColor = when {
                        isMainSubject -> Color(0xFF5FA8FF)
                        item.isPet -> petAccent.copy(alpha = 0.88f)
                        else -> Color.White.copy(alpha = 0.80f)
                    }
                    val tetherPath = Path().apply {
                        moveTo(conn.faceAnchor.x, conn.faceAnchor.y)
                        quadraticTo(
                            conn.controlPoint.x,
                            conn.controlPoint.y,
                            conn.pillAnchor.x,
                            conn.pillAnchor.y
                        )
                    }
                    // Subtle dark shadow casing ensures 100% visibility over bright white backgrounds
                    drawPath(
                        path = tetherPath,
                        color = Color.Black.copy(alpha = 0.44f),
                        style = Stroke(width = casingW, cap = StrokeCap.Round, join = StrokeJoin.Round)
                    )
                    drawPath(
                        path = tetherPath,
                        color = stemColor,
                        style = Stroke(width = stemW, cap = StrokeCap.Round, join = StrokeJoin.Round)
                    )
                    // Anchor pin dot right on the face rim
                    drawCircle(
                        color = Color.Black.copy(alpha = 0.40f),
                        radius = dotOuterR,
                        center = conn.faceAnchor
                    )
                    drawCircle(
                        color = if (isMainSubject) activePersonBlue else if (item.isPet) petAccent else Color(0xFF20252E),
                        radius = dotInnerR,
                        center = conn.faceAnchor
                    )
                    drawCircle(
                        color = Color.White.copy(alpha = if (isMainSubject) 0.96f else 0.86f),
                        radius = dotInnerR,
                        center = conn.faceAnchor,
                        style = Stroke(width = dotRingW)
                    )
                    // Subtle fusion bead at pill edge
                    drawCircle(
                        color = stemColor,
                        radius = pillBeadR,
                        center = conn.pillAnchor
                    )
                }
            }

            // Animated pulsing reticle when user taps an undetected/missed face
            if (scanningTapNorm != null) {
                val cx = effectiveImageRect.left + scanningTapNorm.x * effectiveImageRect.width
                val cy = effectiveImageRect.top + scanningTapNorm.y * effectiveImageRect.height
                val radius = (30.dp.toPx() + 8.dp.toPx() * pulsePhase)
                drawCircle(
                    color = cyanHighlight.copy(alpha = 0.22f * pulsePhase),
                    radius = radius,
                    center = Offset(cx, cy)
                )
                drawCircle(
                    color = Color.White.copy(alpha = 0.92f),
                    radius = radius * 0.78f,
                    center = Offset(cx, cy),
                    style = Stroke(width = 1.6.dp.toPx())
                )
            }

            // Live focus lock camera-corner preview while Link Face sheet is open (humans & pets unified)
            if (previewLockedBox != null && adjustingBox == null) {
                val pr = FaceOverlayGeometry.mapNormalizedBoxToScreen(previewLockedBox, effectiveImageRect)
                if (pr.width >= 4f && pr.height >= 4f) {
                    drawCameraFocusBrackets(
                        rect = pr,
                        isAccent = true,
                        isPet = previewLockedIsPet,
                        shimmerPhase = shimmerPhase,
                        pulsePhase = pulsePhase,
                        bounds = effectiveImageRect
                    )
                }
            }

            // Interactive draggable & resizable face frame when in + Add / Adjust Box mode
            if (adjustingBox != null) {
                val ar = FaceOverlayGeometry.mapNormalizedBoxToScreen(adjustingBox, effectiveImageRect)
                if (ar.width >= 4f && ar.height >= 4f) {
                    drawRoundRect(
                        color = cyanHighlight.copy(alpha = 0.08f),
                        topLeft = Offset(ar.left, ar.top),
                        size = Size(ar.width, ar.height),
                        cornerRadius = CornerRadius(10.dp.toPx(), 10.dp.toPx())
                    )
                    drawRoundRect(
                        color = cyanHighlight.copy(alpha = 0.55f),
                        topLeft = Offset(ar.left, ar.top),
                        size = Size(ar.width, ar.height),
                        cornerRadius = CornerRadius(10.dp.toPx(), 10.dp.toPx()),
                        style = Stroke(width = 1.4.dp.toPx())
                    )
                    drawCameraFocusBrackets(
                        rect = ar,
                        isAccent = true,
                        shimmerPhase = shimmerPhase,
                        pulsePhase = pulsePhase,
                        expandRect = false
                    )
                    val dotOuter = 7.5.dp.toPx()
                    val dotInner = 4.2.dp.toPx()
                    val corners = listOf(
                        Offset(ar.left, ar.top),
                        Offset(ar.right, ar.top),
                        Offset(ar.left, ar.bottom),
                        Offset(ar.right, ar.bottom)
                    )
                    for (c in corners) {
                        drawCircle(color = cyanHighlight, radius = dotOuter, center = c)
                        drawCircle(color = Color.White, radius = dotInner, center = c)
                    }
                }
            }
        }

        // 2. Floating Frosted Name Pills with collision-free layout & measured anchor alignment
        if (!isBoxEditorActive) {
            for ((item, flags, req) in pillVisualSpecs) {
                val (isScanningThis, isMainSubject) = flags
                val useBluePill = isMainSubject
                val anchor = pillAnchorsById[item.faceId] ?: FaceOverlayGeometry.computeNamePillAnchor(
                    faceRect = req.faceRect,
                    pillWidthPx = req.pillWidthPx,
                    pillHeightPx = estPillHeightPx,
                    viewportWidth = viewportWidthPx,
                    viewportHeight = viewportHeightPx,
                    gapPx = gapPx,
                    topSafePx = topSafePx,
                    bottomSafePx = bottomSafePx
                )
                Surface(
                    shape = RoundedCornerShape(50),
                    shadowElevation = if (useBluePill) 8.dp else 5.dp,
                    color = when {
                        useBluePill -> activePersonBlue.copy(alpha = 0.94f)
                        else -> Color(0xE014171E)
                    },
                    modifier = Modifier
                        .offset { IntOffset(anchor.x.roundToInt(), anchor.y.roundToInt()) }
                        .onSizeChanged { measuredPillSizes[item.faceId] = it }
                        .widthIn(max = 168.dp)
                        .border(
                            width = if (useBluePill) 1.2.dp else 0.85.dp,
                            color = when {
                                useBluePill -> Color(0xFFA8DCFF).copy(alpha = 0.82f)
                                item.isPet -> petAccent.copy(alpha = 0.55f)
                                else -> Color.White.copy(alpha = 0.30f)
                            },
                            shape = RoundedCornerShape(50)
                        )
                        .clip(RoundedCornerShape(50))
                        .clickable(enabled = !isBusyScanning && scanningFaceId == null && scanningTapNorm == null) {
                            onTapExistingFace(item)
                        }
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 5.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp)
                    ) {
                        if (isScanningThis) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(13.dp),
                                strokeWidth = 1.8.dp,
                                color = Color.White
                            )
                        } else if (item.isPet && !item.cropPath.isNullOrBlank()) {
                            AsyncImage(
                                model = File(item.cropPath),
                                imageLoader = imageLoader,
                                contentDescription = null,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .size(20.dp)
                                    .clip(CircleShape)
                                    .border(1.dp, if (useBluePill) Color.White.copy(alpha = 0.85f) else petAccent.copy(alpha = 0.85f), CircleShape)
                            )
                            Icon(
                                imageVector = Icons.Rounded.Pets,
                                contentDescription = null,
                                tint = if (useBluePill) Color.White.copy(alpha = 0.92f) else petAccent,
                                modifier = Modifier.size(11.dp)
                            )
                        } else if (item.isPet) {
                            Icon(
                                imageVector = Icons.Rounded.Pets,
                                contentDescription = null,
                                tint = if (useBluePill) Color.White else petAccent,
                                modifier = Modifier.size(14.dp)
                            )
                        } else if (!item.cropPath.isNullOrBlank()) {
                            AsyncImage(
                                model = File(item.cropPath),
                                imageLoader = imageLoader,
                                contentDescription = null,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .size(20.dp)
                                    .clip(CircleShape)
                                    .border(
                                        width = 0.9.dp,
                                        color = if (useBluePill) Color.White.copy(alpha = 0.85f) else Color.White.copy(alpha = 0.35f),
                                        shape = CircleShape
                                    )
                            )
                        } else {
                            Icon(
                                imageVector = Icons.Rounded.Person,
                                contentDescription = null,
                                tint = if (useBluePill) Color.White else Color.White.copy(alpha = 0.78f),
                                modifier = Modifier.size(14.dp)
                            )
                        }
                        Text(
                            text = if (isScanningThis) "Scanning…" else item.displayName,
                            color = when {
                                useBluePill -> Color.White
                                item.isNamed -> Color.White.copy(alpha = 0.94f)
                                else -> Color.White.copy(alpha = 0.78f)
                            },
                            fontSize = 12.sp,
                            fontWeight = when {
                                useBluePill -> FontWeight.Bold
                                item.isNamed -> FontWeight.SemiBold
                                else -> FontWeight.Medium
                            },
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }
        }

        Row(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 10.dp, vertical = 12.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Box(
                modifier = Modifier
                    .weight(1f)
                    .widthIn(min = 0.dp),
                contentAlignment = Alignment.CenterStart
            ) {
                Surface(
                    shape = RoundedCornerShape(50),
                    color = Color(0xCC14161B),
                    modifier = Modifier.border(0.8.dp, Color.White.copy(alpha = 0.22f), RoundedCornerShape(50))
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp)
                    ) {
                        if (isBusyScanning || scanningTapNorm != null || scanningFaceId != null) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(14.dp),
                                strokeWidth = 2.dp,
                                color = Color.White
                            )
                        } else {
                            Icon(
                                imageVector = Icons.Rounded.Face,
                                contentDescription = null,
                                tint = Color.White,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                        val countLabel = when {
                            isAddBoxMode && adjustingBox == null -> "Tap or draw a square"
                            isAddBoxMode && adjustingBox != null -> "Adjust square · Tap Link"
                            adjustingBox != null -> "Drag box over face"
                            isRescanningPhoto -> "Rescanning…"
                            isInitialScanningPhoto -> "Scanning…"
                            scanningTapNorm != null -> "Scanning…"
                            scanningFaceId != null -> "Scanning…"
                            faces.isEmpty() -> "No faces yet"
                            faces.size == 1 -> "1 detected"
                            else -> "${faces.size} detected"
                        }
                        Text(
                            text = countLabel,
                            color = Color.White,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }

            if (!isBoxEditorActive) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    if (zoomState != null && zoomState.value.scale > 1.05f) {
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color(0xCC1B2B45),
                            modifier = Modifier
                                .border(0.8.dp, Color(0xFF72B5FF).copy(alpha = 0.72f), RoundedCornerShape(50))
                                .clip(RoundedCornerShape(50))
                                .clickable {
                                    coroutineScope.launch {
                                        zoomState.animateTo()
                                        onZoomStateChanged(false)
                                    }
                                }
                        ) {
                            Text(
                                text = "${"%.1f".format(zoomState.value.scale)}×",
                                color = Color.White,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier.padding(horizontal = 9.dp, vertical = 7.dp)
                            )
                        }
                    }
                    if (hasMotionPhoto) {
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color(0xCC14161B),
                            modifier = Modifier
                                .border(0.8.dp, Color.White.copy(alpha = 0.22f), RoundedCornerShape(50))
                                .clip(RoundedCornerShape(50))
                                .clickable {
                                    onDismiss()
                                    onPlayMotionPhoto()
                                }
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 9.dp, vertical = 7.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.MotionPhotosOn,
                                    contentDescription = "Play Motion Photo",
                                    tint = Color.White,
                                    modifier = Modifier.size(15.dp)
                                )
                            }
                        }
                    }

                    if (onSwitchToLiveText != null) {
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color(0xCC14161B),
                            modifier = Modifier
                                .border(0.8.dp, Color.White.copy(alpha = 0.22f), RoundedCornerShape(50))
                                .clip(RoundedCornerShape(50))
                                .clickable(enabled = !isBusyScanning && scanningFaceId == null && scanningTapNorm == null) {
                                    onSwitchToLiveText()
                                }
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 9.dp, vertical = 7.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(3.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.TextFields,
                                    contentDescription = "Select text in photo",
                                    tint = Color.White,
                                    modifier = Modifier.size(15.dp)
                                )
                            }
                        }
                    }

                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color(0xCC14161B),
                        modifier = Modifier
                            .border(0.8.dp, Color.White.copy(alpha = 0.22f), RoundedCornerShape(50))
                            .clip(RoundedCornerShape(50))
                            .clickable(enabled = !isBusyScanning && scanningFaceId == null && scanningTapNorm == null) {
                                onStartAddFaceBox()
                            }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Add,
                                contentDescription = "Add face box",
                                tint = Color.White,
                                modifier = Modifier.size(15.dp)
                            )
                            Text(
                                text = "Add",
                                color = Color.White,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Clip
                            )
                        }
                    }

                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color(0xCC14161B),
                        modifier = Modifier
                            .border(0.8.dp, Color.White.copy(alpha = 0.22f), RoundedCornerShape(50))
                            .clip(RoundedCornerShape(50))
                            .clickable(enabled = !isBusyScanning && scanningFaceId == null && scanningTapNorm == null) {
                                onRescanWholePhoto()
                            }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Refresh,
                                contentDescription = "Rescan photo",
                                tint = Color.White,
                                modifier = Modifier.size(15.dp)
                            )
                            Text(
                                text = "Rescan",
                                color = Color.White,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Clip
                            )
                        }
                    }

                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color.White.copy(alpha = 0.92f),
                        modifier = Modifier
                            .clip(RoundedCornerShape(50))
                            .clickable { onDismiss() }
                    ) {
                        Text(
                            text = "Done",
                            color = Color(0xFF111317),
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Clip,
                            modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp)
                        )
                    }
                }
            }
        }

        // 4. Floating Bottom Controls (Adjust Box Controls OR Standard Hint & Manual Tag Chips)
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 16.dp, vertical = 16.dp)
                .pointerInput(Unit) { detectTapGestures { } },
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (isBoxEditorActive) {
                if (adjustingBox == null) {
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color(0xD916181D),
                            modifier = Modifier
                                .border(0.8.dp, Color.White.copy(alpha = 0.24f), RoundedCornerShape(50))
                                .clip(RoundedCornerShape(50))
                                .clickable { onCancelAdjustBox() }
                        ) {
                            Text(
                                text = "Cancel",
                                color = Color.White,
                                fontSize = 13.sp,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 9.dp)
                            )
                        }
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color(0xBF121418),
                            modifier = Modifier.border(0.7.dp, Color.White.copy(alpha = 0.16f), RoundedCornerShape(50))
                        ) {
                            Text(
                                text = "Tap anywhere or drag to draw a square",
                                color = Color.White.copy(alpha = 0.90f),
                                fontSize = 12.sp,
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 9.dp)
                            )
                        }
                    }
                } else {
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color(0xD916181D),
                            modifier = Modifier
                                .border(0.8.dp, Color.White.copy(alpha = 0.24f), RoundedCornerShape(50))
                                .clip(RoundedCornerShape(50))
                                .clickable { onCancelAdjustBox() }
                        ) {
                            Text(
                                text = "Cancel",
                                color = Color.White,
                                fontSize = 13.sp,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 9.dp)
                            )
                        }

                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color(0xD916181D),
                            modifier = Modifier
                                .border(0.8.dp, Color.White.copy(alpha = 0.24f), RoundedCornerShape(50))
                                .clip(RoundedCornerShape(50))
                                .clickable {
                                    onAdjustingBoxChanged(FaceOverlayGeometry.scaleBoxCentered(adjustingBox, 0.82f))
                                }
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Remove,
                                contentDescription = "Smaller box",
                                tint = Color.White,
                                modifier = Modifier
                                    .padding(horizontal = 11.dp, vertical = 8.dp)
                                    .size(18.dp)
                            )
                        }

                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color(0xD916181D),
                            modifier = Modifier
                                .border(0.8.dp, Color.White.copy(alpha = 0.24f), RoundedCornerShape(50))
                                .clip(RoundedCornerShape(50))
                                .clickable {
                                    onAdjustingBoxChanged(FaceOverlayGeometry.scaleBoxCentered(adjustingBox, 1.22f))
                                }
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Add,
                                contentDescription = "Larger box",
                                tint = Color.White,
                                modifier = Modifier
                                    .padding(horizontal = 11.dp, vertical = 8.dp)
                                    .size(18.dp)
                            )
                        }

                        Surface(
                            shape = RoundedCornerShape(50),
                            color = cyanHighlight,
                            modifier = Modifier
                                .clip(RoundedCornerShape(50))
                                .clickable { onConfirmAdjustedBox(adjustingBox) }
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 16.dp, vertical = 9.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.AutoAwesome,
                                    contentDescription = null,
                                    tint = Color(0xFF0A141A),
                                    modifier = Modifier.size(16.dp)
                                )
                                Text(
                                    text = if (isAddBoxMode) "Link" else "Scan & Link",
                                    color = Color(0xFF0A141A),
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.Bold
                                )
                            }
                        }
                    }
                }
            } else {
                if (useGroupLayout) {
                    GroupFaceStrip(
                        faces = orderedGroupFaces,
                        listState = stripListState,
                        selectedFaceId = highlightedGroupFaceId,
                        focusedFaceIds = setOfNotNull(activeFaceId, scanningFaceId),
                        albumFaceIds = albumFaceIds,
                        enabled = !isBusyScanning && scanningFaceId == null && scanningTapNorm == null,
                        onTapFace = { face ->
                            requestedGroupFaceId = face.faceId
                            onTapExistingFace(face)
                        }
                    )
                }
                if (manualTagFaces.isNotEmpty()) {
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        for (tag in manualTagFaces) {
                            Surface(
                                shape = RoundedCornerShape(50),
                                color = Color(0xD916181D),
                                modifier = Modifier
                                    .border(0.8.dp, Color.White.copy(alpha = 0.28f), RoundedCornerShape(50))
                                    .clip(RoundedCornerShape(50))
                                    .clickable { onTapExistingFace(tag) }
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 6.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(5.dp)
                                ) {
                                    Icon(
                                        imageVector = if (tag.isPet) Icons.Rounded.Pets else Icons.Rounded.Person,
                                        contentDescription = null,
                                        tint = if (tag.isPet) petAccent else Color.White,
                                        modifier = Modifier.size(14.dp)
                                    )
                                    Text(
                                        text = tag.displayName,
                                        color = Color.White,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.SemiBold
                                    )
                                }
                            }
                        }
                    }
                }

                Surface(
                    shape = RoundedCornerShape(50),
                    color = Color(0xBF121418),
                    modifier = Modifier.border(0.7.dp, Color.White.copy(alpha = 0.16f), RoundedCornerShape(50))
                ) {
                    Text(
                        text = if (useGroupLayout) "Tap a thumbnail to relink · Tap a missed face to scan" else
                            "Tap a face to relink · Tap anywhere to scan missed",
                        color = Color.White.copy(alpha = 0.88f),
                        fontSize = 11.5.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
                    )
                }
            }
        }
    }
}

@Composable
private fun GroupFaceStrip(
    faces: List<OverlayFaceItem>,
    listState: LazyListState,
    selectedFaceId: String?,
    focusedFaceIds: Set<String>,
    albumFaceIds: Set<String>,
    enabled: Boolean,
    onTapFace: (OverlayFaceItem) -> Unit
) {
    val imageLoader = LocalGalleryImageLoader.current
    val snapFling = rememberSnapFlingBehavior(lazyListState = listState)
    val activeFace = remember(faces, selectedFaceId, focusedFaceIds) {
        faces.firstOrNull { it.faceId == selectedFaceId }
            ?: faces.firstOrNull { it.faceId in focusedFaceIds }
    }

    Column(
        modifier = Modifier.fillMaxWidth(),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        // Center indicator arrow & focused name pill pointing directly to the middle avatar slot
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(3.dp)
        ) {
            if (activeFace != null) {
                Surface(
                    shape = RoundedCornerShape(50),
                    color = Color(0xEA202124),
                    modifier = Modifier.border(0.9.dp, Color.White.copy(alpha = 0.72f), RoundedCornerShape(50))
                ) {
                    Text(
                        text = activeFace.displayName,
                        color = Color.White,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp)
                    )
                }
            }
            Canvas(modifier = Modifier.size(width = 16.dp, height = 9.dp)) {
                val tri = Path().apply {
                    moveTo(0f, 0f)
                    lineTo(size.width, 0f)
                    lineTo(size.width * 0.5f, size.height)
                    close()
                }
                drawPath(path = tri, color = Color.White)
            }
        }

        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(18.dp),
            color = Color(0xF0171A20)
        ) {
            BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
                val itemWidth = 54.dp
                val centerSidePadding = ((maxWidth - itemWidth) / 2f).coerceAtLeast(0.dp)
                LazyRow(
                    modifier = Modifier.fillMaxWidth(),
                    state = listState,
                    flingBehavior = snapFling,
                    contentPadding = PaddingValues(horizontal = centerSidePadding, vertical = 8.dp),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    items(faces, key = { it.faceId }) { face ->
                        val isSelected = face.faceId == selectedFaceId
                        val isAlbumFace = face.faceId in albumFaceIds
                        val focused = isSelected || isAlbumFace || face.faceId in focusedFaceIds
                        val avatarScale = if (isSelected) 1.12f else 0.94f
                        Column(
                            modifier = Modifier
                                .width(itemWidth)
                                .semantics { selected = isSelected }
                                .clip(RoundedCornerShape(12.dp))
                                .clickable(enabled = enabled, onClickLabel = "Relink ${face.displayName}") {
                                    onTapFace(face)
                                }
                                .padding(vertical = 3.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            val thumbnail = Modifier
                                .size(44.dp)
                                .graphicsLayer {
                                    scaleX = avatarScale
                                    scaleY = avatarScale
                                    alpha = if (focused) 1f else 0.78f
                                }
                                .clip(CircleShape)
                                .border(
                                    if (isSelected) 2.2.dp else 1.dp,
                                    when {
                                        isSelected -> Color.White
                                        isAlbumFace -> Color(0xFF5FA8FF)
                                        else -> Color.White.copy(alpha = 0.24f)
                                    },
                                    CircleShape
                                )
                            Box(thumbnail.background(Color(0xFF282D36)), contentAlignment = Alignment.Center) {
                                Icon(
                                    imageVector = if (face.isPet) Icons.Rounded.Pets else Icons.Rounded.Person,
                                    contentDescription = face.displayName,
                                    tint = Color.White,
                                    modifier = Modifier.size(20.dp)
                                )
                                val cropPath = face.cropPath
                                if (!cropPath.isNullOrBlank()) {
                                    AsyncImage(
                                        model = File(cropPath),
                                        imageLoader = imageLoader,
                                        contentDescription = null,
                                        contentScale = ContentScale.Crop,
                                        modifier = Modifier.matchParentSize()
                                    )
                                }
                            }
                            if (face.isNamed) {
                                Text(
                                    text = face.displayName,
                                    color = Color.White,
                                    fontSize = 10.sp,
                                    fontWeight = if (focused) FontWeight.SemiBold else FontWeight.Normal,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun FaceRescanLinkBottomSheet(
    scanResult: TargetedFaceScanResult,
    allPersons: List<PersonClusterEntity>,
    onLinkToExistingPerson: (personId: String) -> Unit,
    onCreateAndLinkPerson: (name: String, entityKind: String) -> Unit,
    onAdjustBox: () -> Unit,
    onOpenPersonAlbum: ((personId: String) -> Unit)?,
    onRemoveDetection: ((faceId: String) -> Unit)?,
    onIgnoreSimilar: ((faceId: String) -> Unit)? = null,
    onMarkAsBystander: ((faceId: String) -> Unit)? = null,
    onDismiss: () -> Unit
) {
    val imageLoader = LocalGalleryImageLoader.current
    var searchText by remember(scanResult.existingFaceId, scanResult.box) { mutableStateOf("") }
    var selectedNewKind by remember(scanResult.entityKind) { mutableStateOf(scanResult.entityKind) }

    val currentPerson = remember(scanResult.currentPersonId, allPersons) {
        scanResult.currentPersonId?.let { cid -> allPersons.firstOrNull { it.personId == cid } }
    }
    val topAiMatches = remember(scanResult.rankedMatches) {
        scanResult.rankedMatches.filter { it.similarity >= 0.36f }.take(6)
    }
    val topMatchIds = remember(topAiMatches) { topAiMatches.mapTo(HashSet()) { it.personId } }

    val filteredOthers = remember(allPersons, searchText, topMatchIds, scanResult.entityKind) {
        val q = searchText.trim().lowercase()
        allPersons
            .filterNot { it.isHidden }
            .filter { p ->
                if (q.isNotEmpty()) {
                    p.name.lowercase().contains(q) ||
                        (p.isPet && PetRecognitionEngine.PetSpecies.labelForEntityKind(p.entityKind).lowercase().contains(q))
                } else {
                    p.personId !in topMatchIds
                }
            }
            .sortedWith(
                compareBy<PersonClusterEntity> { if (it.isPet == scanResult.isPet) 0 else 1 }
                    .thenByDescending { it.isFavorite }
                    .thenBy { if (it.name.isNotBlank()) 0 else 1 }
                    .thenByDescending { it.sampleCount }
                    .thenBy { it.name.lowercase() }
            )
    }

    val canLink = scanResult.canLink

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        containerColor = MaterialTheme.colorScheme.surfaceContainer,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)
    ) {
        if (!canLink) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 24.dp)
                    .padding(bottom = 24.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Box(
                    modifier = Modifier
                        .size(56.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.errorContainer),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Rounded.ErrorOutline,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onErrorContainer,
                        modifier = Modifier.size(30.dp)
                    )
                }
                Text(
                    text = "No face or pet detected",
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold)
                )
                Text(
                    text = "Couldn't detect a clear face or pet in that spot. Tap directly on a face or adjust the search box to scan again.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp, Alignment.End),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    TextButton(onClick = onDismiss) {
                        Text("Close")
                    }
                    Button(onClick = onAdjustBox) {
                        Icon(
                            imageVector = Icons.Rounded.CropFree,
                            contentDescription = null,
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(Modifier.width(6.dp))
                        Text("Adjust & retry", fontWeight = FontWeight.SemiBold)
                    }
                }
            }
            return@ModalBottomSheet
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp)
                .padding(bottom = 20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Header with freshly rescanned crop preview + quick actions
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(62.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.surfaceContainerHigh)
                        .border(2.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.75f), CircleShape),
                    contentAlignment = Alignment.Center
                ) {
                    if (!scanResult.cropPath.isNullOrBlank()) {
                        AsyncImage(
                            model = File(scanResult.cropPath),
                            imageLoader = imageLoader,
                            contentDescription = "Detected face",
                            contentScale = ContentScale.Crop,
                            modifier = Modifier.fillMaxSize()
                        )
                    } else {
                        Icon(
                            imageVector = if (scanResult.isPet) Icons.Rounded.Pets else Icons.Rounded.Face,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(30.dp)
                        )
                    }
                }

                Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                    Text(
                        text = if (currentPerson != null) {
                            currentPerson.name.ifBlank {
                                if (currentPerson.isPet) {
                                    PetRecognitionEngine.PetSpecies.labelForEntityKind(currentPerson.entityKind)
                                } else {
                                    "Unnamed person"
                                }
                            }
                        } else if (scanResult.isManualBoxSelection && !scanResult.foundByDetector) {
                            "Link selected square"
                        } else if (scanResult.isPet) {
                            "Link detected pet"
                        } else {
                            "Link detected face"
                        },
                        style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = scanResult.statusLabel,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 2
                    )
                }

                Row(verticalAlignment = Alignment.CenterVertically) {
                    TextButton(
                        onClick = onAdjustBox,
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.CropFree,
                            contentDescription = "Adjust box",
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(Modifier.width(4.dp))
                        Text("Adjust", fontWeight = FontWeight.SemiBold)
                    }
                    if (currentPerson != null && onOpenPersonAlbum != null) {
                        TextButton(
                            onClick = { onOpenPersonAlbum(currentPerson.personId) },
                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)
                        ) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Rounded.OpenInNew,
                                contentDescription = "Open album",
                                modifier = Modifier.size(16.dp)
                            )
                            Spacer(Modifier.width(4.dp))
                            Text("Album", fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
            }

            // Search / Create input
            OutlinedTextField(
                value = searchText,
                onValueChange = { searchText = it },
                singleLine = true,
                shape = RoundedCornerShape(16.dp),
                leadingIcon = {
                    Icon(Icons.Rounded.Search, contentDescription = null, modifier = Modifier.size(18.dp))
                },
                trailingIcon = if (searchText.isNotEmpty()) {
                    {
                        Icon(
                            imageVector = Icons.Rounded.Close,
                            contentDescription = "Clear",
                            modifier = Modifier
                                .size(18.dp)
                                .clickable { searchText = "" }
                        )
                    }
                } else null,
                placeholder = { Text("Search people/pets or type new name…") },
                modifier = Modifier.fillMaxWidth()
            )

            // Create brand-new person/pet directly from typed name
            val trimmed = searchText.trim()
            if (trimmed.isNotEmpty()) {
                val kindOptions = buildList {
                    add(PersonClusterEntity.KIND_HUMAN to "Person")
                    PetRecognitionEngine.PetSpecies.entries.forEach { sp ->
                        add(sp.entityKind to sp.displayLabel)
                    }
                }
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        for ((kindKey, kindLabel) in kindOptions) {
                            FilterChip(
                                selected = selectedNewKind == kindKey,
                                onClick = { selectedNewKind = kindKey },
                                label = { Text(kindLabel, fontSize = 12.sp) }
                            )
                        }
                    }
                    Surface(
                        shape = RoundedCornerShape(16.dp),
                        color = MaterialTheme.colorScheme.primaryContainer,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(16.dp))
                            .clickable { onCreateAndLinkPerson(trimmed, selectedNewKind) }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Add,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onPrimaryContainer
                            )
                            Text(
                                text = "Create & link \"$trimmed\"",
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.onPrimaryContainer
                            )
                        }
                    }
                }
            }

            // Ranked AI Matches + All People/Pets List
            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 320.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                if (trimmed.isEmpty() && topAiMatches.isNotEmpty()) {
                    item(key = "header_ai_matches") {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.padding(top = 2.dp, bottom = 2.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.AutoAwesome,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(15.dp)
                            )
                            Text(
                                text = if (scanResult.foundByDetector) "Best AI matches" else "Suggested matches (preview)",
                                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.primary
                            )
                        }
                    }
                    items(topAiMatches, key = { "ai_${it.personId}" }) { match ->
                        CandidatePersonLinkRow(
                            title = match.displayTitle,
                            subtitle = if (match.isPet) {
                                "${PetRecognitionEngine.PetSpecies.labelForEntityKind(match.entityKind)} · ${match.photoCount} photos"
                            } else {
                                "${match.photoCount} photos"
                            },
                            cropPath = match.coverCropPath,
                            isPet = match.isPet,
                            isCurrent = match.personId == scanResult.currentPersonId,
                            similarity = match.similarity,
                            onClick = { onLinkToExistingPerson(match.personId) }
                        )
                    }
                    if (filteredOthers.isNotEmpty()) {
                        item(key = "header_all_others") {
                            Text(
                                text = "All people & pets",
                                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.padding(top = 8.dp, bottom = 2.dp)
                            )
                        }
                    }
                }

                items(filteredOthers, key = { "all_${it.personId}" }) { person ->
                    CandidatePersonLinkRow(
                        title = person.name.ifBlank {
                            if (person.isPet) {
                                PetRecognitionEngine.PetSpecies.labelForEntityKind(person.entityKind)
                            } else {
                                "Unnamed"
                            }
                        },
                        subtitle = if (person.isPet) {
                            "${PetRecognitionEngine.PetSpecies.labelForEntityKind(person.entityKind)} · ${person.sampleCount} photos"
                        } else {
                            "${person.sampleCount} photos"
                        },
                        cropPath = person.coverCropPath,
                        isPet = person.isPet,
                        isCurrent = person.personId == scanResult.currentPersonId,
                        similarity = null,
                        onClick = { onLinkToExistingPerson(person.personId) }
                    )
                }
            }

            // Optional "Bystander / Not a face / Remove" footer for existing boxes
            val existingId = scanResult.existingFaceId
            if (existingId != null && (onRemoveDetection != null || onIgnoreSimilar != null || (!scanResult.isPet && onMarkAsBystander != null))) {
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f))
                if (!scanResult.isPet && onMarkAsBystander != null) {
                    Surface(
                        shape = RoundedCornerShape(14.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.72f),
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(14.dp))
                            .clickable { onMarkAsBystander(existingId) }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Person,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(18.dp)
                            )
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "Bystander · ignore in this photo",
                                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onSurface
                                )
                                Text(
                                    text = "Moves out of People and teaches the AI to ignore similar passersby",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 2
                                )
                            }
                        }
                    }
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    if (onIgnoreSimilar != null) {
                        TextButton(
                            onClick = { onIgnoreSimilar(existingId) }
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Block,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(16.dp)
                            )
                            Spacer(Modifier.width(5.dp))
                            Text(
                                text = if (scanResult.isPet) "Not a pet · Ignore similar" else "Not a face · Ignore similar",
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                fontWeight = FontWeight.Medium,
                                maxLines = 1
                            )
                        }
                    } else {
                        Spacer(Modifier.width(1.dp))
                    }
                    if (onRemoveDetection != null) {
                        TextButton(
                            onClick = { onRemoveDetection(existingId) }
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.DeleteOutline,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.error,
                                modifier = Modifier.size(17.dp)
                            )
                            Spacer(Modifier.width(5.dp))
                            Text(
                                text = "Remove",
                                color = MaterialTheme.colorScheme.error,
                                fontWeight = FontWeight.Medium
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun CandidatePersonLinkRow(
    title: String,
    subtitle: String,
    cropPath: String?,
    isPet: Boolean,
    isCurrent: Boolean,
    similarity: Float?,
    onClick: () -> Unit
) {
    val imageLoader = LocalGalleryImageLoader.current
    Surface(
        shape = RoundedCornerShape(16.dp),
        color = if (isCurrent) {
            MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.65f)
        } else {
            MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.62f)
        },
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .clickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(42.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.surfaceContainerHighest),
                contentAlignment = Alignment.Center
            ) {
                if (!cropPath.isNullOrBlank()) {
                    AsyncImage(
                        model = File(cropPath),
                        imageLoader = imageLoader,
                        contentDescription = null,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize()
                    )
                } else {
                    Icon(
                        imageVector = if (isPet) Icons.Rounded.Pets else Icons.Rounded.Person,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.size(20.dp)
                    )
                }
            }

            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.bodyLarge.copy(fontWeight = FontWeight.SemiBold),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1
                )
            }

            if (isCurrent) {
                Surface(
                    shape = RoundedCornerShape(50),
                    color = MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(3.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Check,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(13.dp)
                        )
                        Text(
                            text = "Linked",
                            fontSize = 11.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.primary
                        )
                    }
                }
            } else if (similarity != null && similarity > 0.35f) {
                val pct = (similarity * 100f).roundToInt().coerceIn(36, 99)
                Surface(
                    shape = RoundedCornerShape(50),
                    color = if (pct >= 62) {
                        MaterialTheme.colorScheme.primary.copy(alpha = 0.18f)
                    } else {
                        MaterialTheme.colorScheme.surfaceContainerHighest
                    }
                ) {
                    Text(
                        text = "$pct%",
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.Bold,
                        color = if (pct >= 62) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp)
                    )
                }
            }
        }
    }
}
