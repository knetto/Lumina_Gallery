package com.luminagallery.drive.ui.screens.viewer

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.OpenInBrowser
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.SelectAll
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.TextFields
import androidx.compose.material3.Icon
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminagallery.drive.data.repository.LiveTextLine
import com.luminagallery.drive.data.repository.LiveTextResult
import com.luminagallery.drive.data.repository.LiveTextWord
import com.luminagallery.drive.ui.components.OneUiMotion
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Pure-Kotlin geometry & selection math for Google Lens / Samsung Gallery-style Live Text
 * overlays directly on photos. Android-view-free so every invariant is covered by JVM unit tests.
 */
object LiveTextGeometry {

    enum class SelectionDragMode {
        START_HANDLE,
        END_HANDLE,
        SWEEP_SELECT
    }

    fun mapWordToScreen(word: LiveTextWord, imageRect: Rect): Rect = Rect(
        left = imageRect.left + word.left * imageRect.width,
        top = imageRect.top + word.top * imageRect.height,
        right = imageRect.left + word.right * imageRect.width,
        bottom = imageRect.top + word.bottom * imageRect.height
    )

    fun mapLineToScreen(line: LiveTextLine, imageRect: Rect): Rect = Rect(
        left = imageRect.left + line.left * imageRect.width,
        top = imageRect.top + line.top * imageRect.height,
        right = imageRect.left + line.right * imageRect.width,
        bottom = imageRect.top + line.bottom * imageRect.height
    )

    /**
     * Hit-tests [screenPoint] against recognized words inside [imageRect], returning the best
     * matching word index (preferring direct containment, then nearest within [paddingPx]).
     */
    fun hitTestWord(
        screenPoint: Offset,
        words: List<LiveTextWord>,
        imageRect: Rect,
        paddingPx: Float
    ): Int? {
        if (words.isEmpty() || imageRect.width <= 1f || imageRect.height <= 1f) return null
        var bestDirectIdx: Int? = null
        var bestDirectDist = Float.POSITIVE_INFINITY
        var bestNearIdx: Int? = null
        var bestNearDist = Float.POSITIVE_INFINITY

        for (i in words.indices) {
            val r = mapWordToScreen(words[i], imageRect)
            if (screenPoint.x in r.left..r.right && screenPoint.y in r.top..r.bottom) {
                val d = hypot((screenPoint.x - r.center.x).toDouble(), (screenPoint.y - r.center.y).toDouble()).toFloat()
                if (d < bestDirectDist) {
                    bestDirectDist = d
                    bestDirectIdx = i
                }
                continue
            }
            if (screenPoint.x in (r.left - paddingPx)..(r.right + paddingPx) &&
                screenPoint.y in (r.top - paddingPx)..(r.bottom + paddingPx)
            ) {
                val dx = when {
                    screenPoint.x < r.left -> r.left - screenPoint.x
                    screenPoint.x > r.right -> screenPoint.x - r.right
                    else -> 0f
                }
                val dy = when {
                    screenPoint.y < r.top -> r.top - screenPoint.y
                    screenPoint.y > r.bottom -> screenPoint.y - r.bottom
                    else -> 0f
                }
                val edgeDist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                if (edgeDist <= paddingPx && edgeDist < bestNearDist) {
                    bestNearDist = edgeDist
                    bestNearIdx = i
                }
            }
        }
        return bestDirectIdx ?: bestNearIdx
    }

    /**
     * Resolves the natural reading-order word closest to [screenPoint] while dragging across lines
     * or moving selection handles (weights vertical band distance 2.6× heavier than horizontal so
     * dragging across a line stays cleanly on that line until crossing vertically).
     */
    fun findNearestWordForDrag(
        screenPoint: Offset,
        words: List<LiveTextWord>,
        imageRect: Rect
    ): Int? {
        if (words.isEmpty() || imageRect.width <= 1f || imageRect.height <= 1f) return null
        var bestIdx = 0
        var bestScore = Float.POSITIVE_INFINITY
        for (i in words.indices) {
            val r = mapWordToScreen(words[i], imageRect)
            val dx = when {
                screenPoint.x < r.left -> r.left - screenPoint.x
                screenPoint.x > r.right -> screenPoint.x - r.right
                else -> 0f
            }
            val dy = when {
                screenPoint.y < r.top -> r.top - screenPoint.y
                screenPoint.y > r.bottom -> screenPoint.y - r.bottom
                else -> 0f
            }
            val score = dx + dy * 2.6f
            if (score < bestScore) {
                bestScore = score
                bestIdx = i
            }
        }
        return bestIdx
    }

    /**
     * Computes exact screen centers for the bottom-left start teardrop handle and bottom-right
     * end teardrop handle anchored to the first and last selected words.
     */
    fun computeHandleCenters(
        firstWordRect: Rect,
        lastWordRect: Rect,
        handleOffsetPx: Float
    ): Pair<Offset, Offset> {
        val startHandle = Offset(firstWordRect.left - handleOffsetPx * 0.45f, firstWordRect.bottom + handleOffsetPx)
        val endHandle = Offset(lastWordRect.right + handleOffsetPx * 0.45f, lastWordRect.bottom + handleOffsetPx)
        return startHandle to endHandle
    }

    fun hitTestSelectionHandle(
        point: Offset,
        startHandleCenter: Offset,
        endHandleCenter: Offset,
        hitRadiusPx: Float
    ): SelectionDragMode? {
        val dStart = hypot((point.x - startHandleCenter.x).toDouble(), (point.y - startHandleCenter.y).toDouble()).toFloat()
        val dEnd = hypot((point.x - endHandleCenter.x).toDouble(), (point.y - endHandleCenter.y).toDouble()).toFloat()
        val hitStart = dStart <= hitRadiusPx
        val hitEnd = dEnd <= hitRadiusPx
        return when {
            hitStart && hitEnd -> if (dStart <= dEnd) SelectionDragMode.START_HANDLE else SelectionDragMode.END_HANDLE
            hitStart -> SelectionDragMode.START_HANDLE
            hitEnd -> SelectionDragMode.END_HANDLE
            else -> null
        }
    }

    /**
     * Builds clean copyable text from [words] within [range], joining same-line words with spaces,
     * consecutive lines in the same paragraph with `\n`, and separate blocks with `\n\n`.
     */
    fun buildSelectedText(words: List<LiveTextWord>, range: IntRange): String {
        if (words.isEmpty()) return ""
        val lo = min(range.first, range.last).coerceIn(0, words.lastIndex)
        val hi = max(range.first, range.last).coerceIn(lo, words.lastIndex)
        val sb = StringBuilder((hi - lo + 1) * 7)
        var prevLine = -1
        var prevBlock = -1
        for (i in lo..hi) {
            val w = words[i]
            if (prevLine >= 0) {
                when {
                    w.blockIndex != prevBlock -> sb.append("\n\n")
                    w.lineIndex != prevLine -> sb.append('\n')
                    else -> sb.append(' ')
                }
            }
            sb.append(w.text)
            prevLine = w.lineIndex
            prevBlock = w.blockIndex
        }
        return sb.toString().trim()
    }

    private val URL_REGEX = Regex(
        pattern = """((https?://|www\.)[^\s<>()\[\]{}"']+)""",
        option = RegexOption.IGNORE_CASE
    )

    /** Extracts a clickable URL (normalizing `www.` to `https://www.`) if present in [text]. */
    fun extractFirstUrl(text: String): String? {
        val match = URL_REGEX.find(text)?.value?.trimEnd('.', ',', ';', ':', ')', ']', '!', '?') ?: return null
        if (match.length < 5) return null
        return if (match.startsWith("http://", ignoreCase = true) || match.startsWith("https://", ignoreCase = true)) {
            match
        } else {
            "https://$match"
        }
    }
}

/**
 * Samsung Gallery / Google Lens-style in-image Live Text selection overlay:
 *  - Highlights every recognized line directly over its exact location & angle on the photo.
 *  - Supports direct tap-to-select-word, tap-again-to-select-line, drag-across-text sweep, and
 *    smooth start/end teardrop selection handles with haptics.
 *  - Shows a floating Copy / Select all / Share / Open-or-Search pill right beside the selection.
 */
@Composable
internal fun ViewerLiveTextOverlay(
    liveText: LiveTextResult,
    initialSelectedWordIndex: Int?,
    imageRect: Rect,
    viewportWidthPx: Float,
    viewportHeightPx: Float,
    onCopyText: (String) -> Unit,
    onShareText: (String) -> Unit,
    onOpenUrl: (String) -> Unit,
    onSearchWeb: (String) -> Unit,
    onSwitchToFaces: (() -> Unit)? = null,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier
) {
    BackHandler(enabled = true) { onDismiss() }

    val density = LocalDensity.current
    val haptic = LocalHapticFeedback.current
    val popAnim = remember { Animatable(0.92f) }
    LaunchedEffect(liveText.itemId) {
        popAnim.animateTo(1f, OneUiMotion.fluidSpring())
    }

    var selectionRange by remember(liveText.itemId, initialSelectedWordIndex) {
        mutableStateOf(
            initialSelectedWordIndex
                ?.takeIf { it in liveText.words.indices }
                ?.let { it..it }
        )
    }

    val latestSelection by rememberUpdatedState(selectionRange)
    val latestWords by rememberUpdatedState(liveText.words)
    val latestLines by rememberUpdatedState(liveText.lines)
    val latestImageRect by rememberUpdatedState(imageRect)
    val latestOnDismiss by rememberUpdatedState(onDismiss)

    val touchPadPx = with(density) { 14.dp.toPx() }
    val handleOffsetPx = with(density) { 12.dp.toPx() }
    val handleRadiusPx = with(density) { 10.dp.toPx() }
    val handleHitRadiusPx = with(density) { 34.dp.toPx() }
    val dragSlopPx = with(density) { 8.dp.toPx() }

    val selectionBlue = Color(0xFF4C9AFF)
    val selectionBorder = Color(0xFF8CC5FF)

    val selectedText = remember(liveText.words, selectionRange) {
        val r = selectionRange ?: return@remember ""
        LiveTextGeometry.buildSelectedText(liveText.words, r)
    }
    val selectedUrl = remember(selectedText) {
        if (selectedText.isNotBlank()) LiveTextGeometry.extractFirstUrl(selectedText) else null
    }

    // Bounding screen rect of active selection for floating action bar positioning
    val selectionBounds = remember(liveText.words, selectionRange, imageRect) {
        val r = selectionRange ?: return@remember null
        if (liveText.words.isEmpty()) return@remember null
        val lo = min(r.first, r.last).coerceIn(0, liveText.words.lastIndex)
        val hi = max(r.first, r.last).coerceIn(lo, liveText.words.lastIndex)
        var minL = Float.POSITIVE_INFINITY
        var minT = Float.POSITIVE_INFINITY
        var maxR = Float.NEGATIVE_INFINITY
        var maxB = Float.NEGATIVE_INFINITY
        for (i in lo..hi) {
            val sr = LiveTextGeometry.mapWordToScreen(liveText.words[i], imageRect)
            if (sr.left < minL) minL = sr.left
            if (sr.top < minT) minT = sr.top
            if (sr.right > maxR) maxR = sr.right
            if (sr.bottom > maxB) maxB = sr.bottom
        }
        if (minL.isFinite() && maxR.isFinite()) Rect(minL, minT, maxR, maxB) else null
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = 0.24f))
            .pointerInput(liveText.itemId, imageRect) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val downPos = down.position
                    val words = latestWords
                    val lines = latestLines
                    val curRect = latestImageRect
                    val curSel = latestSelection

                    // 1. Check if user grabbed Start or End teardrop handle first
                    var dragMode: LiveTextGeometry.SelectionDragMode? = null
                    var fixedAnchorIdx: Int? = null
                    if (curSel != null && words.isNotEmpty()) {
                        val lo = min(curSel.first, curSel.last).coerceIn(0, words.lastIndex)
                        val hi = max(curSel.first, curSel.last).coerceIn(lo, words.lastIndex)
                        val firstRect = LiveTextGeometry.mapWordToScreen(words[lo], curRect)
                        val lastRect = LiveTextGeometry.mapWordToScreen(words[hi], curRect)
                        val (startHandle, endHandle) = LiveTextGeometry.computeHandleCenters(
                            firstRect,
                            lastRect,
                            handleOffsetPx
                        )
                        val hitHandle = LiveTextGeometry.hitTestSelectionHandle(
                            point = downPos,
                            startHandleCenter = startHandle,
                            endHandleCenter = endHandle,
                            hitRadiusPx = handleHitRadiusPx
                        )
                        if (hitHandle != null) {
                            dragMode = hitHandle
                            fixedAnchorIdx = if (hitHandle == LiveTextGeometry.SelectionDragMode.START_HANDLE) hi else lo
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            down.consume()
                        }
                    }

                    val downWordIdx = if (dragMode == null) {
                        LiveTextGeometry.hitTestWord(downPos, words, curRect, touchPadPx)
                    } else null

                    var isDragging = dragMode != null
                    var lastAppliedIdx: Int? = downWordIdx

                    while (true) {
                        val event = awaitPointerEvent()
                        val change = event.changes.firstOrNull { it.id == down.id } ?: break
                        if (!change.pressed) {
                            change.consume()
                            break
                        }
                        val pos = change.position
                        if (!isDragging) {
                            val moved = hypot((pos.x - downPos.x).toDouble(), (pos.y - downPos.y).toDouble()).toFloat()
                            if (moved >= dragSlopPx) {
                                isDragging = true
                                dragMode = LiveTextGeometry.SelectionDragMode.SWEEP_SELECT
                                val startIdx = downWordIdx ?: LiveTextGeometry.hitTestWord(pos, words, curRect, touchPadPx * 1.5f)
                                if (startIdx != null) {
                                    fixedAnchorIdx = startIdx
                                    lastAppliedIdx = startIdx
                                    selectionRange = startIdx..startIdx
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                            }
                        }

                        if (isDragging) {
                            change.consume()
                            val anchor = fixedAnchorIdx ?: run {
                                val entered = LiveTextGeometry.hitTestWord(pos, words, curRect, touchPadPx * 1.5f)
                                if (entered != null) {
                                    fixedAnchorIdx = entered
                                    lastAppliedIdx = entered
                                    selectionRange = entered..entered
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                                entered
                            }
                            if (anchor != null) {
                                // Offset finger slightly upward when dragging bottom teardrop handles so the
                                // handle tracks the text line right above the fingertip!
                                val lookupPos = if (dragMode == LiveTextGeometry.SelectionDragMode.START_HANDLE ||
                                    dragMode == LiveTextGeometry.SelectionDragMode.END_HANDLE
                                ) {
                                    Offset(pos.x, pos.y - handleOffsetPx * 1.35f)
                                } else {
                                    pos
                                }
                                val targetIdx = LiveTextGeometry.findNearestWordForDrag(lookupPos, words, curRect)
                                if (targetIdx != null && targetIdx != lastAppliedIdx) {
                                    lastAppliedIdx = targetIdx
                                    val lo = min(anchor, targetIdx)
                                    val hi = max(anchor, targetIdx)
                                    selectionRange = lo..hi
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                            }
                        }
                    }

                    // Simple tap (no drag)
                    if (!isDragging) {
                        if (downWordIdx != null) {
                            val existing = latestSelection
                            if (existing != null && existing.first == downWordIdx && existing.last == downWordIdx) {
                                // Second tap on an already-selected word expands cleanly to the whole line!
                                val wordLineIdx = words.getOrNull(downWordIdx)?.lineIndex
                                val matchingLine = lines.firstOrNull { it.lineIndex == wordLineIdx }
                                if (matchingLine != null) {
                                    selectionRange = matchingLine.firstWordIndex..matchingLine.lastWordIndex
                                }
                            } else {
                                selectionRange = downWordIdx..downWordIdx
                            }
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        } else {
                            if (latestSelection != null) {
                                selectionRange = null
                            } else {
                                latestOnDismiss()
                            }
                        }
                    }
                }
            }
    ) {
        // 1. Highlighted Text Pieces + Continuous Blue Selection + Real Teardrop Handles
        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer {
                    val s = popAnim.value
                    scaleX = s
                    scaleY = s
                }
        ) {
            val linePadX = 3.dp.toPx()
            val linePadY = 2.dp.toPx()
            val lineCorner = 5.dp.toPx()
            val strokePx = 1.1.dp.toPx()

            // A. Soft luminous Google Lens highlights over every detected text line
            for (line in liveText.lines) {
                val r = LiveTextGeometry.mapLineToScreen(line, imageRect)
                if (r.width < 2f || r.height < 2f) continue
                val drawAction = {
                    drawRoundRect(
                        color = Color.White.copy(alpha = 0.22f),
                        topLeft = Offset(r.left - linePadX, r.top - linePadY),
                        size = Size(r.width + linePadX * 2f, r.height + linePadY * 2f),
                        cornerRadius = CornerRadius(lineCorner, lineCorner)
                    )
                    drawRoundRect(
                        color = Color.White.copy(alpha = 0.70f),
                        topLeft = Offset(r.left - linePadX, r.top - linePadY),
                        size = Size(r.width + linePadX * 2f, r.height + linePadY * 2f),
                        cornerRadius = CornerRadius(lineCorner, lineCorner),
                        style = Stroke(width = strokePx)
                    )
                }
                if (abs(line.angleDeg) > 1.5f) {
                    rotate(degrees = line.angleDeg, pivot = r.center) { drawAction() }
                } else {
                    drawAction()
                }
            }

            // B. Active selection highlight merged seamlessly per line + start/end teardrop handles
            val sel = selectionRange
            if (sel != null && liveText.words.isNotEmpty()) {
                val lo = min(sel.first, sel.last).coerceIn(0, liveText.words.lastIndex)
                val hi = max(sel.first, sel.last).coerceIn(lo, liveText.words.lastIndex)

                // Group selected words by line so consecutive words highlight as one smooth continuous span
                var idx = lo
                while (idx <= hi) {
                    val lineId = liveText.words[idx].lineIndex
                    val lineAngle = liveText.words[idx].angleDeg
                    var spanL = Float.POSITIVE_INFINITY
                    var spanT = Float.POSITIVE_INFINITY
                    var spanR = Float.NEGATIVE_INFINITY
                    var spanB = Float.NEGATIVE_INFINITY
                    while (idx <= hi && liveText.words[idx].lineIndex == lineId) {
                        val wr = LiveTextGeometry.mapWordToScreen(liveText.words[idx], imageRect)
                        if (wr.left < spanL) spanL = wr.left
                        if (wr.top < spanT) spanT = wr.top
                        if (wr.right > spanR) spanR = wr.right
                        if (wr.bottom > spanB) spanB = wr.bottom
                        idx++
                    }
                    if (spanL.isFinite() && spanR.isFinite()) {
                        val spanRect = Rect(spanL - linePadX, spanT - linePadY, spanR + linePadX, spanB + linePadY)
                        val drawSpan = {
                            drawRoundRect(
                                color = selectionBlue.copy(alpha = 0.44f),
                                topLeft = spanRect.topLeft,
                                size = spanRect.size,
                                cornerRadius = CornerRadius(lineCorner, lineCorner)
                            )
                            drawRoundRect(
                                color = selectionBorder.copy(alpha = 0.92f),
                                topLeft = spanRect.topLeft,
                                size = spanRect.size,
                                cornerRadius = CornerRadius(lineCorner, lineCorner),
                                style = Stroke(width = 1.4.dp.toPx())
                            )
                        }
                        if (abs(lineAngle) > 1.5f) {
                            rotate(degrees = lineAngle, pivot = spanRect.center) { drawSpan() }
                        } else {
                            drawSpan()
                        }
                    }
                }

                // Caret bars + teardrop selection handles at start and end words
                val firstRect = LiveTextGeometry.mapWordToScreen(liveText.words[lo], imageRect)
                val lastRect = LiveTextGeometry.mapWordToScreen(liveText.words[hi], imageRect)
                val (startCenter, endCenter) = LiveTextGeometry.computeHandleCenters(
                    firstRect,
                    lastRect,
                    handleOffsetPx
                )
                val caretStroke = 2.2.dp.toPx()

                // Start caret + left-leaning teardrop
                drawLine(
                    color = selectionBlue,
                    start = Offset(firstRect.left, firstRect.top - linePadY),
                    end = Offset(firstRect.left, firstRect.bottom + linePadY),
                    strokeWidth = caretStroke
                )
                drawTeardropHandle(
                    tip = Offset(firstRect.left, firstRect.bottom + linePadY),
                    bulbCenter = startCenter,
                    radius = handleRadiusPx,
                    fillColor = selectionBlue
                )

                // End caret + right-leaning teardrop
                drawLine(
                    color = selectionBlue,
                    start = Offset(lastRect.right, lastRect.top - linePadY),
                    end = Offset(lastRect.right, lastRect.bottom + linePadY),
                    strokeWidth = caretStroke
                )
                drawTeardropHandle(
                    tip = Offset(lastRect.right, lastRect.bottom + linePadY),
                    bulbCenter = endCenter,
                    radius = handleRadiusPx,
                    fillColor = selectionBlue
                )
            }
        }

        // 2. Floating Selection Action Toolbar right above (or below) the selected text!
        val selBounds = selectionBounds
        AnimatedVisibility(
            visible = selBounds != null && selectedText.isNotBlank(),
            enter = fadeIn(tween(130)) + scaleIn(tween(140), initialScale = 0.92f),
            exit = fadeOut(tween(100)) + scaleOut(tween(100), targetScale = 0.94f)
        ) {
            if (selBounds != null) {
                val toolbarEstW = with(density) { 296.dp.toPx() }
                val toolbarH = with(density) { 46.dp.toPx() }
                val topSafe = with(density) { 96.dp.toPx() }
                val bottomSafe = with(density) { 96.dp.toPx() }
                val gap = with(density) { 18.dp.toPx() }
                val handleClearance = with(density) { 30.dp.toPx() }

                val preferAboveY = selBounds.top - toolbarH - gap
                val belowY = selBounds.bottom + handleClearance + gap
                val resolvedY = when {
                    preferAboveY >= topSafe -> preferAboveY
                    belowY + toolbarH <= viewportHeightPx - bottomSafe -> belowY
                    else -> (viewportHeightPx - bottomSafe - toolbarH).coerceAtLeast(topSafe)
                }
                val resolvedX = (selBounds.center.x - toolbarEstW * 0.5f)
                    .coerceIn(with(density) { 12.dp.toPx() }, (viewportWidthPx - toolbarEstW - with(density) { 12.dp.toPx() }).coerceAtLeast(12f))

                Surface(
                    shape = RoundedCornerShape(50),
                    color = Color(0xEB15181F),
                    shadowElevation = 10.dp,
                    modifier = Modifier
                        .offset { IntOffset(resolvedX.roundToInt(), resolvedY.roundToInt()) }
                        .border(0.9.dp, Color.White.copy(alpha = 0.24f), RoundedCornerShape(50))
                ) {
                    Row(
                        modifier = Modifier
                            .horizontalScroll(rememberScrollState())
                            .padding(horizontal = 6.dp, vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(2.dp)
                    ) {
                        LiveTextActionChip(
                            icon = Icons.Rounded.ContentCopy,
                            label = "Copy",
                            highlighted = true,
                            onClick = { onCopyText(selectedText) }
                        )
                        LiveTextActionChip(
                            icon = Icons.Rounded.SelectAll,
                            label = "All",
                            onClick = {
                                if (liveText.words.isNotEmpty()) {
                                    selectionRange = 0..liveText.words.lastIndex
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                            }
                        )
                        LiveTextActionChip(
                            icon = Icons.Rounded.Share,
                            label = "Share",
                            onClick = { onShareText(selectedText) }
                        )
                        if (selectedUrl != null) {
                            LiveTextActionChip(
                                icon = Icons.Rounded.OpenInBrowser,
                                label = "Open",
                                onClick = { onOpenUrl(selectedUrl) }
                            )
                        } else {
                            LiveTextActionChip(
                                icon = Icons.Rounded.Search,
                                label = "Search",
                                onClick = { onSearchWeb(selectedText) }
                            )
                        }
                    }
                }
            }
        }

        // 3. Compact Top Action Bar
        Row(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Surface(
                shape = RoundedCornerShape(50),
                color = Color(0xCC14161B),
                modifier = Modifier.border(0.8.dp, Color.White.copy(alpha = 0.22f), RoundedCornerShape(50))
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.TextFields,
                        contentDescription = null,
                        tint = selectionBorder,
                        modifier = Modifier.size(16.dp)
                    )
                    val sel = selectionRange
                    val selectedWordCount = if (sel != null) abs(sel.last - sel.first) + 1 else 0
                    Text(
                        text = if (selectedWordCount > 0) {
                            "$selectedWordCount selected"
                        } else {
                            "${liveText.words.size} words found"
                        },
                        color = Color.White,
                        fontSize = 12.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                if (onSwitchToFaces != null) {
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color(0xCC14161B),
                        modifier = Modifier
                            .border(0.8.dp, Color.White.copy(alpha = 0.22f), RoundedCornerShape(50))
                            .clip(RoundedCornerShape(50))
                            .clickable { onSwitchToFaces() }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Face,
                                contentDescription = "Switch to faces",
                                tint = Color.White,
                                modifier = Modifier.size(15.dp)
                            )
                            Text("Faces", color = Color.White, fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold)
                        }
                    }
                }

                if (selectionRange == null && liveText.fullText.isNotBlank()) {
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color(0xCC14161B),
                        modifier = Modifier
                            .border(0.8.dp, Color.White.copy(alpha = 0.22f), RoundedCornerShape(50))
                            .clip(RoundedCornerShape(50))
                            .clickable { onCopyText(liveText.fullText) }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.ContentCopy,
                                contentDescription = "Copy all text",
                                tint = Color.White,
                                modifier = Modifier.size(14.dp)
                            )
                            Text("Copy all", color = Color.White, fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold)
                        }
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
                        fontSize = 12.5.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
                    )
                }
            }
        }

        // 4. Subtle Bottom Instruction Hint (hidden when selection toolbar is near bottom)
        if (selectionRange == null) {
            Column(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 16.dp, vertical = 16.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Surface(
                    shape = RoundedCornerShape(50),
                    color = Color(0xBF121418),
                    modifier = Modifier.border(0.7.dp, Color.White.copy(alpha = 0.16f), RoundedCornerShape(50))
                ) {
                    Text(
                        text = "Tap or drag directly over highlighted text to select & copy",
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

private fun androidx.compose.ui.graphics.drawscope.DrawScope.drawTeardropHandle(
    tip: Offset,
    bulbCenter: Offset,
    radius: Float,
    fillColor: Color
) {
    val dx = bulbCenter.x - tip.x
    val dy = bulbCenter.y - tip.y
    val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat().coerceAtLeast(1f)
    val ux = dx / dist
    val uy = dy / dist
    val px = -uy
    val py = ux

    val tangentLeft = Offset(bulbCenter.x + px * radius * 0.85f, bulbCenter.y + py * radius * 0.85f)
    val tangentRight = Offset(bulbCenter.x - px * radius * 0.85f, bulbCenter.y - py * radius * 0.85f)

    val neckPath = Path().apply {
        moveTo(tip.x, tip.y)
        lineTo(tangentLeft.x, tangentLeft.y)
        lineTo(tangentRight.x, tangentRight.y)
        close()
    }
    drawPath(neckPath, color = fillColor)
    drawCircle(color = fillColor, radius = radius, center = bulbCenter)
    drawCircle(
        color = Color.White.copy(alpha = 0.92f),
        radius = radius,
        center = bulbCenter,
        style = Stroke(width = 1.6.dp.toPx())
    )
}

@Composable
private fun LiveTextActionChip(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    highlighted: Boolean = false,
    onClick: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(50),
        color = if (highlighted) Color(0xFF4C9AFF) else Color.Transparent,
        modifier = Modifier
            .clip(RoundedCornerShape(50))
            .clickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            Icon(
                imageVector = icon,
                contentDescription = label,
                tint = if (highlighted) Color(0xFF0A1420) else Color.White,
                modifier = Modifier.size(15.dp)
            )
            Text(
                text = label,
                color = if (highlighted) Color(0xFF0A1420) else Color.White,
                fontSize = 12.5.sp,
                fontWeight = if (highlighted) FontWeight.Bold else FontWeight.SemiBold,
                maxLines = 1
            )
        }
    }
}
