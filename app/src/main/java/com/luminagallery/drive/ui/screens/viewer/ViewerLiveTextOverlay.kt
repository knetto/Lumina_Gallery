package com.luminagallery.drive.ui.screens.viewer

import android.graphics.Paint
import android.graphics.Typeface
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Subject
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.Email
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.OpenInBrowser
import androidx.compose.material.icons.rounded.Phone
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.SelectAll
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.TextFields
import androidx.compose.material.icons.rounded.Visibility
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
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.luminagallery.drive.data.repository.LiveTextFontFamily
import com.luminagallery.drive.data.repository.LiveTextLine
import com.luminagallery.drive.data.repository.LiveTextResult
import com.luminagallery.drive.data.repository.LiveTextStyleAnalyzer
import com.luminagallery.drive.data.repository.LiveTextWord
import kotlinx.coroutines.delay
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Pure-Kotlin oriented geometry, typography fitting, smart entity extraction, and selection math
 * for Google Lens-style Live Text overlays directly on photos (Android-view-free for JVM tests).
 */
object LiveTextGeometry {

    enum class SelectionDragMode {
        START_HANDLE,
        END_HANDLE,
        SWEEP_SELECT
    }

    data class OrientedBox(
        val center: Offset,
        val widthPx: Float,
        val heightPx: Float,
        val angleDeg: Float,
        val unitX: Offset,
        val unitY: Offset
    ) {
        val halfW: Float get() = widthPx * 0.5f
        val halfH: Float get() = heightPx * 0.5f

        fun localToScreen(localX: Float, localY: Float): Offset = Offset(
            x = center.x + unitX.x * localX + unitY.x * localY,
            y = center.y + unitX.y * localX + unitY.y * localY
        )

        fun screenToLocal(screenPoint: Offset): Offset {
            val dx = screenPoint.x - center.x
            val dy = screenPoint.y - center.y
            return Offset(
                x = dx * unitX.x + dy * unitX.y,
                y = dx * unitY.x + dy * unitY.y
            )
        }

        val topLeft: Offset get() = localToScreen(-halfW, -halfH)
        val topRight: Offset get() = localToScreen(halfW, -halfH)
        val bottomRight: Offset get() = localToScreen(halfW, halfH)
        val bottomLeft: Offset get() = localToScreen(-halfW, halfH)
    }

    data class LinePillSpan(
        val lineIndex: Int,
        val wordIndices: IntRange,
        val box: OrientedBox,
        val bgColorArgb: Int,
        val fgColorArgb: Int
    )

    data class OrientedSelectionHandles(
        val startCaretTop: Offset,
        val startCaretBottom: Offset,
        val startBulbCenter: Offset,
        val startUnitY: Offset,
        val endCaretTop: Offset,
        val endCaretBottom: Offset,
        val endBulbCenter: Offset,
        val endUnitY: Offset
    )

    data class FittedTextMetrics(
        val textSizePx: Float,
        val textScaleX: Float
    )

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
     * Maps a [LiveTextWord] into exact screen-space isotropic [OrientedBox] pixels using its
     * 4-vertex ML Kit `quad` when available (preventing aspect/tilt distortion), with seamless
     * fallback to axis-aligned `boundingBox + angleDeg`.
     */
    fun mapWordToOrientedBox(word: LiveTextWord, imageRect: Rect): OrientedBox {
        val q = word.quad
        if (q != null) {
            val p0 = Offset(imageRect.left + q.tlX * imageRect.width, imageRect.top + q.tlY * imageRect.height)
            val p1 = Offset(imageRect.left + q.trX * imageRect.width, imageRect.top + q.trY * imageRect.height)
            val p2 = Offset(imageRect.left + q.brX * imageRect.width, imageRect.top + q.brY * imageRect.height)
            val p3 = Offset(imageRect.left + q.blX * imageRect.width, imageRect.top + q.blY * imageRect.height)

            val center = Offset(
                (p0.x + p1.x + p2.x + p3.x) * 0.25f,
                (p0.y + p1.y + p2.y + p3.y) * 0.25f
            )
            val vx = ((p1.x - p0.x) + (p2.x - p3.x)) * 0.5f
            val vy = ((p1.y - p0.y) + (p2.y - p3.y)) * 0.5f
            val hx = ((p3.x - p0.x) + (p2.x - p1.x)) * 0.5f
            val hy = ((p3.y - p0.y) + (p2.y - p1.y)) * 0.5f
            val w = hypot(vx.toDouble(), vy.toDouble()).toFloat()
            val h = hypot(hx.toDouble(), hy.toDouble()).toFloat()
            if (w >= 1f && h >= 1f) {
                val ux = Offset(vx / w, vy / w)
                val uy = Offset(-ux.y, ux.x)
                val angle = Math.toDegrees(atan2(ux.y.toDouble(), ux.x.toDouble())).toFloat()
                return OrientedBox(
                    center = center,
                    widthPx = w,
                    heightPx = h,
                    angleDeg = if (angle.isFinite()) angle else 0f,
                    unitX = ux,
                    unitY = uy
                )
            }
        }
        val r = mapWordToScreen(word, imageRect)
        val rad = Math.toRadians(word.angleDeg.toDouble())
        val ux = Offset(cos(rad).toFloat(), sin(rad).toFloat())
        val uy = Offset(-ux.y, ux.x)
        return OrientedBox(
            center = r.center,
            widthPx = r.width.coerceAtLeast(1f),
            heightPx = r.height.coerceAtLeast(1f),
            angleDeg = word.angleDeg,
            unitX = ux,
            unitY = uy
        )
    }

    /**
     * Merges a range of consecutive same-line words into one tight [OrientedBox] aligned to their
     * shared reading-direction axis so lines & selections render cleanly without crooked jitter.
     */
    fun mergeWordsToOrientedBox(boxes: List<OrientedBox>, range: IntRange): OrientedBox {
        val lo = range.first.coerceIn(0, boxes.lastIndex)
        val hi = range.last.coerceIn(lo, boxes.lastIndex)
        if (lo == hi) return boxes[lo]

        // Weighted average unit reading direction (longer words carry higher angular stability)
        var sumUx = 0f
        var sumUy = 0f
        for (i in lo..hi) {
            val b = boxes[i]
            val weight = b.widthPx.coerceAtLeast(4f)
            sumUx += b.unitX.x * weight
            sumUy += b.unitX.y * weight
        }
        val dirLen = hypot(sumUx.toDouble(), sumUy.toDouble()).toFloat()
        val ux = if (dirLen > 1e-4f) Offset(sumUx / dirLen, sumUy / dirLen) else boxes[lo].unitX
        val uy = Offset(-ux.y, ux.x)
        val ref = boxes[lo].center

        var minU = Float.POSITIVE_INFINITY
        var maxU = Float.NEGATIVE_INFINITY
        var minV = Float.POSITIVE_INFINITY
        var maxV = Float.NEGATIVE_INFINITY
        for (i in lo..hi) {
            val b = boxes[i]
            val corners = arrayOf(b.topLeft, b.topRight, b.bottomRight, b.bottomLeft)
            for (c in corners) {
                val dx = c.x - ref.x
                val dy = c.y - ref.y
                val u = dx * ux.x + dy * ux.y
                val v = dx * uy.x + dy * uy.y
                if (u < minU) minU = u
                if (u > maxU) maxU = u
                if (v < minV) minV = v
                if (v > maxV) maxV = v
            }
        }
        val midU = (minU + maxU) * 0.5f
        val midV = (minV + maxV) * 0.5f
        val center = Offset(
            ref.x + ux.x * midU + uy.x * midV,
            ref.y + ux.y * midU + uy.y * midV
        )
        val angle = Math.toDegrees(atan2(ux.y.toDouble(), ux.x.toDouble())).toFloat()
        return OrientedBox(
            center = center,
            widthPx = (maxU - minU).coerceAtLeast(1f),
            heightPx = (maxV - minV).coerceAtLeast(1f),
            angleDeg = if (angle.isFinite()) angle else 0f,
            unitX = ux,
            unitY = uy
        )
    }

    /**
     * Groups words into sleek contiguous pill spans per line, splitting across large multi-column
     * gutters (e.g. receipt item name vs price) or distinct colored badges so pills hug real text.
     */
    fun buildLinePillSpans(
        words: List<LiveTextWord>,
        wordBoxes: List<OrientedBox>,
        range: IntRange? = null,
        splitOnColorChange: Boolean = true,
        maxGapHeightFactor: Float = 2.15f
    ): List<LinePillSpan> {
        if (words.isEmpty() || wordBoxes.size != words.size) return emptyList()
        val lo = (range?.let { min(it.first, it.last) } ?: 0).coerceIn(0, words.lastIndex)
        val hi = (range?.let { max(it.first, it.last) } ?: words.lastIndex).coerceIn(lo, words.lastIndex)

        val result = ArrayList<LinePillSpan>(16)
        var spanStart = lo
        while (spanStart <= hi) {
            val baseWord = words[spanStart]
            var spanEnd = spanStart
            while (spanEnd < hi) {
                val cur = words[spanEnd]
                val next = words[spanEnd + 1]
                if (next.lineIndex != baseWord.lineIndex) break
                if (splitOnColorChange &&
                    cur.bgColorArgb != 0 &&
                    next.bgColorArgb != 0 &&
                    LiveTextStyleAnalyzer.colorDistanceSq(cur.bgColorArgb, next.bgColorArgb) > 13500
                ) {
                    break
                }
                val curBox = wordBoxes[spanEnd]
                val nextBox = wordBoxes[spanEnd + 1]
                val dx = nextBox.center.x - curBox.center.x
                val dy = nextBox.center.y - curBox.center.y
                val centerStep = abs(dx * curBox.unitX.x + dy * curBox.unitX.y)
                val edgeGap = (centerStep - curBox.halfW - nextBox.halfW).coerceAtLeast(0f)
                val avgH = (curBox.heightPx + nextBox.heightPx) * 0.5f
                if (edgeGap > max(avgH * maxGapHeightFactor, 26f)) break
                spanEnd++
            }
            val mergedBox = mergeWordsToOrientedBox(wordBoxes, spanStart..spanEnd)
            result.add(
                LinePillSpan(
                    lineIndex = baseWord.lineIndex,
                    wordIndices = spanStart..spanEnd,
                    box = mergedBox,
                    bgColorArgb = baseWord.bgColorArgb,
                    fgColorArgb = baseWord.fgColorArgb
                )
            )
            spanStart = spanEnd + 1
        }
        return result
    }

    /**
     * Computes balanced `textSizePx` & `textScaleX` so overlaid recognized text matches the
     * photo's real height & width without ugly horizontal squashing or overflow.
     */
    fun computeFittedTextMetrics(
        targetWidthPx: Float,
        targetHeightPx: Float,
        measuredWidthAtRefSize: Float,
        refTextSizePx: Float,
        charCount: Int
    ): FittedTextMetrics {
        val safeHeight = targetHeightPx.coerceAtLeast(6f)
        val safeWidth = targetWidthPx.coerceAtLeast(4f)
        val baseSize = (safeHeight * 0.84f).coerceIn(7f, 180f)
        if (measuredWidthAtRefSize <= 0.5f || refTextSizePx <= 0.5f) {
            return FittedTextMetrics(textSizePx = baseSize, textScaleX = 1f)
        }
        val estimatedW = measuredWidthAtRefSize * (baseSize / refTextSizePx)
        val availableW = safeWidth * 0.98f
        if (estimatedW <= availableW) {
            // Avoid stretching 1-2 character tokens like "I", "a", or "1" unnaturally wide
            val gentleScale = if (charCount >= 3 && estimatedW > 1f) {
                (availableW / estimatedW).coerceIn(1f, 1.08f)
            } else {
                1f
            }
            return FittedTextMetrics(textSizePx = baseSize, textScaleX = gentleScale)
        }
        val ratio = (availableW / estimatedW).coerceAtLeast(0.15f)
        return if (ratio >= 0.82f) {
            FittedTextMetrics(textSizePx = baseSize, textScaleX = ratio)
        } else {
            val scaledSize = (baseSize * (ratio / 0.82f)).coerceAtLeast(6.5f)
            FittedTextMetrics(textSizePx = scaledSize, textScaleX = 0.82f)
        }
    }

    /**
     * Hit-tests [screenPoint] against oriented word boxes inside [imageRect], returning the best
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
            val box = mapWordToOrientedBox(words[i], imageRect)
            val local = box.screenToLocal(screenPoint)
            val absX = abs(local.x)
            val absY = abs(local.y)
            if (absX <= box.halfW && absY <= box.halfH) {
                val d = hypot(local.x.toDouble(), local.y.toDouble()).toFloat()
                if (d < bestDirectDist) {
                    bestDirectDist = d
                    bestDirectIdx = i
                }
                continue
            }
            val dx = (absX - box.halfW).coerceAtLeast(0f)
            val dy = (absY - box.halfH).coerceAtLeast(0f)
            if (dx <= paddingPx && dy <= paddingPx) {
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
     * or moving selection handles — operates in each word's oriented frame so dragging along
     * tilted text stays smoothly locked to that tilted line!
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
            val box = mapWordToOrientedBox(words[i], imageRect)
            val local = box.screenToLocal(screenPoint)
            val dx = (abs(local.x) - box.halfW).coerceAtLeast(0f)
            val dy = (abs(local.y) - box.halfH).coerceAtLeast(0f)
            val score = dx + dy * 2.6f
            if (score < bestScore) {
                bestScore = score
                bestIdx = i
            }
        }
        return bestIdx
    }

    /**
     * Legacy axis-aligned handle helper retained for backwards compatibility with existing callers/tests.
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

    /**
     * Computes exact oriented caret bars and bottom teardrop handle centers aligned to the true
     * tilt angle of the first and last selected words.
     */
    fun computeOrientedHandles(
        firstBox: OrientedBox,
        lastBox: OrientedBox,
        padXPx: Float,
        padYPx: Float,
        handleOffsetPx: Float
    ): OrientedSelectionHandles {
        val startTop = firstBox.localToScreen(-firstBox.halfW - padXPx, -firstBox.halfH - padYPx)
        val startBottom = firstBox.localToScreen(-firstBox.halfW - padXPx, firstBox.halfH + padYPx)
        val startBulb = Offset(
            x = startBottom.x - firstBox.unitX.x * (handleOffsetPx * 0.50f) + firstBox.unitY.x * (handleOffsetPx * 1.05f),
            y = startBottom.y - firstBox.unitX.y * (handleOffsetPx * 0.50f) + firstBox.unitY.y * (handleOffsetPx * 1.05f)
        )

        val endTop = lastBox.localToScreen(lastBox.halfW + padXPx, -lastBox.halfH - padYPx)
        val endBottom = lastBox.localToScreen(lastBox.halfW + padXPx, lastBox.halfH + padYPx)
        val endBulb = Offset(
            x = endBottom.x + lastBox.unitX.x * (handleOffsetPx * 0.50f) + lastBox.unitY.x * (handleOffsetPx * 1.05f),
            y = endBottom.y + lastBox.unitX.y * (handleOffsetPx * 0.50f) + lastBox.unitY.y * (handleOffsetPx * 1.05f)
        )

        return OrientedSelectionHandles(
            startCaretTop = startTop,
            startCaretBottom = startBottom,
            startBulbCenter = startBulb,
            startUnitY = firstBox.unitY,
            endCaretTop = endTop,
            endCaretBottom = endBottom,
            endBulbCenter = endBulb,
            endUnitY = lastBox.unitY
        )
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
    private val EMAIL_REGEX = Regex(
        pattern = """([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})"""
    )
    private val DATE_LIKE_REGEX = Regex("""^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$|^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}$""")
    private val PHONE_REGEX = Regex(
        pattern = """(\+?\d[\d\s().\-]{6,18}\d)"""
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

    /** Extracts the first email address if present in [text]. */
    fun extractFirstEmail(text: String): String? =
        EMAIL_REGEX.find(text)?.value?.trimEnd('.', ',', ';', ':')

    /** Extracts the first plausible phone number (7–15 digits, ignoring dates like 2026-12-06). */
    fun extractFirstPhone(text: String): String? {
        for (match in PHONE_REGEX.findAll(text)) {
            val candidate = match.value.trim()
            if (DATE_LIKE_REGEX.matches(candidate)) continue
            val digits = candidate.count { it.isDigit() }
            if (digits in 7..15) {
                return candidate
            }
        }
        return null
    }
}

private data class LiveTextTypefaces(
    val sansRegular: Typeface,
    val sansBold: Typeface,
    val serifRegular: Typeface,
    val serifBold: Typeface,
    val monoRegular: Typeface,
    val monoBold: Typeface
) {
    fun resolve(family: LiveTextFontFamily, isBold: Boolean): Typeface = when (family) {
        LiveTextFontFamily.MONO -> if (isBold) monoBold else monoRegular
        LiveTextFontFamily.SERIF -> if (isBold) serifBold else serifRegular
        LiveTextFontFamily.SANS -> if (isBold) sansBold else sansRegular
    }
}

/**
 * Google Lens / Samsung Gallery-inspired in-photo Live Text overlay:
 *  - Renders crisp recognized OCR text aligned directly over the photo matching angle, size,
 *    baseline, background/ink colors, weight, and font family (toggleable to see-through highlights).
 *  - Natural native-feeling selection: tap word → tap line → tap paragraph, drag directly across
 *    words, or pull oriented teardrop handles with haptics.
 *  - Live bottom preview dock shows the exact text being copied, plus 1-tap Copy / Copy all /
 *    Select all / Share / Smart actions (Open link, Email, Call, Search) and a character-level
 *    native SelectionContainer inspector sheet.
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
    onOpenEmail: ((String) -> Unit)? = null,
    onDialPhone: ((String) -> Unit)? = null,
    onSwitchToFaces: (() -> Unit)? = null,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier
) {
    var showTextSheet by remember(liveText.itemId) { mutableStateOf(false) }

    BackHandler(enabled = true) {
        if (showTextSheet) {
            showTextSheet = false
        } else {
            onDismiss()
        }
    }

    val density = LocalDensity.current
    val haptic = LocalHapticFeedback.current

    // Smooth top-to-bottom Google Lens shimmer entrance reveal
    val revealAnim = remember(liveText.itemId) { Animatable(0f) }
    LaunchedEffect(liveText.itemId) {
        revealAnim.animateTo(1f, tween(durationMillis = 280, easing = FastOutSlowInEasing))
    }

    var showMatchedTextOverlay by remember(liveText.itemId) { mutableStateOf(true) }
    var isActivelyDragging by remember(liveText.itemId) { mutableStateOf(false) }
    var justCopiedLabel by remember(liveText.itemId) { mutableStateOf<String?>(null) }

    LaunchedEffect(justCopiedLabel) {
        if (justCopiedLabel != null) {
            delay(1300L)
            justCopiedLabel = null
        }
    }

    var selectionRange by remember(liveText.itemId, initialSelectedWordIndex) {
        mutableStateOf(
            initialSelectedWordIndex
                ?.takeIf { it in liveText.words.indices }
                ?.let { it..it }
        )
    }

    // Precompute oriented boxes & tight pill spans whenever words or fitted imageRect changes
    val wordBoxes = remember(liveText.words, imageRect) {
        liveText.words.map { LiveTextGeometry.mapWordToOrientedBox(it, imageRect) }
    }
    val pillSpans = remember(liveText.words, wordBoxes) {
        LiveTextGeometry.buildLinePillSpans(
            words = liveText.words,
            wordBoxes = wordBoxes,
            splitOnColorChange = true,
            maxGapHeightFactor = 2.15f
        )
    }
    // Map each word index to its owning pill span for unified baseline & uniform line typography
    val wordToSpan = remember(liveText.words.size, pillSpans) {
        val arr = arrayOfNulls<LiveTextGeometry.LinePillSpan>(liveText.words.size)
        for (span in pillSpans) {
            for (i in span.wordIndices) {
                if (i in arr.indices) arr[i] = span
            }
        }
        arr
    }

    val textPaint = remember {
        Paint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG).apply {
            textAlign = Paint.Align.CENTER
            isLinearText = true
        }
    }
    val typefaces = remember {
        LiveTextTypefaces(
            sansRegular = Typeface.SANS_SERIF,
            sansBold = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD),
            serifRegular = Typeface.SERIF,
            serifBold = Typeface.create(Typeface.SERIF, Typeface.BOLD),
            monoRegular = Typeface.MONOSPACE,
            monoBold = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        )
    }

    val latestSelection by rememberUpdatedState(selectionRange)
    val latestWords by rememberUpdatedState(liveText.words)
    val latestLines by rememberUpdatedState(liveText.lines)
    val latestWordBoxes by rememberUpdatedState(wordBoxes)
    val latestImageRect by rememberUpdatedState(imageRect)
    val latestOnDismiss by rememberUpdatedState(onDismiss)

    val touchPadPx = with(density) { 14.dp.toPx() }
    val handleOffsetPx = with(density) { 13.dp.toPx() }
    val handleRadiusPx = with(density) { 9.5.dp.toPx() }
    val handleHitRadiusPx = with(density) { 36.dp.toPx() }
    val dragSlopPx = with(density) { 7.dp.toPx() }
    val handlePadXPx = with(density) { 3.5.dp.toPx() }
    val handlePadYPx = with(density) { 2.dp.toPx() }

    val lensBlue = Color(0xFF3B82F6)
    val lensBlueBright = Color(0xFF60A5FA)
    val lensBlueRim = Color(0xFF93C5FD)

    val selectedText = remember(liveText.words, selectionRange) {
        val r = selectionRange ?: return@remember ""
        LiveTextGeometry.buildSelectedText(liveText.words, r)
    }
    val selectedUrl = remember(selectedText) {
        if (selectedText.isNotBlank()) LiveTextGeometry.extractFirstUrl(selectedText) else null
    }
    val selectedEmail = remember(selectedText, selectedUrl) {
        if (selectedUrl == null && selectedText.isNotBlank()) LiveTextGeometry.extractFirstEmail(selectedText) else null
    }
    val selectedPhone = remember(selectedText, selectedUrl, selectedEmail) {
        if (selectedUrl == null && selectedEmail == null && selectedText.isNotBlank()) {
            LiveTextGeometry.extractFirstPhone(selectedText)
        } else {
            null
        }
    }

    val allWordsSelected = remember(liveText.words.size, selectionRange) {
        val r = selectionRange ?: return@remember false
        liveText.words.isNotEmpty() &&
            min(r.first, r.last) == 0 &&
            max(r.first, r.last) == liveText.words.lastIndex
    }

    fun triggerCopy(text: String, tag: String) {
        onCopyText(text)
        justCopiedLabel = tag
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = if (showMatchedTextOverlay) 0.16f else 0.22f))
            .pointerInput(liveText.itemId, imageRect) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val downPos = down.position
                    val words = latestWords
                    val lines = latestLines
                    val boxes = latestWordBoxes
                    val curRect = latestImageRect
                    val curSel = latestSelection

                    // 1. Check oriented Start / End teardrop handles first
                    var dragMode: LiveTextGeometry.SelectionDragMode? = null
                    var fixedAnchorIdx: Int? = null
                    var activeHandleUnitY = Offset(0f, 1f)
                    if (curSel != null && words.isNotEmpty() && boxes.size == words.size) {
                        val lo = min(curSel.first, curSel.last).coerceIn(0, words.lastIndex)
                        val hi = max(curSel.first, curSel.last).coerceIn(lo, words.lastIndex)
                        val handles = LiveTextGeometry.computeOrientedHandles(
                            firstBox = boxes[lo],
                            lastBox = boxes[hi],
                            padXPx = handlePadXPx,
                            padYPx = handlePadYPx,
                            handleOffsetPx = handleOffsetPx
                        )
                        val hitHandle = LiveTextGeometry.hitTestSelectionHandle(
                            point = downPos,
                            startHandleCenter = handles.startBulbCenter,
                            endHandleCenter = handles.endBulbCenter,
                            hitRadiusPx = handleHitRadiusPx
                        )
                        if (hitHandle != null) {
                            dragMode = hitHandle
                            fixedAnchorIdx = if (hitHandle == LiveTextGeometry.SelectionDragMode.START_HANDLE) hi else lo
                            activeHandleUnitY = if (hitHandle == LiveTextGeometry.SelectionDragMode.START_HANDLE) {
                                handles.startUnitY
                            } else {
                                handles.endUnitY
                            }
                            isActivelyDragging = true
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            down.consume()
                        }
                    }

                    val downWordIdx = if (dragMode == null) {
                        LiveTextGeometry.hitTestWord(downPos, words, curRect, touchPadPx)
                    } else null

                    var isDragging = dragMode != null
                    var lastAppliedIdx: Int? = downWordIdx

                    try {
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
                                    isActivelyDragging = true
                                    dragMode = LiveTextGeometry.SelectionDragMode.SWEEP_SELECT
                                    val startIdx = downWordIdx ?: LiveTextGeometry.hitTestWord(pos, words, curRect, touchPadPx * 1.6f)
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
                                    val entered = LiveTextGeometry.hitTestWord(pos, words, curRect, touchPadPx * 1.6f)
                                    if (entered != null) {
                                        fixedAnchorIdx = entered
                                        lastAppliedIdx = entered
                                        selectionRange = entered..entered
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    }
                                    entered
                                }
                                if (anchor != null) {
                                    val lookupPos = if (dragMode == LiveTextGeometry.SelectionDragMode.START_HANDLE ||
                                        dragMode == LiveTextGeometry.SelectionDragMode.END_HANDLE
                                    ) {
                                        // Track the text line directly above the pulled teardrop along its true tilted normal
                                        Offset(
                                            x = pos.x - activeHandleUnitY.x * (handleOffsetPx * 1.35f),
                                            y = pos.y - activeHandleUnitY.y * (handleOffsetPx * 1.35f)
                                        )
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
                    } finally {
                        isActivelyDragging = false
                    }

                    // Simple tap progression: Word -> Line -> Paragraph/Block (empty tap clears / dismisses)
                    if (!isDragging) {
                        if (downWordIdx != null) {
                            val existing = latestSelection
                            val tappedWord = words.getOrNull(downWordIdx)
                            val matchingLine = lines.firstOrNull { it.lineIndex == tappedWord?.lineIndex }
                            if (existing != null &&
                                existing.first == downWordIdx &&
                                existing.last == downWordIdx &&
                                matchingLine != null &&
                                (matchingLine.firstWordIndex != downWordIdx || matchingLine.lastWordIndex != downWordIdx)
                            ) {
                                // 2nd tap on selected single word -> expand to entire line
                                selectionRange = matchingLine.firstWordIndex..matchingLine.lastWordIndex
                            } else if (existing != null &&
                                matchingLine != null &&
                                min(existing.first, existing.last) == matchingLine.firstWordIndex &&
                                max(existing.first, existing.last) == matchingLine.lastWordIndex &&
                                tappedWord != null
                            ) {
                                // 3rd tap on selected line -> expand to entire paragraph/block
                                val blockWords = words.indices.filter { words[it].blockIndex == tappedWord.blockIndex }
                                val bFirst = blockWords.firstOrNull()
                                val bLast = blockWords.lastOrNull()
                                if (bFirst != null && bLast != null && (bFirst != existing.first || bLast != existing.last)) {
                                    selectionRange = bFirst..bLast
                                } else {
                                    selectionRange = downWordIdx..downWordIdx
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
        // 1. Google Lens Matched-Text Canvas + Oriented Selection Spans + Polished Teardrop Handles
        Canvas(modifier = Modifier.fillMaxSize()) {
            val reveal = revealAnim.value
            val sel = selectionRange
            val selLo = sel?.let { min(it.first, it.last).coerceIn(0, liveText.words.lastIndex) } ?: -1
            val selHi = sel?.let { max(it.first, it.last).coerceIn(selLo, liveText.words.lastIndex) } ?: -1

            // A. Unselected pill backdrops (color-matched AR mask when Overlay is ON; sleek frosted shimmer when OFF)
            for (span in pillSpans) {
                val box = span.box
                if (box.widthPx < 2f || box.heightPx < 2f) continue
                // Smooth top-to-bottom staggered wave entrance
                val normY = if (imageRect.height > 1f) {
                    ((box.center.y - imageRect.top) / imageRect.height).coerceIn(0f, 1f)
                } else 0f
                val spanReveal = ((reveal * 1.45f) - normY * 0.45f).coerceIn(0f, 1f)
                if (spanReveal <= 0.01f) continue

                val padX = (box.heightPx * 0.22f).coerceIn(3.dp.toPx(), 7.dp.toPx())
                val padY = (box.heightPx * 0.14f).coerceIn(1.8.dp.toPx(), 4.5.dp.toPx())
                val corner = (box.heightPx * 0.26f).coerceIn(4.dp.toPx(), 10.dp.toPx())
                val pillTopLeft = Offset(box.center.x - box.halfW - padX, box.center.y - box.halfH - padY)
                val pillSize = Size(box.widthPx + padX * 2f, box.heightPx + padY * 2f)

                val drawPill = {
                    if (showMatchedTextOverlay) {
                        val bgArgb = if (span.bgColorArgb != 0) span.bgColorArgb else 0xFF1A1E26.toInt()
                        val bgColor = Color(bgArgb)
                        val isLightBg = LiveTextStyleAnalyzer.relativeLuminance(bgArgb) > 0.40
                        val rimColor = if (isLightBg) {
                            Color.Black.copy(alpha = 0.13f * spanReveal)
                        } else {
                            Color.White.copy(alpha = 0.20f * spanReveal)
                        }
                        drawRoundRect(
                            color = bgColor.copy(alpha = 0.91f * spanReveal),
                            topLeft = pillTopLeft,
                            size = pillSize,
                            cornerRadius = CornerRadius(corner, corner)
                        )
                        drawRoundRect(
                            color = rimColor,
                            topLeft = pillTopLeft,
                            size = pillSize,
                            cornerRadius = CornerRadius(corner, corner),
                            style = Stroke(width = 0.65.dp.toPx())
                        )
                    } else {
                        // Ultra-clean frosted see-through highlight (zero clunky thick white borders)
                        drawRoundRect(
                            color = Color.White.copy(alpha = 0.14f * spanReveal),
                            topLeft = pillTopLeft,
                            size = pillSize,
                            cornerRadius = CornerRadius(corner, corner)
                        )
                        drawRoundRect(
                            color = Color.White.copy(alpha = 0.34f * spanReveal),
                            topLeft = pillTopLeft,
                            size = pillSize,
                            cornerRadius = CornerRadius(corner, corner),
                            style = Stroke(width = 0.75.dp.toPx())
                        )
                    }
                }

                if (abs(box.angleDeg) > 0.35f) {
                    rotate(degrees = box.angleDeg, pivot = box.center) { drawPill() }
                } else {
                    drawPill()
                }
            }

            // B. Render crisp angle-, size-, baseline-, color-, & font-matched OCR text for UNSELECTED words
            if (showMatchedTextOverlay && wordBoxes.size == liveText.words.size) {
                drawIntoCanvas { canvas ->
                    val nc = canvas.nativeCanvas
                    for (i in liveText.words.indices) {
                        if (i in selLo..selHi) continue
                        val w = liveText.words[i]
                        val wBox = wordBoxes[i]
                        if (wBox.widthPx < 3f || wBox.heightPx < 5f) continue
                        val ownerSpan = wordToSpan.getOrNull(i)
                        val spanBox = ownerSpan?.box ?: wBox
                        val normY = if (imageRect.height > 1f) {
                            ((spanBox.center.y - imageRect.top) / imageRect.height).coerceIn(0f, 1f)
                        } else 0f
                        val spanReveal = ((reveal * 1.45f) - normY * 0.45f).coerceIn(0f, 1f)
                        if (spanReveal <= 0.05f) continue

                        val fgArgb = if (w.fgColorArgb != 0) w.fgColorArgb else 0xFFF8FAFC.toInt()
                        val alphaInt = (spanReveal * 255f).toInt().coerceIn(0, 255)
                        val colorWithAlpha = (fgArgb and 0x00FFFFFF) or (alphaInt shl 24)

                        drawMatchedWordOnCanvas(
                            nc = nc,
                            paint = textPaint,
                            typefaces = typefaces,
                            word = w,
                            wordBox = wBox,
                            spanBox = spanBox,
                            colorArgb = colorWithAlpha
                        )
                    }
                }
            }

            // C. Active selection highlight spans (Google Lens translucent blue) + crisp white matched text
            if (selLo >= 0 && selHi >= selLo && wordBoxes.size == liveText.words.size) {
                val selectedSpans = LiveTextGeometry.buildLinePillSpans(
                    words = liveText.words,
                    wordBoxes = wordBoxes,
                    range = selLo..selHi,
                    splitOnColorChange = false,
                    maxGapHeightFactor = 2.85f
                )
                for (span in selectedSpans) {
                    val box = span.box
                    if (box.widthPx < 2f || box.heightPx < 2f) continue
                    val padX = (box.heightPx * 0.22f).coerceIn(3.dp.toPx(), 7.dp.toPx())
                    val padY = (box.heightPx * 0.14f).coerceIn(1.8.dp.toPx(), 4.5.dp.toPx())
                    val corner = (box.heightPx * 0.26f).coerceIn(4.dp.toPx(), 10.dp.toPx())
                    val spanTopLeft = Offset(box.center.x - box.halfW - padX, box.center.y - box.halfH - padY)
                    val spanSize = Size(box.widthPx + padX * 2f, box.heightPx + padY * 2f)

                    val drawSel = {
                        drawRoundRect(
                            color = lensBlue.copy(alpha = if (showMatchedTextOverlay) 0.92f else 0.44f),
                            topLeft = spanTopLeft,
                            size = spanSize,
                            cornerRadius = CornerRadius(corner, corner)
                        )
                        drawRoundRect(
                            color = lensBlueRim.copy(alpha = if (showMatchedTextOverlay) 0.62f else 0.85f),
                            topLeft = spanTopLeft,
                            size = spanSize,
                            cornerRadius = CornerRadius(corner, corner),
                            style = Stroke(width = 1.dp.toPx())
                        )
                    }
                    if (abs(box.angleDeg) > 0.35f) {
                        rotate(degrees = box.angleDeg, pivot = box.center) { drawSel() }
                    } else {
                        drawSel()
                    }
                }

                // Draw crisp pure-white matched text right over selected blue pills
                if (showMatchedTextOverlay) {
                    drawIntoCanvas { canvas ->
                        val nc = canvas.nativeCanvas
                        for (i in selLo..selHi) {
                            val w = liveText.words[i]
                            val wBox = wordBoxes[i]
                            if (wBox.widthPx < 3f || wBox.heightPx < 5f) continue
                            val ownerSpan = wordToSpan.getOrNull(i)
                            val spanBox = ownerSpan?.box ?: wBox
                            drawMatchedWordOnCanvas(
                                nc = nc,
                                paint = textPaint,
                                typefaces = typefaces,
                                word = w,
                                wordBox = wBox,
                                spanBox = spanBox,
                                colorArgb = 0xFFFFFFFF.toInt()
                            )
                        }
                    }
                }

                // D. Exact oriented start & end caret bars + polished teardrop selection handles
                val handles = LiveTextGeometry.computeOrientedHandles(
                    firstBox = wordBoxes[selLo],
                    lastBox = wordBoxes[selHi],
                    padXPx = handlePadXPx,
                    padYPx = handlePadYPx,
                    handleOffsetPx = handleOffsetPx
                )
                val caretStroke = 2.4.dp.toPx()

                // Soft dark shadow behind carets for contrast on bright white pages
                drawLine(
                    color = Color.Black.copy(alpha = 0.32f),
                    start = handles.startCaretTop,
                    end = handles.startCaretBottom,
                    strokeWidth = caretStroke + 2.dp.toPx(),
                    cap = StrokeCap.Round
                )
                drawLine(
                    color = lensBlueBright,
                    start = handles.startCaretTop,
                    end = handles.startCaretBottom,
                    strokeWidth = caretStroke,
                    cap = StrokeCap.Round
                )
                drawTeardropHandle(
                    tip = handles.startCaretBottom,
                    bulbCenter = handles.startBulbCenter,
                    radius = handleRadiusPx,
                    fillColor = lensBlue
                )

                drawLine(
                    color = Color.Black.copy(alpha = 0.32f),
                    start = handles.endCaretTop,
                    end = handles.endCaretBottom,
                    strokeWidth = caretStroke + 2.dp.toPx(),
                    cap = StrokeCap.Round
                )
                drawLine(
                    color = lensBlueBright,
                    start = handles.endCaretTop,
                    end = handles.endCaretBottom,
                    strokeWidth = caretStroke,
                    cap = StrokeCap.Round
                )
                drawTeardropHandle(
                    tip = handles.endCaretBottom,
                    bulbCenter = handles.endBulbCenter,
                    radius = handleRadiusPx,
                    fillColor = lensBlue
                )
            }
        }

        // 2. Compact Top Action Bar (status badge + Overlay Aa toggle + Faces + Done)
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                        onClick = {}
                    ),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    shape = RoundedCornerShape(50),
                    color = Color(0xD912151C),
                    modifier = Modifier.border(0.8.dp, Color.White.copy(alpha = 0.16f), RoundedCornerShape(50))
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.TextFields,
                            contentDescription = null,
                            tint = lensBlueBright,
                            modifier = Modifier.size(15.dp)
                        )
                        val sel = selectionRange
                        val selectedWordCount = if (sel != null) abs(sel.last - sel.first) + 1 else 0
                        Text(
                            text = if (selectedWordCount > 0) {
                                "$selectedWordCount selected"
                            } else {
                                "${liveText.words.size} words"
                            },
                            color = Color.White,
                            fontSize = 12.sp,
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
                    // Toggle between Google Lens Matched-Text Overlay vs See-through Highlights
                    Surface(
                        shape = RoundedCornerShape(50),
                        color = if (showMatchedTextOverlay) lensBlue.copy(alpha = 0.92f) else Color(0xD912151C),
                        modifier = Modifier
                            .border(
                                width = 0.8.dp,
                                color = if (showMatchedTextOverlay) lensBlueRim.copy(alpha = 0.65f) else Color.White.copy(alpha = 0.18f),
                                shape = RoundedCornerShape(50)
                            )
                            .clip(RoundedCornerShape(50))
                            .clickable {
                                showMatchedTextOverlay = !showMatchedTextOverlay
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            }
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(
                                imageVector = if (showMatchedTextOverlay) Icons.Rounded.TextFields else Icons.Rounded.Visibility,
                                contentDescription = "Toggle text overlay",
                                tint = Color.White,
                                modifier = Modifier.size(14.dp)
                            )
                            Text(
                                text = if (showMatchedTextOverlay) "Overlay" else "Photo",
                                color = Color.White,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1
                            )
                        }
                    }

                    if (onSwitchToFaces != null) {
                        Surface(
                            shape = RoundedCornerShape(50),
                            color = Color(0xD912151C),
                            modifier = Modifier
                                .border(0.8.dp, Color.White.copy(alpha = 0.18f), RoundedCornerShape(50))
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
                                    modifier = Modifier.size(14.dp)
                                )
                                Text("Faces", color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                            }
                        }
                    }

                    Surface(
                        shape = RoundedCornerShape(50),
                        color = Color.White.copy(alpha = 0.94f),
                        modifier = Modifier
                            .clip(RoundedCornerShape(50))
                            .clickable { onDismiss() }
                    ) {
                        Text(
                            text = "Done",
                            color = Color(0xFF101319),
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
                        )
                    }
                }
            }

            // Live Drag Snippet Loupe Pill (visible while dragging so your finger never hides what you select!)
            AnimatedVisibility(
                visible = isActivelyDragging && selectedText.isNotBlank(),
                enter = fadeIn(tween(90)),
                exit = fadeOut(tween(110))
            ) {
                Surface(
                    shape = RoundedCornerShape(16.dp),
                    color = Color(0xEB11141C),
                    shadowElevation = 8.dp,
                    modifier = Modifier
                        .padding(top = 8.dp)
                        .widthIn(max = 320.dp)
                        .border(0.8.dp, lensBlueBright.copy(alpha = 0.55f), RoundedCornerShape(16.dp))
                ) {
                    Text(
                        text = selectedText.replace('\n', ' '),
                        color = Color.White,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 13.dp, vertical = 8.dp)
                    )
                }
            }
        }

        // 3. Sleek Bottom Live-Preview & Action Dock (auto-retracts while dragging so bottom lines stay reachable!)
        AnimatedVisibility(
            visible = !isActivelyDragging && !showTextSheet,
            enter = fadeIn(tween(140)) + slideInVertically(tween(170)) { it / 3 },
            exit = fadeOut(tween(100)) + slideOutVertically(tween(120)) { it / 3 },
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
        ) {
            Surface(
                shape = RoundedCornerShape(24.dp),
                color = Color(0xEB12151D),
                shadowElevation = 14.dp,
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 12.dp, vertical = 12.dp)
                    .border(0.85.dp, Color.White.copy(alpha = 0.15f), RoundedCornerShape(24.dp))
                    .animateContentSize(tween(180))
                    // Consume taps on the dock container so tapping padding never clears selection
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                        onClick = {}
                    )
            ) {
                AnimatedContent(
                    targetState = selectionRange != null && selectedText.isNotBlank(),
                    transitionSpec = { fadeIn(tween(130)) togetherWith fadeOut(tween(90)) },
                    label = "liveTextDockState"
                ) { hasSelection ->
                    if (hasSelection) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 14.dp, vertical = 12.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            // Header row: word/char count + Fine-select sheet + Clear button
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                val sel = selectionRange
                                val wordCount = if (sel != null) abs(sel.last - sel.first) + 1 else 0
                                Text(
                                    text = "Selected · $wordCount ${if (wordCount == 1) "word" else "words"} · ${selectedText.length} chars",
                                    color = Color.White.copy(alpha = 0.68f),
                                    fontSize = 11.5.sp,
                                    fontWeight = FontWeight.Medium,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                                Row(
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Text(
                                        text = "Fine-select",
                                        color = lensBlueBright,
                                        fontSize = 11.5.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        modifier = Modifier
                                            .clip(RoundedCornerShape(8.dp))
                                            .clickable { showTextSheet = true }
                                            .padding(horizontal = 6.dp, vertical = 2.dp)
                                    )
                                    Box(
                                        modifier = Modifier
                                            .size(24.dp)
                                            .clip(CircleShape)
                                            .background(Color.White.copy(alpha = 0.10f))
                                            .clickable { selectionRange = null },
                                        contentAlignment = Alignment.Center
                                    ) {
                                        Icon(
                                            imageVector = Icons.Rounded.Close,
                                            contentDescription = "Clear selection",
                                            tint = Color.White.copy(alpha = 0.85f),
                                            modifier = Modifier.size(14.dp)
                                        )
                                    }
                                }
                            }

                            // Crisp Live Preview of the EXACT text that will be copied!
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(max = 92.dp)
                                    .clip(RoundedCornerShape(14.dp))
                                    .background(Color.White.copy(alpha = 0.07f))
                                    .border(0.6.dp, Color.White.copy(alpha = 0.08f), RoundedCornerShape(14.dp))
                                    .clickable { showTextSheet = true }
                                    .verticalScroll(rememberScrollState())
                                    .padding(horizontal = 12.dp, vertical = 9.dp)
                            ) {
                                Text(
                                    text = selectedText,
                                    color = Color.White,
                                    fontSize = 13.5.sp,
                                    lineHeight = 19.sp,
                                    fontWeight = FontWeight.Normal
                                )
                            }

                            // Action Row: Copy (primary) · Select all / Copy all · Share · Smart entity action
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(7.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                val copiedSel = justCopiedLabel == "sel"
                                LiveTextDockPill(
                                    icon = if (copiedSel) Icons.Rounded.Check else Icons.Rounded.ContentCopy,
                                    label = if (copiedSel) "Copied" else "Copy",
                                    primary = true,
                                    onClick = { triggerCopy(selectedText, "sel") }
                                )

                                if (!allWordsSelected) {
                                    LiveTextDockPill(
                                        icon = Icons.Rounded.SelectAll,
                                        label = "Select all",
                                        onClick = {
                                            if (liveText.words.isNotEmpty()) {
                                                selectionRange = 0..liveText.words.lastIndex
                                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            }
                                        }
                                    )
                                } else {
                                    LiveTextDockPill(
                                        icon = Icons.Rounded.Close,
                                        label = "Deselect",
                                        onClick = { selectionRange = null }
                                    )
                                }

                                LiveTextDockPill(
                                    icon = Icons.Rounded.Share,
                                    label = "Share",
                                    onClick = { onShareText(selectedText) }
                                )

                                when {
                                    selectedUrl != null -> LiveTextDockPill(
                                        icon = Icons.Rounded.OpenInBrowser,
                                        label = "Open link",
                                        onClick = { onOpenUrl(selectedUrl) }
                                    )
                                    selectedEmail != null && onOpenEmail != null -> LiveTextDockPill(
                                        icon = Icons.Rounded.Email,
                                        label = "Email",
                                        onClick = { onOpenEmail(selectedEmail) }
                                    )
                                    selectedPhone != null && onDialPhone != null -> LiveTextDockPill(
                                        icon = Icons.Rounded.Phone,
                                        label = "Call",
                                        onClick = { onDialPhone(selectedPhone) }
                                    )
                                    else -> LiveTextDockPill(
                                        icon = Icons.Rounded.Search,
                                        label = "Search",
                                        onClick = { onSearchWeb(selectedText) }
                                    )
                                }
                            }
                        }
                    } else {
                        // Clean idle bottom dock with instant 1-tap Copy all, Select all, and Text view
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 14.dp, vertical = 12.dp),
                            verticalArrangement = Arrangement.spacedBy(9.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                text = "Drag across text to select · Tap again for line or paragraph",
                                color = Color.White.copy(alpha = 0.72f),
                                fontSize = 11.5.sp,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                val copiedAll = justCopiedLabel == "all"
                                LiveTextDockPill(
                                    icon = if (copiedAll) Icons.Rounded.Check else Icons.Rounded.ContentCopy,
                                    label = if (copiedAll) "Copied all" else "Copy all",
                                    primary = true,
                                    onClick = {
                                        if (liveText.fullText.isNotBlank()) {
                                            triggerCopy(liveText.fullText, "all")
                                        }
                                    }
                                )
                                LiveTextDockPill(
                                    icon = Icons.Rounded.SelectAll,
                                    label = "Select all",
                                    onClick = {
                                        if (liveText.words.isNotEmpty()) {
                                            selectionRange = 0..liveText.words.lastIndex
                                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        }
                                    }
                                )
                                LiveTextDockPill(
                                    icon = Icons.AutoMirrored.Rounded.Subject,
                                    label = "Text view",
                                    onClick = { showTextSheet = true }
                                )
                            }
                        }
                    }
                }
            }
        }

        // 4. Native Character-Level Text Sheet (for surgical copying of partial tokens, codes, or full reading)
        AnimatedVisibility(
            visible = showTextSheet,
            enter = fadeIn(tween(150)) + slideInVertically(tween(200)) { it / 2 },
            exit = fadeOut(tween(120)) + slideOutVertically(tween(150)) { it / 2 },
            modifier = Modifier.fillMaxSize()
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = 0.56f))
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                        onClick = { showTextSheet = false }
                    ),
                contentAlignment = Alignment.BottomCenter
            ) {
                val displayText = if (selectedText.isNotBlank()) selectedText else liveText.fullText
                val sheetTitle = if (selectedText.isNotBlank()) "Selected text" else "All recognized text"
                Surface(
                    shape = RoundedCornerShape(topStart = 26.dp, topEnd = 26.dp),
                    color = Color(0xFA141821),
                    shadowElevation = 18.dp,
                    modifier = Modifier
                        .fillMaxWidth()
                        .border(
                            width = 0.85.dp,
                            color = Color.White.copy(alpha = 0.14f),
                            shape = RoundedCornerShape(topStart = 26.dp, topEnd = 26.dp)
                        )
                        .clickable(
                            interactionSource = remember { MutableInteractionSource() },
                            indication = null,
                            onClick = {}
                        )
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .navigationBarsPadding()
                            .padding(horizontal = 18.dp, vertical = 14.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .align(Alignment.CenterHorizontally)
                                .size(width = 36.dp, height = 4.dp)
                                .clip(RoundedCornerShape(50))
                                .background(Color.White.copy(alpha = 0.24f))
                        )
                        Spacer(Modifier.height(12.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column {
                                Text(
                                    text = sheetTitle,
                                    color = Color.White,
                                    fontSize = 16.sp,
                                    fontWeight = FontWeight.Bold
                                )
                                Text(
                                    text = "Long-press anywhere below to select individual characters",
                                    color = Color.White.copy(alpha = 0.62f),
                                    fontSize = 11.5.sp
                                )
                            }
                            Box(
                                modifier = Modifier
                                    .size(30.dp)
                                    .clip(CircleShape)
                                    .background(Color.White.copy(alpha = 0.10f))
                                    .clickable { showTextSheet = false },
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Close,
                                    contentDescription = "Close text sheet",
                                    tint = Color.White,
                                    modifier = Modifier.size(16.dp)
                                )
                            }
                        }
                        Spacer(Modifier.height(12.dp))
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 100.dp, max = 320.dp)
                                .clip(RoundedCornerShape(16.dp))
                                .background(Color.White.copy(alpha = 0.06f))
                                .border(0.7.dp, Color.White.copy(alpha = 0.09f), RoundedCornerShape(16.dp))
                                .verticalScroll(rememberScrollState())
                                .padding(horizontal = 14.dp, vertical = 12.dp)
                        ) {
                            SelectionContainer {
                                Text(
                                    text = displayText,
                                    color = Color.White,
                                    fontSize = 15.sp,
                                    lineHeight = 23.sp
                                )
                            }
                        }
                        Spacer(Modifier.height(14.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            val copiedSheet = justCopiedLabel == "sheet"
                            LiveTextDockPill(
                                icon = if (copiedSheet) Icons.Rounded.Check else Icons.Rounded.ContentCopy,
                                label = if (copiedSheet) "Copied" else if (selectedText.isNotBlank()) "Copy selection" else "Copy all",
                                primary = true,
                                onClick = { triggerCopy(displayText, "sheet") }
                            )
                            LiveTextDockPill(
                                icon = Icons.Rounded.Share,
                                label = "Share",
                                onClick = { onShareText(displayText) }
                            )
                            if (selectedText.isNotBlank() && liveText.fullText.isNotBlank() && selectedText != liveText.fullText) {
                                LiveTextDockPill(
                                    icon = Icons.Rounded.ContentCopy,
                                    label = "Copy all",
                                    onClick = { triggerCopy(liveText.fullText, "all") }
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

private fun drawMatchedWordOnCanvas(
    nc: android.graphics.Canvas,
    paint: Paint,
    typefaces: LiveTextTypefaces,
    word: LiveTextWord,
    wordBox: LiveTextGeometry.OrientedBox,
    spanBox: LiveTextGeometry.OrientedBox,
    colorArgb: Int
) {
    // Snap x-height lowercase words to their span's unified line height & smooth baseline so every
    // line looks cohesive like real Google Lens typography (no bouncy word-to-word size jitter!).
    val useSpanBaseline = wordBox.heightPx in (spanBox.heightPx * 0.50f)..(spanBox.heightPx * 1.28f)
    val targetH = if (useSpanBaseline) spanBox.heightPx else wordBox.heightPx
    val drawAngle = if (useSpanBaseline) spanBox.angleDeg else wordBox.angleDeg
    val drawCenter = if (useSpanBaseline) {
        val dx = wordBox.center.x - spanBox.center.x
        val dy = wordBox.center.y - spanBox.center.y
        val alongU = dx * spanBox.unitX.x + dy * spanBox.unitX.y
        spanBox.localToScreen(alongU, 0f)
    } else {
        wordBox.center
    }

    paint.typeface = typefaces.resolve(word.fontFamily, word.isBoldLike)
    paint.textScaleX = 1f
    val refSize = 48f
    paint.textSize = refSize
    val measuredAtRef = paint.measureText(word.text)

    val fitted = LiveTextGeometry.computeFittedTextMetrics(
        targetWidthPx = wordBox.widthPx,
        targetHeightPx = targetH,
        measuredWidthAtRefSize = measuredAtRef,
        refTextSizePx = refSize,
        charCount = word.text.length
    )

    paint.textSize = fitted.textSizePx
    paint.textScaleX = fitted.textScaleX
    paint.color = colorArgb

    val fm = paint.fontMetrics
    val baselineOffsetY = -(fm.ascent + fm.descent) * 0.5f

    nc.save()
    nc.translate(drawCenter.x, drawCenter.y)
    if (abs(drawAngle) > 0.35f) {
        nc.rotate(drawAngle)
    }
    nc.drawText(word.text, 0f, baselineOffsetY, paint)
    nc.restore()
}

private fun DrawScope.drawTeardropHandle(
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

    val tangentLeft = Offset(bulbCenter.x + px * radius * 0.84f, bulbCenter.y + py * radius * 0.84f)
    val tangentRight = Offset(bulbCenter.x - px * radius * 0.84f, bulbCenter.y - py * radius * 0.84f)

    val neckPath = Path().apply {
        moveTo(tip.x, tip.y)
        lineTo(tangentLeft.x, tangentLeft.y)
        lineTo(tangentRight.x, tangentRight.y)
        close()
    }
    // Subtle dark halo keeps the handle legible over white receipts/screenshots
    drawCircle(
        color = Color.Black.copy(alpha = 0.28f),
        radius = radius + 2.2.dp.toPx(),
        center = bulbCenter + Offset(0f, 1.dp.toPx())
    )
    drawPath(neckPath, color = fillColor)
    drawCircle(color = fillColor, radius = radius, center = bulbCenter)
    drawCircle(
        color = Color.White.copy(alpha = 0.90f),
        radius = radius,
        center = bulbCenter,
        style = Stroke(width = 1.4.dp.toPx())
    )
}

@Composable
private fun LiveTextDockPill(
    icon: ImageVector,
    label: String,
    primary: Boolean = false,
    onClick: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(50),
        color = if (primary) Color(0xFF3B82F6) else Color.White.copy(alpha = 0.11f),
        modifier = Modifier
            .border(
                width = 0.75.dp,
                color = if (primary) Color(0xFF93C5FD).copy(alpha = 0.55f) else Color.White.copy(alpha = 0.14f),
                shape = RoundedCornerShape(50)
            )
            .clip(RoundedCornerShape(50))
            .clickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 13.dp, vertical = 9.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Icon(
                imageVector = icon,
                contentDescription = label,
                tint = Color.White,
                modifier = Modifier.size(16.dp)
            )
            Text(
                text = label,
                color = Color.White,
                fontSize = 12.5.sp,
                fontWeight = if (primary) FontWeight.Bold else FontWeight.SemiBold,
                maxLines = 1
            )
        }
    }
}
