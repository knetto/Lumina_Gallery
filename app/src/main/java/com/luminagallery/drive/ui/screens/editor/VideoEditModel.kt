package com.luminagallery.drive.ui.screens.editor

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import kotlin.math.sin

internal const val MIN_CLIP_MS = 500L
internal const val COLOR_TABLE_SIZE = 33
internal val VIDEO_SPEEDS = listOf(0.25f, 0.5f, 1f, 1.5f, 2f, 4f)

/** Stretch of the original video, in milliseconds. */
internal data class Span(val from: Long, val to: Long) {
    val length: Long get() = to - from
}

/** What lies between two splits. [key] is where it starts before trimming, so it keeps its identity. */
internal data class VideoPart(val key: Long, val span: Span, val kept: Boolean)

/** Music laid under the whole video. It starts over when it is shorter. */
internal data class MusicTrack(val uri: String, val name: String, val durationMs: Long)

internal const val MIN_PART_MS = 300L

/** Every choice made in the video editor. One value, so undo is a list of these. */
internal data class VideoEdits(
    val startMs: Long = 0L,
    val endMs: Long = 0L,
    /** Clockwise quarter turns. Not wrapped, so the preview always turns the short way. */
    val turns: Int = 0,
    val mirrored: Boolean = false,
    val straighten: Float = 0f,
    val crop: CropRectNorm = CropRectNorm(),
    val aspect: CropAspect = CropAspect.FREE,
    val landscape: Boolean = false,
    val recipe: PhotoEditRecipe = PhotoEditRecipe(),
    val lookId: String = ORIGINAL_LOOK,
    val lookStrength: Float = 1f,
    val speed: Float = 1f,
    val volume: Float = 1f,
    val splits: List<Long> = emptyList(),
    /** Keys of the parts between splits that are left out. */
    val removed: Set<Long> = emptySet(),
    val music: MusicTrack? = null,
    val musicVolume: Float = 0.7f,
    val markup: List<MarkupItem> = emptyList()
) {
    val parts: List<VideoPart>
        get() {
            val cells = listOf(0L) + splits
            val all = cells.mapIndexedNotNull { i, from ->
                val span = Span(maxOf(from, startMs), min(cells.getOrElse(i + 1) { Long.MAX_VALUE }, endMs))
                if (span.length <= 0L) null else VideoPart(from, span, from !in removed)
            }
            // Trimming can leave only removed parts. Something has to stay.
            return if (all.none { it.kept }) all.map { it.copy(kept = true) } else all
        }

    /** What ends up in the video, with neighbouring parts joined. */
    val kept: List<Span>
        get() = parts.filter { it.kept }.fold(emptyList()) { done, part ->
            val last = done.lastOrNull()
            if (last != null && last.to == part.span.from) done.dropLast(1) + Span(last.from, part.span.to) else done + part.span
        }

    fun partAt(ms: Long): VideoPart? = parts.let { all -> all.firstOrNull { ms < it.span.to } ?: all.lastOrNull() }

    fun canSplitAt(ms: Long): Boolean =
        ms - startMs >= MIN_PART_MS && endMs - ms >= MIN_PART_MS && splits.all { abs(it - ms) >= MIN_PART_MS }

    fun splitAt(ms: Long): VideoEdits {
        if (!canSplitAt(ms)) return this
        val inside = (listOf(0L) + splits).last { it < ms }
        return copy(splits = (splits + ms).sorted(), removed = if (inside in removed) removed + ms else removed)
    }

    fun withPart(part: VideoPart, keep: Boolean): VideoEdits =
        if (keep) copy(removed = removed - part.key)
        else if (parts.count { it.kept } <= 1) this
        else copy(removed = removed + part.key)

    /** Where in the finished video a moment of the original ends up. */
    fun outputAt(ms: Long): Long = (kept.sumOf { (min(ms, it.to) - it.from).coerceAtLeast(0L) } / speed).roundToLong()

    val clipMs: Long get() = kept.sumOf { it.length }
    val outputMs: Long get() = (clipMs / speed).roundToLong()
    val quarterTurns: Int get() = turns.mod(4)

    /** Four quarter turns are no turn, but mirroring always shows. */
    val hasGeometry: Boolean
        get() = quarterTurns != 0 || mirrored || abs(straighten) >= 0.05f || crop.isCropped
    val hasSound: Boolean get() = volume < 0.995f
    val hasSpeed: Boolean get() = abs(speed - 1f) > 0.001f

    fun isTrimmed(durationMs: Long): Boolean = kept != listOf(Span(0L, durationMs))

    fun color(looks: List<LookPreset>): PhotoEditRecipe {
        val look = looks.firstOrNull { it.id == lookId }
        val strength = if (look == null || look.id == ORIGINAL_LOOK) 0f else lookStrength
        val all = recipe.combineWithLook((look ?: BUILT_IN_LOOKS.first()).recipe, strength)
        // The table can't hold a vignette, but it is easy to lay over the finished frame.
        return videoColor(all).copy(vignette = all.vignette)
    }

    /** Turns what is on screen, so a mirrored clip still goes clockwise. */
    fun turnedClockwise(): VideoEdits = copy(
        turns = turns + if (mirrored) -1 else 1,
        crop = CropRectNorm(1f - crop.bottom, crop.left, 1f - crop.top, crop.right),
        landscape = !landscape,
        markup = markup.map { it.remapped(PictureTurn.RIGHT) }
    )

    fun turnedCounterclockwise(): VideoEdits = copy(
        turns = turns - if (mirrored) -1 else 1,
        crop = CropRectNorm(crop.top, 1f - crop.right, crop.bottom, 1f - crop.left),
        landscape = !landscape,
        markup = markup.map { it.remapped(PictureTurn.LEFT) }
    )

    /** Back to the original shape, with drawings still in their place. */
    fun unshaped(landscape: Boolean): VideoEdits {
        var now = if (mirrored) flipped() else this
        while (now.quarterTurns != 0) now = if (now.quarterTurns == 3) now.turnedClockwise() else now.turnedCounterclockwise()
        return now.copy(straighten = 0f, crop = CropRectNorm(), aspect = CropAspect.FREE, landscape = landscape)
    }

    fun flipped(): VideoEdits = copy(
        mirrored = !mirrored,
        straighten = -straighten,
        crop = crop.copy(left = 1f - crop.right, right = 1f - crop.left),
        markup = markup.map { it.remapped(PictureTurn.MIRROR) }
    )

    companion object {
        const val ORIGINAL_LOOK = "original"
    }
}

/** A colour table changes one pixel at a time, so tools that look at neighbouring pixels are left out. */
internal fun videoColor(recipe: PhotoEditRecipe): PhotoEditRecipe =
    recipe.copy(clarity = 0f, sharpen = 0f, dehaze = 0f, vignette = 0f, grain = 0f, texture = 0f, denoise = 0f)

/**
 * The recipe as a lookup table: N wide, N * N high, with blue running across, green down and
 * red per block. Uses the photo engine, so a look is the same on photos and videos.
 */
internal fun buildColorTable(recipe: PhotoEditRecipe, size: Int = COLOR_TABLE_SIZE): IntArray {
    val table = IntArray(size * size * size)
    val top = size - 1
    var i = 0
    for (r in 0 until size) for (g in 0 until size) for (b in 0 until size) {
        table[i++] = (0xFF shl 24) or
            ((r * 255f / top).roundToInt() shl 16) or
            ((g * 255f / top).roundToInt() shl 8) or
            (b * 255f / top).roundToInt()
    }
    if (!videoColor(recipe).isNeutral) PhotoColorEngine.applyToPixels(table, size, size * size, videoColor(recipe))
    return table
}

internal data class FrameSize(val width: Int, val height: Int) {
    val shortSide: Int get() = min(width, height)
}

internal object VideoGeometry {
    fun oriented(source: FrameSize, edits: VideoEdits): FrameSize =
        if (edits.quarterTurns % 2 == 0) source else FrameSize(source.height, source.width)

    /** Final frame. Encoders want even sides. */
    fun output(source: FrameSize, edits: VideoEdits, maxShortSide: Int? = null): FrameSize {
        val full = oriented(source, edits)
        val w = (edits.crop.right - edits.crop.left) * full.width
        val h = (edits.crop.bottom - edits.crop.top) * full.height
        val scale = maxShortSide?.let { min(1f, it / min(w, h).coerceAtLeast(1f)) } ?: 1f
        fun even(v: Float) = max(16, (v * scale / 2f).roundToInt() * 2)
        return FrameSize(even(w), even(h))
    }

    /**
     * Where a source pixel lands, measured from the middle of the source frame and from the middle
     * of the kept part of the picture: [a, b, tx, c, d, ty]. Both y axes point down.
     */
    fun toKept(source: FrameSize, edits: VideoEdits): FloatArray {
        val full = oriented(source, edits)
        val (cq, sq) = when (edits.quarterTurns) {
            1 -> 0f to 1f
            2 -> -1f to 0f
            3 -> 0f to -1f
            else -> 1f to 0f
        }
        val m = if (edits.mirrored) -1f else 1f
        val fill = computeStraightenFillScale(edits.straighten, full.width.toFloat(), full.height.toFloat())
        val angle = if (abs(edits.straighten) < 0.05f) 0.0 else Math.toRadians(edits.straighten.toDouble())
        val c = cos(angle).toFloat() * fill
        val s = sin(angle).toFloat() * fill
        val cropX = ((edits.crop.left + edits.crop.right) / 2f - 0.5f) * full.width
        val cropY = ((edits.crop.top + edits.crop.bottom) / 2f - 0.5f) * full.height
        return floatArrayOf(
            c * m * cq - s * sq, -c * m * sq - s * cq, -cropX,
            s * m * cq + c * sq, -s * m * sq + c * cq, -cropY
        )
    }

    /** The same mapping between OpenGL frames, where both axes run from -1 to 1 and y points up. */
    fun toDeviceMatrix(source: FrameSize, edits: VideoEdits): FloatArray {
        val k = toKept(source, edits)
        val full = oriented(source, edits)
        val halfW = (edits.crop.right - edits.crop.left) * full.width / 2f
        val halfH = (edits.crop.bottom - edits.crop.top) * full.height / 2f
        val sx = source.width / 2f
        val sy = source.height / 2f
        return floatArrayOf(
            k[0] * sx / halfW, -k[1] * sy / halfW, k[2] / halfW,
            -k[3] * sx / halfH, k[4] * sy / halfH, -k[5] / halfH,
            0f, 0f, 1f
        )
    }

    /** The same mapping between bitmaps, for saving one frame as a photo. */
    fun toPixelMatrix(source: FrameSize, edits: VideoEdits, out: FrameSize): FloatArray {
        val k = toKept(source, edits)
        val full = oriented(source, edits)
        val zx = out.width / ((edits.crop.right - edits.crop.left) * full.width)
        val zy = out.height / ((edits.crop.bottom - edits.crop.top) * full.height)
        val cx = source.width / 2f
        val cy = source.height / 2f
        return floatArrayOf(
            k[0] * zx, k[1] * zx, (k[2] - k[0] * cx - k[1] * cy) * zx + out.width / 2f,
            k[3] * zy, k[4] * zy, (k[5] - k[3] * cx - k[4] * cy) * zy + out.height / 2f,
            0f, 0f, 1f
        )
    }

    /** How the preview has to scale, turn and shift the untouched video to show the same thing. */
    fun placement(source: FrameSize, edits: VideoEdits, viewW: Float, viewH: Float, whole: Boolean): VideoPlacement {
        val shown = if (whole) edits.copy(crop = CropRectNorm()) else edits
        val full = oriented(source, shown)
        val keptW = (shown.crop.right - shown.crop.left) * full.width
        val keptH = (shown.crop.bottom - shown.crop.top) * full.height
        val fit = min(viewW / keptW.coerceAtLeast(1f), viewH / keptH.coerceAtLeast(1f))
        val k = toKept(source, shown)
        val fill = computeStraightenFillScale(shown.straighten, full.width.toFloat(), full.height.toFloat())
        return VideoPlacement(
            scale = fit * fill,
            degrees = shown.straighten,
            turnDegrees = shown.turns * 90f,
            mirror = if (shown.mirrored) -1f else 1f,
            shiftX = k[2] * fit,
            shiftY = k[5] * fit,
            width = keptW * fit,
            height = keptH * fit
        )
    }
}

/** Turn first, then mirror, then straighten and shift. Kept apart so each can animate by itself. */
internal data class VideoPlacement(
    val scale: Float,
    val degrees: Float,
    val turnDegrees: Float,
    val mirror: Float,
    val shiftX: Float,
    val shiftY: Float,
    val width: Float,
    val height: Float
)

internal enum class VideoQuality(val label: String, val shortSide: Int?) {
    ORIGINAL("Original", null),
    FULL_HD("1080p", 1080),
    HD("720p", 720)
}

/** What saving will do, worked out before it starts so the sheet can say so. */
internal data class VideoSavePlan(
    val frame: FrameSize,
    val copiesStream: Boolean,
    val bitrate: Int,
    val estimatedBytes: Long
)

internal fun planVideoSave(
    source: FrameSize,
    durationMs: Long,
    sourceBitrate: Int,
    fps: Float,
    edits: VideoEdits,
    neutralColor: Boolean,
    quality: VideoQuality
): VideoSavePlan {
    val frame = VideoGeometry.output(source, edits, quality.shortSide)
    // Muting only drops a track; any other volume has to be encoded again.
    val soundCopies = !edits.hasSound || edits.volume <= 0.005f
    val shrinks = quality.shortSide != null && quality.shortSide < VideoGeometry.output(source, edits).shortSide
    val copies = neutralColor && !edits.hasGeometry && !edits.hasSpeed && soundCopies && !shrinks &&
        edits.kept.size == 1 && edits.music == null && edits.markup.isEmpty() &&
        (edits.isTrimmed(durationMs) || edits.hasSound)
    val outFps = (fps.takeIf { it in 1f..240f } ?: 30f).let { min(it * max(edits.speed, 1f), 60f) }
    val pixels = frame.width.toLong() * frame.height
    var rate = pixels * outFps * 0.19f
    if (sourceBitrate > 0) {
        // Never spend more than the original did for the same picture area.
        val area = pixels / (source.width.toFloat() * source.height)
        rate = min(rate, sourceBitrate * max(area, 0.12f) * max(1f, min(edits.speed, 2f)) * 1.15f)
    }
    val bitrate = rate.coerceIn(1_500_000f, 80_000_000f).toInt()
    val bits = (if (copies && sourceBitrate > 0) sourceBitrate else bitrate + 160_000).toLong()
    return VideoSavePlan(frame, copies, bitrate, bits * edits.outputMs / 8_000L)
}

/** Moves one end of the clip and keeps the shortest allowed length. */
internal fun VideoEdits.withStart(ms: Long): VideoEdits =
    copy(startMs = ms.coerceIn(0L, (endMs - MIN_CLIP_MS).coerceAtLeast(0L)))

internal fun VideoEdits.withEnd(ms: Long, durationMs: Long): VideoEdits =
    copy(endMs = ms.coerceIn(min(startMs + MIN_CLIP_MS, durationMs), durationMs))

internal fun formatClipTime(ms: Long): String {
    val tenths = (ms.coerceAtLeast(0L) + 50L) / 100L
    val seconds = tenths / 10
    val h = seconds / 3600
    val m = seconds / 60 % 60
    val s = seconds % 60
    return if (h > 0) "%d:%02d:%02d".format(java.util.Locale.US, h, m, s)
    else "%d:%02d.%d".format(java.util.Locale.US, m, s, tenths % 10)
}

internal fun formatSpeed(speed: Float): String =
    when (speed) {
        0.25f -> "¼×"
        0.5f -> "½×"
        else -> (if (speed % 1f == 0f) speed.toInt().toString() else speed.toString()) + "×"
    }

internal fun formatFileSize(bytes: Long): String = when {
    bytes >= 1_000_000_000L -> "%.1f GB".format(java.util.Locale.US, bytes / 1e9)
    bytes >= 10_000_000L -> "${bytes / 1_000_000L} MB"
    else -> "%.1f MB".format(java.util.Locale.US, bytes / 1e6)
}

internal fun cropForAspect(aspect: CropAspect, landscape: Boolean, imageRatio: Float): CropRectNorm? {
    val normRatio = (aspect.effectiveRatio(imageRatio, landscape) ?: return null) / imageRatio
    return if (normRatio >= 1f) {
        val top = (1f - (1f / normRatio).coerceIn(0.15f, 1f)) / 2f
        CropRectNorm(0f, top, 1f, 1f - top)
    } else {
        val left = (1f - normRatio.coerceIn(0.15f, 1f)) / 2f
        CropRectNorm(left, 0f, 1f - left, 1f)
    }
}
