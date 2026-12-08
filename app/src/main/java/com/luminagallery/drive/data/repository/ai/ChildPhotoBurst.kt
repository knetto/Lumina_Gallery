package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.TileRegion
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.domain.model.MediaItem
import java.util.TreeMap
import kotlin.math.abs
import kotlin.math.roundToInt

/** Remembers a crop location, never a person's identity. Coordinates are in the upright image. */
internal class ChildPhotoBurst {
    private data class Frame(val id: String, val aspect: Float, val box: FaceBox)
    private val byAlbum = HashMap<Pair<Boolean, String>, TreeMap<Long, MutableList<Frame>>>()

    fun record(item: MediaItem, box: FaceBox) {
        val album = albumKey(item) ?: return
        if (box.left !in 0f..1f || box.right !in 0f..1f || box.top !in 0f..1f || box.bottom !in 0f..1f ||
            box.width !in 0.01f..0.50f || box.height !in 0.01f..0.50f) return
        val bucket = byAlbum.getOrPut(album) { TreeMap() }.getOrPut(item.createdTimeEpochMs) { ArrayList(2) }
        // Retain up to 4 distinct child/small-face crops per burst frame so multi-child photos rescue every sibling!
        if (bucket.size >= MAX_FRAMES_PER_TIMESTAMP) return
        if (bucket.any { it.id == item.id && PersonMemoryEngine.computeIoU(it.box, box) >= 0.45f }) return
        bucket.add(Frame(item.id, item.aspectRatio, box))
    }

    fun nearbyBox(item: MediaItem): FaceBox? = nearbyBoxes(item).firstOrNull()

    fun nearbyBoxes(item: MediaItem): List<FaceBox> {
        val album = albumKey(item) ?: return emptyList()
        val times = byAlbum[album] ?: return emptyList()
        val time = item.createdTimeEpochMs
        if (times[time]?.any { it.id == item.id } == true) return emptyList()
        // Imports can give many unrelated files the same timestamp. Use distinct capture times.
        val before = times.subMap(time - WINDOW_MS, true, time, false).descendingMap()
        val after = times.subMap(time, false, time.coerceAtMost(Long.MAX_VALUE - WINDOW_MS) + WINDOW_MS, true)
        fun compatibleFrames(entry: Map.Entry<Long, MutableList<Frame>>): List<Frame> =
            entry.value.filter { it.id != item.id && abs(it.aspect / item.aspectRatio - 1f) <= 0.08f }
        val previous = before.entries.firstNotNullOfOrNull { e ->
            compatibleFrames(e).takeIf { it.isNotEmpty() }?.let { e.key to it }
        }
        val next = after.entries.firstNotNullOfOrNull { e ->
            compatibleFrames(e).takeIf { it.isNotEmpty() }?.let { e.key to it }
        }
        return listOfNotNull(previous, next)
            .minByOrNull { abs(it.first - time) }
            ?.second
            ?.map { it.box }
            ?: emptyList()
    }

    private fun albumKey(item: MediaItem): Pair<Boolean, String>? {
        val album = item.parentId ?: return null
        if (album.isBlank() || item.isVideo || item.isRaw || item.dateRecoveredFromFilename ||
            item.createdTimeEpochMs <= 0L || (item.effectiveWidth ?: 0) <= 0 || (item.effectiveHeight ?: 0) <= 0
        ) return null
        return item.isLocal to album
    }

    companion object {
        const val WINDOW_MS = 30_000L
        private const val MAX_FRAMES_PER_TIMESTAMP = 4

        fun searchTile(box: FaceBox, width: Int, height: Int): TileRegion? {
            val shortEdge = minOf(width, height)
            if (shortEdge < 160) return null
            val faceSize = maxOf(box.width * width, box.height * height)
            if (faceSize > shortEdge * 0.50f) return null
            val side = (faceSize * 3f).coerceIn(shortEdge * 0.35f, shortEdge * 0.85f).roundToInt()
            val left = (box.centerX * width - side * 0.5f).roundToInt().coerceIn(0, width - side)
            val top = (box.centerY * height - side * 0.5f).roundToInt().coerceIn(0, height - side)
            return TileRegion(left, top, side, side)
        }
    }
}
