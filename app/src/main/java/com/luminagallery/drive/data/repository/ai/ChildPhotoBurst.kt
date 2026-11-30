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
    private val byAlbum = HashMap<Pair<Boolean, String>, TreeMap<Long, Frame>>()

    fun record(item: MediaItem, box: FaceBox) {
        val album = albumKey(item) ?: return
        if (box.left !in 0f..1f || box.right !in 0f..1f || box.top !in 0f..1f || box.bottom !in 0f..1f ||
            box.width !in 0.01f..0.50f || box.height !in 0.01f..0.50f) return
        byAlbum.getOrPut(album) { TreeMap() }.putIfAbsent(item.createdTimeEpochMs, Frame(item.id, item.aspectRatio, box))
    }

    fun nearbyBox(item: MediaItem): FaceBox? {
        val album = albumKey(item) ?: return null
        val times = byAlbum[album] ?: return null
        val time = item.createdTimeEpochMs
        if (times[time]?.id == item.id) return null
        // Imports can give many unrelated files the same timestamp. Use distinct capture times.
        val before = times.subMap(time - WINDOW_MS, true, time, false).descendingMap()
        val after = times.subMap(time, false, time.coerceAtMost(Long.MAX_VALUE - WINDOW_MS) + WINDOW_MS, true)
        fun compatible(entry: Map.Entry<Long, Frame>) =
            entry.value.id != item.id && abs(entry.value.aspect / item.aspectRatio - 1f) <= 0.08f
        val previous = before.entries.firstOrNull(::compatible)
        val next = after.entries.firstOrNull(::compatible)
        return listOfNotNull(previous, next).minByOrNull { abs(it.key - time) }?.value?.box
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
