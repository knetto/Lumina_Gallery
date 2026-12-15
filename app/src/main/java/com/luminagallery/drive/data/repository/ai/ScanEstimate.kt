package com.luminagallery.drive.data.repository.ai

/** One estimate per uninterrupted pass. Feed monotonic time and successfully completed items. */
internal class ScanEstimate {
    private var startMs = 0L
    private var startCount = 0
    private var lastCount = -1
    private var total = -1

    fun update(done: Int, remaining: Int, nowMs: Long): Long? {
        if (done == 0 || done < lastCount || total != done + remaining || nowMs < startMs) {
            startMs = nowMs
            startCount = done
            total = done + remaining
        }
        lastCount = done
        val samples = done - startCount
        val elapsed = nowMs - startMs
        if (remaining <= 0 || samples < 3 || elapsed < 3000L) return null
        return (elapsed.toDouble() * remaining / samples).toLong()
    }
}

internal fun formatScanEta(ms: Long): String {
    val minutes = (ms / 60000.0 + .5).toLong()
    return when {
        ms < 60000 -> "Under a minute left"
        minutes < 60 -> "About $minutes min left"
        minutes % 60 == 0L -> "About ${minutes / 60} h left"
        else -> "About ${minutes / 60} h ${minutes % 60} min left"
    }
}

internal fun scanPercent(indexed: Int, total: Int): Int =
    if (total <= 0) 0 else (indexed.coerceIn(0, total) * 100L / total).toInt()
