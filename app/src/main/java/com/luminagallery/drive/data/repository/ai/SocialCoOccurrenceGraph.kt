package com.luminagallery.drive.data.repository.ai

import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin Personal Gallery Social Co-Occurrence Graph (`SocialCoOccurrenceGraph`).
 *
 * Breaks through the single-photo Bayes accuracy ceiling by modeling WHO actually belongs to the
 * user's real-life social circle using multi-day co-occurrence and smoothed Pointwise Mutual
 * Information (PMI) across the user's own photo library — zero extra neural inference!
 *
 * - Identifies the camera owner / `egoPersonId` from front-camera selfie frequency.
 * - Counts distinct UTC calendar days (`epochMs / 86_400_000L`) so burst spam from 1 event never
 *   masquerades as an established friend.
 */
internal object SocialCoOccurrenceGraph {

    private const val MS_PER_DAY = 86_400_000L
    private const val MIN_EGO_SELFIE_COUNT = 2
    private const val PMI_EPS = 1e-4

    data class SocialGraph(
        val egoPersonId: String?,
        val totalDays: Int,
        val personDayCounts: Map<String, Int>,
        val pairDayCounts: Map<Pair<String, String>, Int>,
        val namedOrFavoriteIds: Set<String>
    ) {
        /**
         * Returns smoothed `[0..1]` social affinity for [candidatePersonId] given the other
         * [coPresentPersonIds] in this photo (never counts self!).
         */
        fun scoreCandidateAffinity(
            candidatePersonId: String?,
            coPresentPersonIds: Set<String>
        ): Float {
            if (candidatePersonId.isNullOrBlank()) return 0f
            if (candidatePersonId in namedOrFavoriteIds) return 1.0f
            val candDays = personDayCounts[candidatePersonId] ?: 0
            if (candDays <= 0) return 0f

            // Base recurrence prior (1 day -> 0, 2 days -> 0.25, 3 -> 0.50, 5+ -> 0.72)
            var best = when {
                candDays >= 5 -> 0.72f
                candDays >= 3 -> 0.50f
                candDays == 2 -> 0.25f
                else -> 0f
            }

            // Multi-day PMI with camera owner (ego)
            val ego = egoPersonId
            if (ego != null && ego != candidatePersonId) {
                val egoScore = pairAffinity(candidatePersonId, ego)
                if (egoScore > best) best = egoScore
            }

            // Multi-day PMI with any co-present person in this exact photo
            for (peer in coPresentPersonIds) {
                if (peer.isBlank() || peer == candidatePersonId) continue
                val peerBoost = if (peer in namedOrFavoriteIds) 1.0f else 0.88f
                val s = pairAffinity(candidatePersonId, peer) * peerBoost
                if (s > best) best = s
            }
            return best.coerceIn(0f, 1f)
        }

        /**
         * Computes smoothed PMI affinity in `[0..1]` between two people across distinct days.
         * Requires `>= 2` shared calendar days so a single group photo never links two strangers.
         */
        fun pairAffinity(personA: String, personB: String): Float {
            if (personA == personB || totalDays <= 0) return 0f
            val key = canonicalPair(personA, personB)
            val shared = pairDayCounts[key] ?: 0
            if (shared < 2) return 0f
            val da = personDayCounts[personA] ?: return 0f
            val db = personDayCounts[personB] ?: return 0f
            val denom = max(1.0, totalDays.toDouble())
            val pAB = shared.toDouble() / denom
            val pA = da.toDouble() / denom
            val pB = db.toDouble() / denom
            val pmi = ln((pAB + PMI_EPS) / (pA * pB + PMI_EPS))
            // Require strictly positive PMI (co-occurring more often than independent chance),
            // except tiny 2-day libraries where both people appear together on every single day.
            if (pmi <= 0.0 && !(shared == totalDays && shared >= 2)) return 0f
            // Map PMI in [0..3.0] -> [0.35..1.0], scaled smoothly by shared-day volume
            val pmiNorm = ((pmi.toFloat()) / 3.0f).coerceIn(0f, 1f)
            val dayFactor = (shared.toFloat() / 4.0f).coerceIn(0.55f, 1.0f)
            return ((0.35f + 0.65f * pmiNorm) * dayFactor).coerceIn(0f, 1f)
        }
    }

    val EMPTY = SocialGraph(
        egoPersonId = null,
        totalDays = 0,
        personDayCounts = emptyMap(),
        pairDayCounts = emptyMap(),
        namedOrFavoriteIds = emptySet()
    )

    private fun canonicalPair(a: String, b: String): Pair<String, String> =
        if (a <= b) a to b else b to a

    /**
     * Builds the social co-occurrence graph from `(photoId, personId, epochMs)` tuples,
     * front-camera selfie counts, and named/favorite person IDs.
     */
    fun buildFromAppearances(
        appearances: List<Triple<String, String, Long>>,
        frontSelfieCounts: Map<String, Int> = emptyMap(),
        namedOrFavoritePersonIds: Set<String> = emptySet()
    ): SocialGraph {
        if (appearances.isEmpty()) return EMPTY
        val tz = java.util.TimeZone.getDefault()
        fun localDayKey(epochMs: Long): Long = (epochMs + tz.getOffset(epochMs)) / MS_PER_DAY
        val allDays = HashSet<Long>()
        val personDays = HashMap<String, MutableSet<Long>>()
        // Track actual co-presence within the SAME photo (or within a rolling 6-hour outing session
        // that works cleanly across midnight!) so strangers photographed separately never create fake links.
        val photoPeople = HashMap<String, MutableSet<String>>()
        val photoDay = HashMap<String, Long>()
        val datedEvents = ArrayList<Pair<Long, String>>(appearances.size)

        for ((photoId, personId, epochMs) in appearances) {
            if (personId.isBlank()) continue
            val hasValidDate = epochMs > 0L
            val day = if (hasValidDate) localDayKey(epochMs) else Long.MIN_VALUE
            if (hasValidDate) {
                allDays.add(day)
                personDays.getOrPut(personId) { HashSet() }.add(day)
                datedEvents.add(epochMs to personId)
            }
            if (photoId.isNotBlank()) {
                photoPeople.getOrPut(photoId) { HashSet() }.add(personId)
                if (hasValidDate) photoDay.putIfAbsent(photoId, day)
            }
        }

        // Count distinct calendar days on which (A, B) shared an actual photo OR appeared within 6h
        val pairDistinctDays = HashMap<Pair<String, String>, MutableSet<Long>>()
        for ((photoId, people) in photoPeople) {
            if (people.size < 2 || people.size > 40) continue
            val day = photoDay[photoId] ?: continue
            val list = people.toList()
            for (i in 0 until list.size) {
                for (j in i + 1 until list.size) {
                    pairDistinctDays.getOrPut(canonicalPair(list[i], list[j])) { HashSet() }.add(day)
                }
            }
        }
        val sessionWindowMs = 6L * 3_600_000L
        if (datedEvents.size >= 2) {
            datedEvents.sortBy { it.first }
            // Partition into contiguous rolling 6-hour outing blocks (crossing midnight seamlessly!)
            var blockStart = 0
            while (blockStart < datedEvents.size) {
                var blockEnd = blockStart + 1
                while (blockEnd < datedEvents.size &&
                    datedEvents[blockEnd].first - datedEvents[blockEnd - 1].first <= sessionWindowMs &&
                    datedEvents[blockEnd].first - datedEvents[blockStart].first <= 18L * 3_600_000L
                ) {
                    blockEnd++
                }
                if (blockEnd - blockStart >= 2) {
                    val personTimes = HashMap<String, MutableList<Long>>()
                    for (idx in blockStart until blockEnd) {
                        val (ts, pid) = datedEvents[idx]
                        personTimes.getOrPut(pid) { ArrayList(2) }.add(ts)
                    }
                    if (personTimes.size in 2..40) {
                        val anchorDay = localDayKey(datedEvents[blockStart].first)
                        val entries = personTimes.entries.toList()
                        for (i in 0 until entries.size) {
                            val (pidA, timesA) = entries[i]
                            for (j in i + 1 until entries.size) {
                                val (pidB, timesB) = entries[j]
                                val key = canonicalPair(pidA, pidB)
                                if (pairDistinctDays[key]?.contains(anchorDay) == true) continue
                                val closeInSession = timesA.any { ta ->
                                    timesB.any { tb -> kotlin.math.abs(ta - tb) <= sessionWindowMs }
                                }
                                if (closeInSession) {
                                    pairDistinctDays.getOrPut(key) { HashSet() }.add(anchorDay)
                                }
                            }
                        }
                    }
                }
                blockStart = blockEnd
            }
        }
        val pairDays = pairDistinctDays.mapValues { it.value.size }

        val ego = frontSelfieCounts.entries
            .filter { it.key.isNotBlank() && it.value >= MIN_EGO_SELFIE_COUNT }
            .maxByOrNull { it.value }
            ?.key

        return SocialGraph(
            egoPersonId = ego,
            totalDays = max(1, allDays.size),
            personDayCounts = personDays.mapValues { it.value.size },
            pairDayCounts = pairDays,
            namedOrFavoriteIds = namedOrFavoritePersonIds
        )
    }

    /**
     * Convenience helper for turning a photo's known/co-present IDs into a bounded `[0..1]`
     * companion boost.
     */
    fun combineWithExistingPrior(existingPrior: Float, socialAffinity: Float): Float =
        max(existingPrior.coerceIn(0f, 1f), min(1f, socialAffinity.coerceIn(0f, 1f) * 0.90f))
}
