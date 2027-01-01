package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import kotlin.math.abs
import kotlin.math.hypot

/**
 * Pure-Kotlin helper module for two high-value recognition edge cases:
 *  1. **Occluded Known-Person Matching (`findOccludedKnownPersonMatch`):**
 *     Recovers heavily occluded foreground faces (hand/cup/toothbrush over mouth, scarf, looking down)
 *     ONLY for already-established known people (`isNamed || sampleCount >= 3`) using upper-face
 *     embedding resemblance + strict rival margin (`>= 0.10`) corroborated by same-outing OSNet-AIN
 *     outfit (`>= 0.72`) OR `>= 2` shared co-occurring companions in the same photo (`isNoDrift = true`).
 *  2. **Spatially-Linked Top-Quality Video Tracklet Matching (`matchSpatiallyTrackedVideoHumans`):**
 *     Groups unmatched observations across adjacent video keyframes by bounding-box spatial continuity
 *     + inter-frame appearance similarity, pools the top-2 sharpest frames of each tracklet (preventing
 *     motion-blurred frames from diluting sharp frames!), and matches established known people with
 *     strict rival margin (`>= 0.11`, `isNoDrift = true`).
 */
internal object VideoAndOcclusionMatcher {

    private const val OUTING_WINDOW_MS: Long = 4L * 3_600_000L

    /**
     * Attempts a strictly guarded, no-drift match for a heavily occluded adult face against
     * established known human clusters (`isNamed || sampleCount >= 3`).
     */
    fun findOccludedKnownPersonMatch(
        faceEmbedding: FloatArray,
        faceTorsoDescriptor: FloatArray?,
        photoEpochMs: Long,
        coOccurringPersonIdsInPhoto: Set<String>,
        candidates: List<FaceClusteringEngine.ClusterCandidate>,
        forbiddenPersonIds: Set<String>,
        alreadyUsedPersonIds: Set<String>
    ): FaceClusteringEngine.MatchResult? {
        if (faceEmbedding.isEmpty() || !FaceClusteringEngine.isArcFace512(faceEmbedding.size)) return null
        val faceInv = FaceClusteringEngine.computeInvNorm(faceEmbedding)
        if (faceInv <= 0f) return null
        val hasDeepTorso = faceTorsoDescriptor != null &&
            FaceClusteringEngine.isDeepTorsoDescriptor(faceTorsoDescriptor)

        fun bestFaceSimFor(c: FaceClusteringEngine.ClusterCandidate): Float {
            if (c.centroid.size != faceEmbedding.size) return -1f
            var best = FaceClusteringEngine.fastCosineSimilarity(
                faceEmbedding, faceInv, c.centroid, c.centroidInvNorm
            )
            for (p in c.prototypes) {
                if (p.embedding.size != faceEmbedding.size) continue
                val s = FaceClusteringEngine.fastCosineSimilarity(
                    faceEmbedding, faceInv, p.embedding, p.invNorm
                )
                if (s > best) best = s
            }
            for (m in c.memberReviewEmbeddings) {
                if (m.size != faceEmbedding.size) continue
                val s = FaceClusteringEngine.fastCosineSimilarity(
                    faceEmbedding, faceInv, m, FaceClusteringEngine.computeInvNorm(m)
                )
                if (s > best) best = s
            }
            return best
        }

        fun bestSameOutingTorsoSim(c: FaceClusteringEngine.ClusterCandidate): Float {
            if (!hasDeepTorso || faceTorsoDescriptor == null || photoEpochMs <= 0L) return -1f
            var best = -1f
            for (m in c.recentMoments) {
                if (m.epochMs <= 0L || abs(m.epochMs - photoEpochMs) > OUTING_WINDOW_MS) continue
                val td = m.torsoDescriptor ?: continue
                if (!FaceClusteringEngine.isDeepTorsoDescriptor(td)) continue
                val s = FaceClusteringEngine.computeTorsoSimilarity(faceTorsoDescriptor, td)
                if (s > best) best = s
            }
            return best
        }

        fun isNegativeVetoed(c: FaceClusteringEngine.ClusterCandidate, sim: Float): Boolean {
            for (k in c.negativePrototypes.indices) {
                val neg = c.negativePrototypes[k]
                if (neg.size != faceEmbedding.size) continue
                val nSim = FaceClusteringEngine.fastCosineSimilarity(
                    faceEmbedding, faceInv, neg, c.negativeInvNorms[k]
                )
                if (nSim >= sim - 0.04f && nSim >= 0.34f) return true
            }
            return false
        }

        var bestCand: FaceClusteringEngine.ClusterCandidate? = null
        var bestFaceSim = -1f
        var bestTorsoSim = -1f
        var bestSharedCompanions = 0
        var bestEffectiveScore = -1f
        var secondFaceSim = -1f
        var secondTorsoSim = -1f

        // First measure global face & torso similarities across ALL clusters (including forbidden/used!)
        // so rival margins are computed honestly against every person in the library.
        val faceSims = HashMap<String, Float>(candidates.size)
        val torsoSims = HashMap<String, Float>(candidates.size)
        for (c in candidates) {
            if (c.entityKind != PersonClusterEntity.KIND_HUMAN) continue
            val fs = bestFaceSimFor(c)
            faceSims[c.personId] = fs
            val ts = bestSameOutingTorsoSim(c)
            if (ts >= 0f) torsoSims[c.personId] = ts
        }

        for (c in candidates) {
            if (c.entityKind != PersonClusterEntity.KIND_HUMAN) continue
            if (c.ageBand.isYouth) continue
            if (!c.isNamed && c.sampleCount < 3) continue
            if (c.personId in forbiddenPersonIds || c.personId in alreadyUsedPersonIds) continue
            val fs = faceSims[c.personId] ?: continue
            if (fs < 0.33f) continue
            if (isNegativeVetoed(c, fs)) continue
            val ts = torsoSims[c.personId] ?: -1f
            val sharedComps = if (coOccurringPersonIdsInPhoto.isEmpty()) 0 else {
                coOccurringPersonIdsInPhoto.count { pid ->
                    pid != c.personId && (c.companionAdultCounts[pid] ?: 0) >= 2
                }
            }
            val qualifies = (fs >= 0.33f && ts >= 0.72f) ||
                (fs >= 0.36f && sharedComps >= 2) ||
                (fs >= 0.44f)
            if (!qualifies) continue
            val eff = fs + (if (ts >= 0.72f) (ts - 0.65f) * 0.25f else 0f) + (if (sharedComps >= 2) 0.04f else 0f)
            if (eff > bestEffectiveScore) {
                bestEffectiveScore = eff
                bestCand = c
                bestFaceSim = fs
                bestTorsoSim = ts
                bestSharedCompanions = sharedComps
            }
        }
        val winner = bestCand ?: return null

        // Strict global rival margin against EVERY other human cluster in the library
        for (c in candidates) {
            if (c.personId == winner.personId || c.entityKind != PersonClusterEntity.KIND_HUMAN) continue
            val fs = faceSims[c.personId] ?: -1f
            if (fs > secondFaceSim) secondFaceSim = fs
            val ts = torsoSims[c.personId] ?: -1f
            if (ts > secondTorsoSim) secondTorsoSim = ts
        }
        val faceMargin = if (secondFaceSim >= 0f) bestFaceSim - secondFaceSim else 1f
        val torsoMargin = if (bestTorsoSim >= 0f && secondTorsoSim >= 0f) bestTorsoSim - secondTorsoSim else 1f

        val requiredFloor = when {
            bestFaceSim >= 0.33f && bestTorsoSim >= 0.72f && faceMargin >= 0.09f && torsoMargin >= 0.07f -> 0.33f
            bestFaceSim >= 0.36f && bestSharedCompanions >= 2 && faceMargin >= 0.10f -> 0.36f
            bestFaceSim >= 0.44f && faceMargin >= 0.12f -> 0.44f
            else -> return null
        }

        return FaceClusteringEngine.MatchResult(
            personId = winner.personId,
            similarity = bestFaceSim,
            rawVisualSimilarity = bestFaceSim,
            requiredThreshold = requiredFloor
        )
    }

    /**
     * Groups unmatched observations from a single video clip into spatially-linked tracklets
     * (bounding-box overlap / proximity across adjacent keyframes + inter-frame appearance
     * coherence), pools ONLY the top-2 sharpest frames of each tracklet so motion-blurred frames
     * cannot dilute clean keyframes, and matches against established known human clusters.
     */
    fun matchSpatiallyTrackedVideoHumans(
        observations: List<FaceClusteringEngine.VideoTrackObservation>,
        candidates: List<FaceClusteringEngine.ClusterCandidate>,
        alreadyUsedPersonIds: Set<String>,
        rejectedPairs: Set<String> = emptySet()
    ): List<FaceClusteringEngine.PooledVideoTrackMatch> {
        if (observations.size < 2 || candidates.isEmpty()) return emptyList()
        val validObs = observations.filter {
            it.embedding.isNotEmpty() && FaceClusteringEngine.isArcFace512(it.embedding.size)
        }
        if (validObs.size < 2) return emptyList()

        // Build spatially & visually coherent tracklets across distinct keyframes
        val n = validObs.size
        val parent = IntArray(n) { it }
        fun find(x: Int): Int {
            var r = x
            while (parent[r] != r) r = parent[r]
            return r
        }
        for (i in 0 until n) {
            val a = validObs[i]
            val boxA = PersonMemoryEngine.FaceBox(a.bboxLeft, a.bboxTop, a.bboxRight, a.bboxBottom)
            val invA = FaceClusteringEngine.computeInvNorm(a.embedding)
            for (j in (i + 1) until n) {
                val b = validObs[j]
                if (a.frameIndex == b.frameIndex) continue
                if (abs(a.frameIndex - b.frameIndex) > 2) continue
                if (a.embedding.size != b.embedding.size) continue
                val boxB = PersonMemoryEngine.FaceBox(b.bboxLeft, b.bboxTop, b.bboxRight, b.bboxBottom)
                val iou = PersonMemoryEngine.computeIoU(boxA, boxB)
                val centerDist = hypot(
                    (boxA.centerX - boxB.centerX).toDouble(),
                    (boxA.centerY - boxB.centerY).toDouble()
                ).toFloat()
                if (iou < 0.25f && centerDist > 0.18f) continue
                val sim = FaceClusteringEngine.fastCosineSimilarity(
                    a.embedding, invA, b.embedding, FaceClusteringEngine.computeInvNorm(b.embedding)
                )
                if (sim < 0.45f) continue
                val ra = find(i)
                val rb = find(j)
                if (ra != rb) parent[rb] = ra
            }
        }

        val groups = HashMap<Int, MutableList<FaceClusteringEngine.VideoTrackObservation>>()
        for (i in 0 until n) {
            groups.getOrPut(find(i)) { mutableListOf() }.add(validObs[i])
        }

        val usedIds = HashSet<String>(alreadyUsedPersonIds)
        val matches = ArrayList<FaceClusteringEngine.PooledVideoTrackMatch>()

        for (tracklet in groups.values) {
            val distinctFrames = tracklet.map { it.frameIndex }.distinct()
            if (distinctFrames.size < 2) continue
            // Pick top-2 highest-quality observations from distinct frames so blurry frames don't dilute!
            val bestPerFrame = tracklet
                .groupBy { it.frameIndex }
                .values
                .map { frameObs -> frameObs.maxBy { it.qualityScore } }
                .sortedByDescending { it.qualityScore }
            val topSharp = bestPerFrame.take(2)
            val rep = topSharp.first()
            val dim = rep.embedding.size
            val pooled = FloatArray(dim)
            for (o in topSharp) {
                val w = o.qualityScore.coerceIn(0.35f, 1.0f)
                val inv = FaceClusteringEngine.computeInvNorm(o.embedding)
                if (inv <= 0f) continue
                for (k in 0 until dim) pooled[k] += (o.embedding[k] * inv) * w
            }
            val pInv = FaceClusteringEngine.computeInvNorm(pooled)
            if (pInv <= 0f) continue
            for (k in 0 until dim) pooled[k] *= pInv

            var bestCand: FaceClusteringEngine.ClusterCandidate? = null
            var bestSim = -1f
            var secondSim = -1f
            for (c in candidates) {
                if (c.entityKind != PersonClusterEntity.KIND_HUMAN || c.centroid.size != dim) continue
                var sim = FaceClusteringEngine.fastCosineSimilarity(pooled, 1f, c.centroid, c.centroidInvNorm)
                for (p in c.prototypes) {
                    if (p.embedding.size != dim) continue
                    val ps = FaceClusteringEngine.fastCosineSimilarity(pooled, 1f, p.embedding, p.invNorm)
                    if (ps > sim) sim = ps
                }
                for (m in c.memberReviewEmbeddings) {
                    if (m.size != dim) continue
                    val ms = FaceClusteringEngine.fastCosineSimilarity(pooled, 1f, m, FaceClusteringEngine.computeInvNorm(m))
                    if (ms > sim) sim = ms
                }
                val eligible = !c.ageBand.isYouth &&
                    (c.isNamed || c.sampleCount >= 3) &&
                    c.personId !in usedIds &&
                    c.negativePrototypes.indices.none { k ->
                        val neg = c.negativePrototypes[k]
                        neg.size == dim && FaceClusteringEngine.fastCosineSimilarity(pooled, 1f, neg, c.negativeInvNorms[k]) >= sim - 0.04f
                    }
                if (eligible && sim > bestSim) {
                    if (bestCand != null && bestSim > secondSim) secondSim = bestSim
                    bestSim = sim
                    bestCand = c
                } else if (sim > secondSim) {
                    secondSim = sim
                }
            }
            val winner = bestCand ?: continue
            val margin = if (secondSim >= 0f) bestSim - secondSim else 1f
            if (bestSim >= 0.40f && margin >= 0.11f) {
                usedIds.add(winner.personId)
                matches.add(
                    FaceClusteringEngine.PooledVideoTrackMatch(
                        representativeFrameIndex = rep.frameIndex,
                        representativeObservationIndex = rep.observationIndex,
                        personId = winner.personId,
                        pooledSimilarity = bestSim,
                        memberFrameCount = topSharp.size
                    )
                )
            }
        }
        return matches
    }
}
