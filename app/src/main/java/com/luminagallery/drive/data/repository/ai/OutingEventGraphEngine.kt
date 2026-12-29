package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin, zero-Android-dependency **Multi-Photo Trip / Outing Event Graph Engine**.
 *
 * Breaks through the single-photo role & identity Bayes ceiling with zero extra neural inference
 * by jointly resolving people across contiguous photo outings (`<= 6h` temporal gap or same-day
 * GPS venue within `500m`), collapsing rapid bursts (`<= 45s`) into distinct moments so burst
 * spam of a passing stranger never masquerades as recurrence:
 *
 *  1. **Outing Companion Promotion:** Rescues candid / averted / profile faces stored in
 *     `background_face_memory` when they match an established attendee present in the SAME outing
 *     (via face identity OR same-outing deep outfit + head-and-shoulders consensus), or when an
 *     unnamed travel companion recurs across `>= 2` distinct non-burst moments of the outing.
 *  2. **Outing Outfit Split Bridge:** Links stranded unnamed `1..2`-photo fragments (e.g., 90°
 *     side profile or sunglasses) taken during an outing to an established attendee present in
 *     the exact same outing via strict face + deep body/head-shoulders consensus & rival margins.
 *  3. **Outing Single-Moment Bystander Identification:** Flags uncurated 1-moment strangers in
 *     multi-moment outings (`>= 3` distinct moments) who appear in zero other moments of the trip
 *     (e.g., scenic-landmark passersby & phone-at-ear strangers) for reversible demotion into
 *     `background_face_memory`.
 *  4. **Rich Multi-Photo Outing Priors for Qwen3.5-2B:** Computes exact per-face outing recurrence
 *     (`distinctMomentsInOuting / totalOutingMoments`) to unlock `CONFIDENT_B` companion blind
 *     spots and inject cross-photo evidence that single-frame VLMs cannot observe.
 */
internal object OutingEventGraphEngine {

    /** Maximum gap between consecutive photos belonging to the same outing session. */
    const val OUTING_SESSION_GAP_MS: Long = 6L * 3_600_000L
    /** Same-day GPS venue radius (meters) that keeps a day trip unified across a >6h photo lull. */
    const val SAME_DAY_VENUE_RADIUS_METERS: Double = 500.0
    /** Rapid burst window collapsed into a single moment so bursts never fake recurrence. */
    const val BURST_MOMENT_GAP_MS: Long = 45_000L
    /** Minimum separation between two sightings to count as distinct moments of a companion. */
    const val MIN_COMPANION_DISTINCT_MOMENT_GAP_MS: Long = 3L * 60_000L
    /** Maximum elapsed gap within an outing for clothing/outfit bridging (4 hours). */
    const val OUTFIT_BRIDGE_MAX_GAP_MS: Long = 4L * 3_600_000L
    /** Minimum distinct moments in an outing before single-moment bystander evidence activates. */
    const val MIN_OUTING_MOMENTS_FOR_BYSTANDER_CHECK: Int = 3
    const val MIN_OUTING_MOMENTS_FOR_TRANSIENT_PRIOR: Int = 4

    private const val MS_PER_DAY: Long = 86_400_000L

    data class OutingPhotoMeta(
        val itemId: String,
        val photoEpochMs: Long,
        val albumId: String = "",
        val latitude: Double? = null,
        val longitude: Double? = null
    )

    data class OutingSession(
        val outingId: Int,
        val itemIds: Set<String>,
        val momentIdByItem: Map<String, Int>,
        val totalDistinctMoments: Int,
        val startEpochMs: Long,
        val endEpochMs: Long
    )

    data class OutingActiveFace(
        val faceId: String,
        val itemId: String,
        val personId: String,
        val embedding: FloatArray,
        val torsoDescriptor: FloatArray? = null,
        val qualityScore: Float = 0.7f,
        val ageBand: FaceClusteringEngine.FaceAgeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
        val photoEpochMs: Long = 0L,
        val isNamedOrFavoriteOwner: Boolean = false,
        val isUserConfirmed: Boolean = false,
        val isManualOrTap: Boolean = false,
        val isVlmRescued: Boolean = false,
        val isNoDrift: Boolean = false,
        val ownerSampleCount: Int = 1,
        val ownerMemoryId: String? = null,
        val photoActiveFaceCount: Int = 1,
        val roleProb: Float = -1f,
        val modelVersion: Int = 0
    )

    data class OutingBgSighting(
        val bgFaceId: String,
        val itemId: String,
        val embedding: FloatArray,
        val torsoDescriptor: FloatArray? = null,
        val bboxLeft: Float = 0f,
        val bboxTop: Float = 0f,
        val bboxRight: Float = 0f,
        val bboxBottom: Float = 0f,
        val qualityScore: Float = 0.5f,
        val ageBand: FaceClusteringEngine.FaceAgeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
        val photoEpochMs: Long = 0L,
        val modelVersion: Int = 0
    )

    data class OutingBgPromotion(
        val sighting: OutingBgSighting,
        val targetPersonId: String,
        val faceSimilarity: Float,
        val bodySimilarity: Float,
        val usedOutfitBridge: Boolean
    )

    data class OutingSingletonBridge(
        val faceId: String,
        val itemId: String,
        val sourcePersonId: String,
        val targetPersonId: String,
        val faceSimilarity: Float,
        val bodySimilarity: Float
    )

    data class OutingFacePrior(
        val distinctMomentsInOuting: Int,
        val totalOutingMoments: Int,
        val matchesOutingAttendee: Boolean,
        val isOutingRecurringSubject: Boolean,
        val isOutingTransientStranger: Boolean
    )

    data class OutingGraphResult(
        val sessions: List<OutingSession>,
        val backgroundPromotions: List<OutingBgPromotion>,
        val recurringCompanionGroups: List<List<OutingBgSighting>>,
        val singletonOutfitBridges: List<OutingSingletonBridge>,
        val singleMomentBystanderFaceIds: Set<String>,
        val priorsByFaceOrBgId: Map<String, OutingFacePrior>
    )

    /**
     * Partitions dated photos into contiguous outing sessions and collapses rapid burst frames
     * (`<= 45s`) into shared `momentId`s. Undated photos (`epochMs <= 0L`) are excluded so
     * downloaded/imported images never form synthetic outings.
     */
    fun partitionIntoOutings(photos: List<OutingPhotoMeta>): List<OutingSession> {
        val dated = photos.filter { it.photoEpochMs > 0L && it.itemId.isNotBlank() }
        if (dated.isEmpty()) return emptyList()
        val sorted = dated.sortedWith(compareBy<OutingPhotoMeta> { it.photoEpochMs }.thenBy { it.itemId })
        val tz = java.util.TimeZone.getDefault()
        fun localDay(ep: Long): Long = (ep + tz.getOffset(ep)) / MS_PER_DAY

        val sessions = ArrayList<OutingSession>()
        val curPhotos = ArrayList<OutingPhotoMeta>()

        fun flushSession() {
            if (curPhotos.isEmpty()) return
            val momentIdByItem = HashMap<String, Int>(curPhotos.size * 2)
            var momentIdx = 0
            var momentAnchorTs = curPhotos[0].photoEpochMs
            var momentAnchorAlbum = curPhotos[0].albumId
            for (p in curPhotos) {
                val sameBurst = (p.photoEpochMs - momentAnchorTs) <= BURST_MOMENT_GAP_MS &&
                    (momentAnchorAlbum.isBlank() || p.albumId.isBlank() || p.albumId == momentAnchorAlbum)
                if (!sameBurst) {
                    momentIdx++
                    momentAnchorTs = p.photoEpochMs
                    momentAnchorAlbum = p.albumId
                }
                momentIdByItem[p.itemId] = momentIdx
            }
            sessions.add(
                OutingSession(
                    outingId = sessions.size,
                    itemIds = curPhotos.mapTo(HashSet(curPhotos.size)) { it.itemId },
                    momentIdByItem = momentIdByItem,
                    totalDistinctMoments = momentIdx + 1,
                    startEpochMs = curPhotos.first().photoEpochMs,
                    endEpochMs = curPhotos.last().photoEpochMs
                )
            )
            curPhotos.clear()
        }

        for (p in sorted) {
            if (curPhotos.isEmpty()) {
                curPhotos.add(p)
                continue
            }
            val prev = curPhotos.last()
            val dt = p.photoEpochMs - prev.photoEpochMs
            val spanFromStart = p.photoEpochMs - curPhotos.first().photoEpochMs
            val sameSession = if (spanFromStart > 18L * 3_600_000L) {
                false
            } else if (dt <= OUTING_SESSION_GAP_MS) {
                true
            } else if (localDay(p.photoEpochMs) == localDay(prev.photoEpochMs)) {
                val distM = haversineMeters(prev.latitude, prev.longitude, p.latitude, p.longitude)
                distM != null && distM <= SAME_DAY_VENUE_RADIUS_METERS
            } else {
                false
            }
            if (!sameSession) flushSession()
            curPhotos.add(p)
        }
        flushSession()
        return sessions
    }

    /**
     * Jointly analyzes all outings to compute companion promotions, outfit bridges, single-moment
     * bystander flags, and rich cross-photo outing priors for Qwen3.5-2B.
     */
    fun analyzeOutingGraph(
        photos: List<OutingPhotoMeta>,
        activeFaces: List<OutingActiveFace>,
        backgroundSightings: List<OutingBgSighting>,
        clustersById: Map<String, FaceClusteringEngine.ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        excludedPhotoIdsByPerson: Map<String, Set<String>> = emptyMap(),
        maxBgPromotions: Int = 64,
        maxOutfitBridges: Int = 32,
        excludedBoxesByPersonPhoto: Map<String, Map<String, List<PersonMemoryEngine.FaceBox>>> = emptyMap()
    ): OutingGraphResult {
        val sessions = partitionIntoOutings(photos)
        if (sessions.isEmpty()) {
            return OutingGraphResult(
                sessions = emptyList(),
                backgroundPromotions = emptyList(),
                recurringCompanionGroups = emptyList(),
                singletonOutfitBridges = emptyList(),
                singleMomentBystanderFaceIds = emptySet(),
                priorsByFaceOrBgId = emptyMap()
            )
        }

        val activeByItem = activeFaces.groupBy { it.itemId }
        val bgByItem = backgroundSightings.groupBy { it.itemId }
        val allBgPromotions = ArrayList<OutingBgPromotion>()
        val allRecurringGroups = ArrayList<List<OutingBgSighting>>()
        val allOutfitBridges = ArrayList<OutingSingletonBridge>()
        val allBystanderIds = HashSet<String>()
        val priorsById = HashMap<String, OutingFacePrior>(activeFaces.size + backgroundSightings.size)

        // Process most recent outings first so multi-year libraries never starve recent trips under maxBgPromotions!
        for (session in sessions.sortedByDescending { it.endEpochMs }) {
            val sessActive = ArrayList<OutingActiveFace>()
            val sessBg = ArrayList<OutingBgSighting>()
            for (itemId in session.itemIds) {
                activeByItem[itemId]?.let(sessActive::addAll)
                bgByItem[itemId]?.let(sessBg::addAll)
            }
            if (sessActive.isEmpty() && sessBg.isEmpty()) continue

            // Group active faces by personId within this outing
            val activeByPerson = HashMap<String, MutableList<OutingActiveFace>>()
            val momentsByPerson = HashMap<String, MutableSet<Int>>()
            val activePersonsByItem = HashMap<String, MutableSet<String>>()
            for (f in sessActive) {
                activeByPerson.getOrPut(f.personId) { ArrayList() }.add(f)
                val mid = session.momentIdByItem[f.itemId] ?: continue
                momentsByPerson.getOrPut(f.personId) { HashSet() }.add(mid)
                activePersonsByItem.getOrPut(f.itemId) { HashSet() }.add(f.personId)
            }

            // Established outing attendees: people who are named/favorite, have >=3 library photos,
            // OR appear in >=2 distinct moments of THIS outing.
            val attendeeIds = activeByPerson.keys.filter { pid ->
                val c = clustersById[pid]
                val fList = activeByPerson[pid].orEmpty()
                val distinctM = momentsByPerson[pid]?.size ?: 0
                (c?.isNamed == true) ||
                    (c?.isFavorite == true) ||
                    (c != null && c.sampleCount >= 3) ||
                    distinctM >= 2 ||
                    fList.any { it.isNamedOrFavoriteOwner || it.ownerSampleCount >= 3 }
            }

            // 1. Outing Companion Promotion from background_face_memory against outing attendees
            val promotedBgIds = HashSet<String>()
            val claimedBgItemPersons = HashSet<String>()
            for (bg in sessBg) {
                if (allBgPromotions.size >= maxBgPromotions) break
                if (bg.embedding.isEmpty() || attendeeIds.isEmpty()) continue
                // Never auto-resurrect a face the user explicitly marked "Bystander · ignore in this photo"!
                if (bg.bgFaceId.startsWith("bg_user_")) continue
                val existingInPhoto = activePersonsByItem[bg.itemId].orEmpty()
                val bgBox = PersonMemoryEngine.FaceBox(bg.bboxLeft, bg.bboxTop, bg.bboxRight, bg.bboxBottom)

                var bestPid: String? = null
                var bestFaceSim = -1f
                var secondFaceSim = -1f
                var bestBodySim = -1f
                var secondBodySim = -1f
                var bestUsedOutfit = false
                var bestCand: FaceClusteringEngine.ClusterCandidate? = null

                for (pid in attendeeIds) {
                    val cand = clustersById[pid] ?: continue
                    if (cand.entityKind != PersonClusterEntity.KIND_HUMAN) continue
                    if (cand.centroid.size != bg.embedding.size) continue
                    if (bg.ageBand.isYouth != cand.ageBand.isYouth) continue

                    val faceSim = maxAttendeeFaceSim(bg.embedding, cand, activeByPerson[pid].orEmpty())
                    val bodySim = maxAttendeeOutingBodySim(bg.torsoDescriptor, bg.photoEpochMs, activeByPerson[pid].orEmpty())

                    // Track global top-2 across ALL attendees (including same-photo people!) for strict rival margin
                    if (faceSim > bestFaceSim) {
                        secondFaceSim = bestFaceSim
                        bestFaceSim = faceSim
                        bestPid = pid
                        bestCand = cand
                        bestBodySim = bodySim
                    } else if (faceSim > secondFaceSim) {
                        secondFaceSim = faceSim
                    }
                    if (bodySim > secondBodySim && pid != bestPid) {
                        secondBodySim = bodySim
                    }
                }

                // Recompute best non-winner body similarity AND check ALL library clusters (not just
                // outing attendees) for face rivals so twins/siblings outside the outing aren't stolen!
                if (bestPid != null) {
                    var rivalMaxBody = -1f
                    for (pid in attendeeIds) {
                        if (pid == bestPid) continue
                        val bSim = maxAttendeeOutingBodySim(bg.torsoDescriptor, bg.photoEpochMs, activeByPerson[pid].orEmpty())
                        if (bSim > rivalMaxBody) rivalMaxBody = bSim
                    }
                    secondBodySim = rivalMaxBody
                    val targetForSplit = bestCand
                    for ((pid, cand) in clustersById) {
                        if (pid == bestPid || pid in attendeeIds) continue
                        if (cand.entityKind != PersonClusterEntity.KIND_HUMAN) continue
                        if (cand.centroid.size != bg.embedding.size) continue
                        if (bg.ageBand.isYouth != cand.ageBand.isYouth) continue
                        if (targetForSplit != null && FaceClusteringEngine.areLikelySameIdentitySplitFragments(targetForSplit, cand, rejectedPairs)) {
                            continue
                        }
                        val rivalSim = maxAttendeeFaceSim(bg.embedding, cand, emptyList())
                        if (rivalSim > secondFaceSim) secondFaceSim = rivalSim
                    }
                }

                val targetId = bestPid ?: continue
                val targetCand = bestCand ?: continue
                // Gate `_bg_masked_` and `_bg_crowd_` INSIDE OutingEventGraphEngine before consuming
                // promotion slots or emitting Qwen attendee priors!
                if (bg.bgFaceId.contains("_bg_masked_") && !FaceClusteringEngine.isEstablishedKnownHuman(targetCand)) {
                    continue
                }
                if (bg.bgFaceId.contains("_bg_crowd_")) {
                    val isUserKnown = targetCand.isNamed || targetCand.isFavorite || targetCand.isUserMerged
                    val spanMs = if (targetCand.maxPhotoEpochMs > 0L && targetCand.minPhotoEpochMs > 0L) {
                        (targetCand.maxPhotoEpochMs - targetCand.minPhotoEpochMs).coerceAtLeast(0L)
                    } else 0L
                    if (!isUserKnown && targetCand.sampleCount < 4 && spanMs < 6L * 3_600_000L) {
                        continue
                    }
                }
                if (targetId in existingInPhoto) continue
                if (bg.itemId in targetCand.photoIds) continue
                if (excludedPhotoIdsByPerson[targetId]?.contains(bg.itemId) == true) continue
                if (excludedBoxesByPersonPhoto[targetId]?.get(bg.itemId).orEmpty().any {
                        it.isLegacyWholePhotoPlaceholder || PersonMemoryEngine.isSameFaceLocation(bgBox, it, singleFaceInPhoto = false)
                    }
                ) continue
                if ("${bg.itemId}|$targetId" in claimedBgItemPersons) continue

                // Full subspace-aware negative prototype safety check
                if (isVetoedByNegativePrototypes(bg.embedding, targetCand, bestFaceSim)) continue

                val isArc512 = FaceClusteringEngine.isArcFace512(bg.embedding.size)
                val adultDelta = if (!bg.ageBand.isYouth) {
                    FaceClusteringEngine.pairAdultCosineDelta(bg.embedding.size, bg.modelVersion, targetCand.embeddingModelVersion)
                } else 0f

                val strongFaceFloor = when {
                    bg.ageBand == FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER -> if (isArc512) 0.65f else 0.78f
                    bg.ageBand == FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD -> if (isArc512) 0.57f else 0.72f
                    else -> (if (isArc512) 0.49f else 0.66f) + adultDelta
                }
                val faceMargin = bestFaceSim - secondFaceSim
                val strongFacePass = bestFaceSim >= strongFaceFloor && faceMargin >= 0.065f

                // Outfit + head-shoulders bridge (adults only, deep body / head-shoulders required)
                val outfitFaceFloor = (if (isArc512) 0.36f else 0.56f) + adultDelta
                val deepBodyPass = !bg.ageBand.isYouth &&
                    bestFaceSim >= outfitFaceFloor &&
                    faceMargin >= 0.070f &&
                    bestBodySim >= outingDeepBodyThreshold(bg.torsoDescriptor) &&
                    (secondBodySim < 0f || bestBodySim - secondBodySim >= 0.070f)

                if (strongFacePass || deepBodyPass) {
                    bestUsedOutfit = !strongFacePass && deepBodyPass
                    allBgPromotions.add(
                        OutingBgPromotion(
                            sighting = bg,
                            targetPersonId = targetId,
                            faceSimilarity = bestFaceSim,
                            bodySimilarity = bestBodySim.coerceAtLeast(0f),
                            usedOutfitBridge = bestUsedOutfit
                        )
                    )
                    promotedBgIds.add(bg.bgFaceId)
                    claimedBgItemPersons.add("${bg.itemId}|$targetId")
                    session.momentIdByItem[bg.itemId]?.let { mid ->
                        momentsByPerson.getOrPut(targetId) { HashSet() }.add(mid)
                    }
                    activePersonsByItem.getOrPut(bg.itemId) { HashSet() }.add(targetId)
                }
            }

            // 2. Discover brand-new recurring candid companions across >= 2 distinct non-burst moments
            val unpromotedBg = sessBg.filter {
                it.bgFaceId !in promotedBgIds &&
                    !it.bgFaceId.startsWith("bg_user_") &&
                    !it.bgFaceId.contains("_bg_masked_") &&
                    it.embedding.isNotEmpty() &&
                    !it.ageBand.isYouth &&
                    it.qualityScore >= 0.42f
            }
            val bgMomentCountById = HashMap<String, Int>(unpromotedBg.size)
            if (unpromotedBg.size >= 2) {
                val visited = BooleanArray(unpromotedBg.size)
                for (i in unpromotedBg.indices) {
                    if (visited[i]) continue
                    val seed = unpromotedBg[i]
                    val isArc512 = FaceClusteringEngine.isArcFace512(seed.embedding.size)
                    val adultDelta = FaceClusteringEngine.adultCosineDeltaForModelVersion(seed.embedding.size, seed.modelVersion)
                    val pairFloor = (if (isArc512) 0.56f else 0.72f) + adultDelta

                    val group = ArrayList<OutingBgSighting>()
                    val groupItems = HashSet<String>()
                    val groupMoments = HashSet<Int>()
                    group.add(seed)
                    groupItems.add(seed.itemId)
                    session.momentIdByItem[seed.itemId]?.let(groupMoments::add)
                    visited[i] = true

                    for (j in (i + 1) until unpromotedBg.size) {
                        if (visited[j]) continue
                        val cand = unpromotedBg[j]
                        if (cand.itemId in groupItems) continue
                        if (cand.embedding.size != seed.embedding.size) continue
                        // Require ALL existing group members to agree (complete linkage prevents chaining)
                        var allAgree = true
                        for (m in group) {
                            val s = FaceClusteringEngine.cosineSimilarity(m.embedding, cand.embedding)
                            if (s < pairFloor) {
                                allAgree = false
                                break
                            }
                        }
                        if (allAgree) {
                            group.add(cand)
                            groupItems.add(cand.itemId)
                            session.momentIdByItem[cand.itemId]?.let(groupMoments::add)
                            visited[j] = true
                        }
                    }

                    val spanMs = (group.maxOf { it.photoEpochMs } - group.minOf { it.photoEpochMs }).coerceAtLeast(0L)
                    for (m in group) {
                        bgMomentCountById[m.bgFaceId] = groupMoments.size
                    }
                    if (groupMoments.size >= 2 && spanMs >= MIN_COMPANION_DISTINCT_MOMENT_GAP_MS) {
                        // Ensure this newly discovered group doesn't ambiguously shadow an existing cluster
                        val centroid = FaceClusteringEngine.averageNormalizedEmbeddings(group.map { it.embedding })
                        val shadowsExisting = centroid.isNotEmpty() && attendeeIds.any { pid ->
                            val c = clustersById[pid]
                            c != null && c.centroid.size == centroid.size &&
                                FaceClusteringEngine.cosineSimilarity(centroid, c.centroid) >= pairFloor - 0.08f
                        }
                        if (!shadowsExisting) {
                            allRecurringGroups.add(group)
                        }
                    }
                }
            }

            // 3. Outing Outfit Split Bridge for stranded small unnamed clusters (sampleCount <= 2)
            val bridgedSourceIds = HashSet<String>()
            for (f in sessActive) {
                if (allOutfitBridges.size >= maxOutfitBridges) break
                if (f.personId in bridgedSourceIds) continue
                if (f.isNamedOrFavoriteOwner || f.isUserConfirmed || f.isManualOrTap) continue
                if (f.ownerSampleCount > 2 || f.ageBand.isYouth || f.embedding.isEmpty()) continue
                if (f.torsoDescriptor == null || !hasDeepOutingBodyCue(f.torsoDescriptor)) continue
                val srcCand = clustersById[f.personId] ?: continue
                if (srcCand.isNamed || srcCand.isFavorite || srcCand.sampleCount > 2) continue

                var bestTargetId: String? = null
                var bestFaceSim = -1f
                var secondFaceSim = -1f
                var bestBodySim = -1f
                var secondBodySim = -1f
                var bestTargetCand: FaceClusteringEngine.ClusterCandidate? = null

                for (pid in attendeeIds) {
                    if (pid == f.personId) continue
                    val targetCand = clustersById[pid] ?: continue
                    if (targetCand.entityKind != PersonClusterEntity.KIND_HUMAN) continue
                    if (targetCand.ageBand.isYouth || targetCand.centroid.size != f.embedding.size) continue
                    if (targetCand.sampleCount < 3 && !targetCand.isNamed && !targetCand.isFavorite) continue

                    val faceSim = maxAttendeeFaceSim(f.embedding, targetCand, activeByPerson[pid].orEmpty())
                    val bodySim = maxAttendeeOutingBodySim(f.torsoDescriptor, f.photoEpochMs, activeByPerson[pid].orEmpty())
                    if (faceSim > bestFaceSim) {
                        secondFaceSim = bestFaceSim
                        bestFaceSim = faceSim
                        bestTargetId = pid
                        bestTargetCand = targetCand
                        bestBodySim = bodySim
                    } else if (faceSim > secondFaceSim) {
                        secondFaceSim = faceSim
                    }
                }
                if (bestTargetId != null) {
                    var rivalBody = -1f
                    for (pid in attendeeIds) {
                        if (pid == f.personId || pid == bestTargetId) continue
                        val bSim = maxAttendeeOutingBodySim(f.torsoDescriptor, f.photoEpochMs, activeByPerson[pid].orEmpty())
                        if (bSim > rivalBody) rivalBody = bSim
                    }
                    secondBodySim = rivalBody
                    // Also check all non-outing clusters as face rivals so siblings/twins aren't falsely bridged!
                    for ((pid, cand) in clustersById) {
                        if (pid == f.personId || pid == bestTargetId || pid in attendeeIds) continue
                        if (cand.entityKind != PersonClusterEntity.KIND_HUMAN) continue
                        if (cand.ageBand.isYouth || cand.centroid.size != f.embedding.size) continue
                        val rivalSim = maxAttendeeFaceSim(f.embedding, cand, emptyList())
                        if (rivalSim > secondFaceSim) secondFaceSim = rivalSim
                    }
                }

                val targetId = bestTargetId ?: continue
                val targetCand = bestTargetCand ?: continue
                // Hard safety guards: cannot-link, same-photo, rejected-pair, bidirectional exclusions, negative prototypes
                if (FaceClusteringEngine.isRejectedPair(srcCand, targetCand, rejectedPairs)) continue
                if (targetId in srcCand.cannotLinkPersonIds || srcCand.personId in targetCand.cannotLinkPersonIds) continue
                if (srcCand.photoIds.any { it in targetCand.photoIds }) continue
                val targetExcluded = excludedPhotoIdsByPerson[targetId].orEmpty() + targetCand.excludedPhotoIds
                val srcExcluded = excludedPhotoIdsByPerson[srcCand.personId].orEmpty() + srcCand.excludedPhotoIds
                if (f.itemId in targetExcluded || srcCand.photoIds.any { it in targetExcluded } || targetCand.photoIds.any { it in srcExcluded }) continue
                if (isVetoedByNegativePrototypes(f.embedding, targetCand, bestFaceSim)) continue

                val isArc512 = FaceClusteringEngine.isArcFace512(f.embedding.size)
                val adultDelta = FaceClusteringEngine.pairAdultCosineDelta(
                    f.embedding.size, f.modelVersion, targetCand.embeddingModelVersion
                )
                val faceFloor = (if (isArc512) 0.37f else 0.56f) + adultDelta
                val bodyFloor = outingDeepBodyThreshold(f.torsoDescriptor)
                if (bestFaceSim >= faceFloor &&
                    bestFaceSim - secondFaceSim >= 0.075f &&
                    bestBodySim >= bodyFloor &&
                    (secondBodySim < 0f || bestBodySim - secondBodySim >= 0.075f)
                ) {
                    allOutfitBridges.add(
                        OutingSingletonBridge(
                            faceId = f.faceId,
                            itemId = f.itemId,
                            sourcePersonId = f.personId,
                            targetPersonId = targetId,
                            faceSimilarity = bestFaceSim,
                            bodySimilarity = bestBodySim
                        )
                    )
                    bridgedSourceIds.add(f.personId)
                }
            }

            // 4. Outing Single-Moment Bystander Identification & Per-Face Outing Priors
            for (f in sessActive) {
                val distinctMoments = momentsByPerson[f.personId]?.size ?: 1
                val matchesOtherMoment = if (distinctMoments >= 2) {
                    true
                } else {
                    hasCorroboratingOutingSighting(
                        embedding = f.embedding,
                        selfItemId = f.itemId,
                        selfMomentId = session.momentIdByItem[f.itemId] ?: -1,
                        session = session,
                        sessActive = sessActive,
                        sessBg = sessBg,
                        selfFaceId = f.faceId
                    )
                }
                val effectiveMoments = if (distinctMoments >= 2) distinctMoments else if (matchesOtherMoment) 2 else 1
                val isAttendee = f.personId in attendeeIds || f.isNamedOrFavoriteOwner || f.ownerSampleCount >= 3
                val isRecurringInOuting = effectiveMoments >= 2
                val isTransientStranger = session.totalDistinctMoments >= MIN_OUTING_MOMENTS_FOR_TRANSIENT_PRIOR &&
                    effectiveMoments <= 1 &&
                    !isAttendee &&
                    !f.isUserConfirmed &&
                    !f.isManualOrTap

                priorsById[f.faceId] = OutingFacePrior(
                    distinctMomentsInOuting = effectiveMoments,
                    totalOutingMoments = session.totalDistinctMoments,
                    matchesOutingAttendee = isAttendee,
                    isOutingRecurringSubject = isRecurringInOuting,
                    isOutingTransientStranger = isTransientStranger
                )

                // Flag ONLY genuinely ambiguous/degraded uncurated 1-moment singletons in multi-moment
                // outings — NEVER demote high-confidence (`roleProb > 0.68`) crisp foreground friends
                // merely because the photo has 2+ people!
                val canDemoteAsSingleMomentBystander = session.totalDistinctMoments >= MIN_OUTING_MOMENTS_FOR_BYSTANDER_CHECK &&
                    effectiveMoments <= 1 &&
                    f.personId !in bridgedSourceIds &&
                    !f.isNamedOrFavoriteOwner &&
                    !f.isUserConfirmed &&
                    !f.isManualOrTap &&
                    !f.isVlmRescued &&
                    f.ownerSampleCount == 1 &&
                    f.ownerMemoryId == null &&
                    !f.ageBand.isYouth &&
                    (f.isNoDrift || (f.roleProb in 0f..0.68f))
                if (canDemoteAsSingleMomentBystander) {
                    allBystanderIds.add(f.faceId)
                }
            }

            // Populate priors for background sightings as well (for Qwen CONFIDENT_B unlock!)
            for (bg in sessBg) {
                if (bg.bgFaceId.startsWith("bg_user_")) continue
                val promoted = allBgPromotions.firstOrNull { it.sighting.bgFaceId == bg.bgFaceId }
                val bgMoments = when {
                    promoted != null -> (momentsByPerson[promoted.targetPersonId]?.size ?: 2).coerceAtLeast(2)
                    else -> bgMomentCountById[bg.bgFaceId] ?: 1
                }
                val isRecurring = bgMoments >= 2
                val isTransient = session.totalDistinctMoments >= MIN_OUTING_MOMENTS_FOR_TRANSIENT_PRIOR &&
                    !isRecurring &&
                    promoted == null
                priorsById[bg.bgFaceId] = OutingFacePrior(
                    distinctMomentsInOuting = bgMoments,
                    totalOutingMoments = session.totalDistinctMoments,
                    matchesOutingAttendee = promoted != null,
                    isOutingRecurringSubject = isRecurring,
                    isOutingTransientStranger = isTransient
                )
            }
        }

        return OutingGraphResult(
            sessions = sessions,
            backgroundPromotions = allBgPromotions,
            recurringCompanionGroups = allRecurringGroups,
            singletonOutfitBridges = allOutfitBridges,
            singleMomentBystanderFaceIds = allBystanderIds,
            priorsByFaceOrBgId = priorsById
        )
    }

    private fun hasDeepOutingBodyCue(torso: FloatArray?): Boolean {
        if (torso == null) return false
        return FaceClusteringEngine.isOsnetTorsoDescriptor(torso) ||
            torso.size == FaceClusteringEngine.DEEP_TORSO_COMBINED_DIM ||
            FaceClusteringEngine.hasHeadAndShouldersDescriptor(torso)
    }

    private fun outingDeepBodyThreshold(torso: FloatArray?): Float = when {
        torso == null -> 1.0f
        FaceClusteringEngine.isOsnetTorsoDescriptor(torso) -> FaceClusteringEngine.OSNET_TORSO_MIN_MATCH_COSINE
        torso.size == FaceClusteringEngine.DEEP_TORSO_COMBINED_DIM -> 0.80f
        else -> 1.0f // Never outfit-bridge using raw 32-d HSV alone
    }

    private fun maxAttendeeFaceSim(
        queryEmb: FloatArray,
        cand: FaceClusteringEngine.ClusterCandidate,
        outingFaces: List<OutingActiveFace>
    ): Float {
        var best = if (cand.centroid.size == queryEmb.size) {
            FaceClusteringEngine.cosineSimilarity(queryEmb, cand.centroid)
        } else -1f
        for (p in cand.prototypes) {
            if (p.embedding.size == queryEmb.size) {
                val s = FaceClusteringEngine.cosineSimilarity(queryEmb, p.embedding)
                if (s > best) best = s
            }
        }
        for (f in outingFaces) {
            if (f.embedding.size == queryEmb.size) {
                val s = FaceClusteringEngine.cosineSimilarity(queryEmb, f.embedding)
                if (s > best) best = s
            }
        }
        return best
    }

    private fun maxAttendeeOutingBodySim(
        queryTorso: FloatArray?,
        queryEpochMs: Long,
        outingFaces: List<OutingActiveFace>
    ): Float {
        if (queryTorso == null || !hasDeepOutingBodyCue(queryTorso)) return -1f
        var best = -1f
        for (f in outingFaces) {
            val fTorso = f.torsoDescriptor ?: continue
            if (queryEpochMs > 0L && f.photoEpochMs > 0L &&
                abs(queryEpochMs - f.photoEpochMs) > OUTFIT_BRIDGE_MAX_GAP_MS
            ) {
                continue
            }
            val bodySim = if (hasDeepOutingBodyCue(fTorso)) {
                FaceClusteringEngine.computeTorsoSimilarity(queryTorso, fTorso)
            } else -1f
            val headShouldersSim = FaceClusteringEngine.computeHeadAndShouldersSimilarity(queryTorso, fTorso)
            val combined = when {
                bodySim > 0f && headShouldersSim > 0f -> max(bodySim, 0.55f * bodySim + 0.45f * headShouldersSim)
                bodySim > 0f -> bodySim
                headShouldersSim > 0f -> headShouldersSim * 0.96f
                else -> -1f
            }
            if (combined > best) best = combined
        }
        return best
    }

    private fun isVetoedByNegativePrototypes(
        emb: FloatArray,
        cand: FaceClusteringEngine.ClusterCandidate,
        positiveRawSim: Float = 0.55f
    ): Boolean {
        if (cand.negativePrototypes.isEmpty()) return false
        return FaceClusteringEngine.evaluateNegativeRepulsionWithSubspace(
            query = emb,
            candidateCentroid = cand.centroid,
            negativePrototypes = cand.negativePrototypes,
            positiveRawSim = positiveRawSim
        ).isHardVeto
    }

    private fun hasCorroboratingOutingSighting(
        embedding: FloatArray,
        selfItemId: String,
        selfMomentId: Int,
        session: OutingSession,
        sessActive: List<OutingActiveFace>,
        sessBg: List<OutingBgSighting>,
        selfFaceId: String
    ): Boolean {
        if (embedding.isEmpty()) return false
        val floor = if (FaceClusteringEngine.isArcFace512(embedding.size)) 0.43f else 0.60f
        for (other in sessActive) {
            if (other.faceId == selfFaceId || other.itemId == selfItemId) continue
            if ((session.momentIdByItem[other.itemId] ?: -1) == selfMomentId) continue
            if (other.embedding.size == embedding.size &&
                FaceClusteringEngine.cosineSimilarity(embedding, other.embedding) >= floor
            ) {
                return true
            }
        }
        for (bg in sessBg) {
            if (bg.itemId == selfItemId) continue
            if ((session.momentIdByItem[bg.itemId] ?: -1) == selfMomentId) continue
            if (bg.embedding.size == embedding.size &&
                FaceClusteringEngine.cosineSimilarity(embedding, bg.embedding) >= floor
            ) {
                return true
            }
        }
        return false
    }

    internal fun haversineMeters(lat1: Double?, lon1: Double?, lat2: Double?, lon2: Double?): Double? {
        if (lat1 == null || lon1 == null || lat2 == null || lon2 == null) return null
        if (!lat1.isFinite() || !lon1.isFinite() || !lat2.isFinite() || !lon2.isFinite()) return null
        val r = 6_371_000.0
        val dLat = Math.toRadians(lat2 - lat1)
        val dLon = Math.toRadians(lon2 - lon1)
        val a = sin(dLat / 2.0) * sin(dLat / 2.0) +
            cos(Math.toRadians(lat1)) * cos(Math.toRadians(lat2)) *
            sin(dLon / 2.0) * sin(dLon / 2.0)
        return 2.0 * r * atan2(sqrt(a), sqrt(max(0.0, 1.0 - a)))
    }
}
