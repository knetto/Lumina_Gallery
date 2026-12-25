package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.local.dao.EventParticipant
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Evidence on both sides of a missed photo. No inferred links are fed back into this index. */
internal class EventEvidence(
    participants: List<EventParticipant>,
    blockedItems: Set<String> = emptySet(),
    private val gpsByItemId: Map<String, Pair<Double, Double>> = emptyMap()
) {
    private val photos = participants.asSequence()
        .filter { it.photoEpochMs > 0 && it.itemId !in blockedItems }
        .groupBy { it.itemId }
        .mapValues { (_, rows) -> rows.mapTo(HashSet()) { it.personId } }
    private val byCompanion = participants.asSequence()
        .filter { it.itemId in photos && (photos[it.itemId]?.size ?: 0) in 2..8 }
        .groupBy { it.personId }
        .mapValues { (_, rows) -> rows.sortedBy { it.photoEpochMs } }

    /** A passing stranger, the same burst, and timestamps alone are insufficient. */
    fun supports(item: String, epoch: Long, person: String): Boolean {
        val companions = photos[item] ?: return false
        if (epoch <= 0 || companions.size !in 1..7 || person in companions) return false
        val itemGps = gpsByItemId[item]
        for (companion in companions) {
            val rows = byCompanion[companion] ?: continue
            val maxWin = if (itemGps != null) GPS_OUTING_WINDOW else OUTING_WINDOW
            val start = rows.binarySearchBy(epoch - maxWin) { it.photoEpochMs }
            var i = if (start < 0) -start - 1 else start
            while (i > 0 && rows[i - 1].photoEpochMs >= epoch - maxWin) i--
            var firstNear = 0L
            var firstOuting = 0L
            var lastOuting = 0L
            var outingDistinctPhotos = 0
            var prevOutingItem: String? = null
            var firstGpsOuting = 0L
            var lastGpsOuting = 0L
            var gpsOutingDistinctPhotos = 0
            var prevGpsItem: String? = null
            while (i < rows.size) {
                val other = rows[i++]
                if (other.photoEpochMs > epoch + maxWin) break
                if (other.itemId == item || person !in photos[other.itemId].orEmpty()) continue
                val dt = abs(other.photoEpochMs - epoch)
                if (dt <= WINDOW) {
                    if (firstNear == 0L) firstNear = other.photoEpochMs
                    if (other.photoEpochMs - firstNear >= FaceClusteringEngine.RECURRING_PERSON_MIN_SPAN_MS) return true
                }
                if (dt <= OUTING_WINDOW) {
                    if (firstOuting == 0L) firstOuting = other.photoEpochMs
                    lastOuting = other.photoEpochMs
                    if (other.itemId != prevOutingItem) {
                        prevOutingItem = other.itemId
                        outingDistinctPhotos++
                    }
                    if (outingDistinctPhotos >= OUTING_MIN_CO_PHOTOS && lastOuting - firstOuting >= OUTING_MIN_SPAN_MS) {
                        return true
                    }
                }
                val otherGps = if (itemGps != null) gpsByItemId[other.itemId] else null
                if (itemGps != null && otherGps != null &&
                    haversineMeters(itemGps.first, itemGps.second, otherGps.first, otherGps.second) <= GPS_SAME_VENUE_METERS
                ) {
                    if (firstGpsOuting == 0L) firstGpsOuting = other.photoEpochMs
                    lastGpsOuting = other.photoEpochMs
                    if (other.itemId != prevGpsItem) {
                        prevGpsItem = other.itemId
                        gpsOutingDistinctPhotos++
                    }
                    if (gpsOutingDistinctPhotos >= GPS_OUTING_MIN_CO_PHOTOS &&
                        lastGpsOuting - firstGpsOuting >= OUTING_MIN_SPAN_MS
                    ) {
                        return true
                    }
                }
            }
        }
        return false
    }

    private fun haversineMeters(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val r = 6_371_000.0
        val dLat = Math.toRadians(lat2 - lat1)
        val dLon = Math.toRadians(lon2 - lon1)
        val a = sin(dLat * 0.5) * sin(dLat * 0.5) +
            cos(Math.toRadians(lat1)) * cos(Math.toRadians(lat2)) *
            sin(dLon * 0.5) * sin(dLon * 0.5)
        return r * 2.0 * atan2(sqrt(a), sqrt((1.0 - a).coerceAtLeast(0.0)))
    }

    private companion object {
        const val WINDOW = 10 * 60_000L
        const val OUTING_WINDOW = 4 * 60 * 60_000L
        const val GPS_OUTING_WINDOW = 6 * 60 * 60_000L
        const val GPS_SAME_VENUE_METERS = 250.0
        const val OUTING_MIN_SPAN_MS = 10 * 60_000L
        const val OUTING_MIN_CO_PHOTOS = 3
        const val GPS_OUTING_MIN_CO_PHOTOS = 2
    }
}

internal object RecognitionRecovery {
    enum class Role { SUBJECT, PROBABLE, UNCERTAIN, BYSTANDER }

    private val milestones = intArrayOf(5, 10, 25, 50, 100)
    fun crossedMilestone(count: Int, added: Int): Boolean =
        added > 0 && milestones.any { it > count - added && it <= count }

    data class Frame(val id: String, val album: String, val time: Long, val faces: Int, val pets: Int)

    fun needsGroupDetail(deep: Boolean, video: Boolean, longEdge: Float, heapBytes: Long, people: Int) =
        deep && !video && longEdge >= 960f && heapBytes >= 384L * 1024 * 1024 && people >= 3

    fun needsStandardGroupDetail(
        video: Boolean,
        longEdge: Float,
        heapBytes: Long,
        people: Int,
        hasSmallFaces: Boolean
    ): Boolean = !video && longEdge >= 960f && heapBytes >= 384L * 1024 * 1024 && people >= 5 && hasSmallFaces

    /** Both passes use source-image pixels. A low-confidence first pass must not
     * suppress a clearer detection that would pass verification on its own. */
    fun mergeGroupDetail(
        primary: List<FaceEmbeddingEngine.DetectedFaceCandidate>,
        detail: List<FaceEmbeddingEngine.DetectedFaceCandidate>,
        width: Float,
        height: Float
    ): List<FaceEmbeddingEngine.DetectedFaceCandidate> {
        if (detail.isEmpty()) return primary
        val result = primary.toMutableList()
        val boxes = primary.map { it.toNormalizedBox(width, height) }
        val peers = boxes.filterIndexed { i, _ ->
            (primary[i].scrfdConfidence ?: 0f) >= ScrfdFaceDecoder.DEFAULT_MIN_SCORE
        }
        for (hit in detail) {
            val box = hit.toNormalizedBox(width, height)
            if (box.width >= 0.12f) continue
            val score = hit.scrfdConfidence ?: 0f
            var best = -1
            var overlap = 0f
            for (i in boxes.indices) {
                val iou = PersonMemoryEngine.computeIoU(boxes[i], box)
                if (iou >= 0.30f && iou > overlap && primary[i].canShareFaceLocation(hit)) {
                    best = i
                    overlap = iou
                }
            }
            if (best >= 0) {
                if (score >= ScrfdFaceDecoder.DEFAULT_MIN_SCORE &&
                    (result[best].scrfdConfidence ?: 0f) < ScrfdFaceDecoder.DEFAULT_MIN_SCORE
                ) result[best] = hit
                continue
            }
            // Strong detections can sit at the edge of a group. Weaker ones
            // still need neighbours on both sides and downstream verification.
            if (score >= 0.78f || nearGroup(box, peers, requireBothSides = score < ScrfdFaceDecoder.DEFAULT_MIN_SCORE)) {
                result.add(hit)
            }
        }
        return result
    }

    // Only the original pass may provide neighbours. Extra detections cannot validate each other.
    fun nearGroup(
        box: PersonMemoryEngine.FaceBox, peers: List<PersonMemoryEngine.FaceBox>, requireBothSides: Boolean = false
    ): Boolean {
        var left = false
        var right = false
        var count = 0
        for (other in peers) {
            if (other.height in box.height * .55f..box.height * 1.85f &&
                abs(other.centerX - box.centerX) <= .25f && abs(other.centerY - box.centerY) <= .15f
            ) {
                if (other.centerX < box.centerX) left = true
                if (other.centerX > box.centerX) right = true
                if (++count >= 2 && (!requireBothSides || left && right)) return true
            }
        }
        return false
    }

    // Equal counts can describe different animals. Use the same duplicate check as processDomesticPets.
    fun needsPetPass(
        existing: List<PersonMemoryEngine.FaceBox>,
        animals: List<SemanticSegmentationEngine.SceneAnimal>
    ): Boolean = existing.isEmpty() || animals.size > existing.size || animals.any { candidate ->
        existing.none { PersonMemoryEngine.isSameFaceLocation(candidate.box, it) }
    }

    /** A short dip between nearby photos is a reason to look again, never to assign. */
    fun gaps(frames: List<Frame>): Set<String> {
        val result = HashSet<String>()
        val sorted = frames.filter { it.album.isNotBlank() && it.time > 0L }
            .sortedWith(compareBy<Frame> { it.album }.thenBy { it.time }.thenBy { it.id })
        for (i in 1 until sorted.lastIndex) {
            val before = sorted[i - 1]
            val first = sorted[i]
            if (first.time - before.time !in 1L..90_000L) continue
            var maxFaces = first.faces
            var maxPets = first.pets
            for (j in i + 1..minOf(i + 3, sorted.lastIndex)) {
                val after = sorted[j]
                if (after.album != before.album || after.time <= sorted[j - 1].time ||
                    after.time - first.time > 90_000L || (j > i + 1 && after.time - before.time > 90_000L)
                ) break
                if (maxFaces < minOf(before.faces, after.faces) || maxPets < minOf(before.pets, after.pets)) {
                    for (k in i until j) result.add(sorted[k].id)
                }
                maxFaces = maxOf(maxFaces, after.faces)
                maxPets = maxOf(maxPets, after.pets)
            }
        }
        return result
    }

    // A large foreground body can overlap an unrelated face. Require independent scale,
    // depth and attention differences, and spare neighbours in a row of comparable faces.
    fun isolatedBackgroundFace(
        face: FaceClusteringEngine.FaceSalienceInput,
        peers: List<FaceClusteringEngine.FaceSalienceInput>
    ): Boolean {
        if (face.inCameraSubjectArea || face.ageBand.isYouth) return false
        // A small head between foreground subjects can line up with their faces.
        // Require independent body, scale, depth and attention evidence. Protect
        // a second row with multiple nearby peers of its own.
        if (face.box.width <= 0.06f && face.aiSubjectSaliency in 0f..0.25f &&
            face.aiDepthScore >= 0f && face.yoloPersonScore >= 0.75f &&
            face.matchedPersonHeight > 0f && face.matchedPersonHeight <= 0.20f &&
            !face.isFrontCameraSelfie && peers.size >= 4
        ) {
            val flankedFrontalBackRow = face.absEulerY <= 15f &&
                face.rawFeatureNorm >= 22.0f &&
                face.aiDepthScore >= 0.28f &&
                peers.any { p ->
                    p.index != face.index && p.absEulerY <= 24f &&
                        (p.box.centerX - face.box.centerX) in -0.14f..-0.02f &&
                        abs(p.box.centerY - face.box.centerY) <= 0.08f &&
                        p.box.width in (face.box.width * 0.70f)..(face.box.width * 1.65f)
                } &&
                peers.any { p ->
                    p.index != face.index && p.absEulerY <= 24f &&
                        (p.box.centerX - face.box.centerX) in 0.02f..0.14f &&
                        abs(p.box.centerY - face.box.centerY) <= 0.08f &&
                        p.box.width in (face.box.width * 0.70f)..(face.box.width * 1.65f)
                }
            if (flankedFrontalBackRow) return false
            val foreground = peers.count {
                it.index != face.index && it.yoloPersonScore >= 0.60f &&
                    it.matchedPersonHeight >= maxOf(0.40f, 3f * face.matchedPersonHeight) &&
                    it.aiDepthScore >= face.aiDepthScore + 0.10f &&
                    it.box.width >= 1.50f * face.box.width && it.box.height >= 1.45f * face.box.height
            }
            if (foreground >= 3 && peers.count {
                    it.index != face.index && abs(it.aiDepthScore - face.aiDepthScore) <= 0.12f &&
                        it.box.width in face.box.width * 0.7f..face.box.width * 1.4f &&
                        abs(it.box.centerY - face.box.centerY) <= 0.10f &&
                        abs(it.box.centerX - face.box.centerX) <= 0.25f
                } < 2) return true
        }
        if (face.aiSubjectSaliency !in 0f..0.10f || face.aiDepthScore !in 0f..0.15f ||
            face.box.centerX in 0.12f..0.88f || face.box.width > 0.06f || peers.size !in 4..8
        ) return false
        if (peers.any {
                it.index != face.index && abs(it.box.centerX - face.box.centerX) < 0.25f &&
                    abs(it.box.centerY - face.box.centerY) < 0.15f &&
                    it.box.width in face.box.width * 0.6f..face.box.width * 1.6f
            }) return false
        return peers.count {
            it.aiSubjectSaliency >= 0.65f && it.aiDepthScore >= face.aiDepthScore + 0.25f &&
                it.box.width >= face.box.width * 1.75f && it.box.height >= face.box.height * 1.75f
        } >= 2
    }

    // At a long table, people can be small and span several depth planes. Look for
    // a continuous line of readable, body-backed faces crossing the frame. Never
    // infer participation from alignment alone or recruit a stray face outside it.
    fun wideRowMembers(faces: List<FaceClusteringEngine.FaceSalienceInput>): Set<Int> {
        if (faces.size !in 6..24 || faces.any {
                it.box.width >= 0.06f || it.hasNoForegroundSubject || it.isAnonymousCrowdSceneCue ||
                    it.isStagePerformerSceneCue || it.isLandmarkOrScenicNonPortraitScene ||
                    it.isAnimalOrExhibitNonPortraitScene || it.isFrontCameraSelfie
            }) return emptySet()
        // A partly hidden neighbour still gives a position, but cannot supply
        // the independent body evidence required for membership.
        val row = faces.filter {
            it.box.centerY in 0.20f..0.75f && it.box.width >= 0.014f
        }.sortedBy { it.box.centerX }
        val members = row.filter {
            it.yoloPersonScore >= 0.40f && it.matchedPersonHeight >= 0.06f &&
                it.aiSubjectSaliency >= 0.18f && it.sharpnessScore >= 8f &&
                it.edgeAcuityScore >= 21f && it.rawFeatureNorm >= 16f
        }
        if (members.size < 6 || members.size * 3 < faces.size * 2 ||
            members.last().box.centerX - members.first().box.centerX < 0.50f ||
            members.count { it.aiSubjectSaliency >= 0.50f } * 2 < members.size ||
            members.count { it.absEulerY <= 35f } * 2 < members.size ||
            row.maxOf { it.box.centerY } - row.minOf { it.box.centerY } > 0.18f
        ) return emptySet()
        for (i in 1 until row.size) {
            val a = row[i - 1].box
            val b = row[i].box
            if (b.centerX - a.centerX > 0.18f || abs(b.centerY - a.centerY) > 0.10f ||
                b.width / a.width !in 0.60f..1.67f) return emptySet()
        }
        return members.mapTo(HashSet()) { it.index }
    }

    // Test a receding row of four people. A participant at the far end may be much smaller
    // and less salient than the person at the front. Reject breaks in spacing or depth.
    fun continuesRow(
        face: FaceClusteringEngine.FaceSalienceInput,
        peers: List<FaceClusteringEngine.FaceSalienceInput>
    ): Boolean {
        fun readable(f: FaceClusteringEngine.FaceSalienceInput) =
            f.aiDepthScore >= 0.30f && f.yoloPersonScore >= 0.60f && f.matchedPersonHeight >= 0.20f &&
                f.sharpnessScore >= 12f && f.edgeAcuityScore >= 28f && f.rawFeatureNorm >= 18f &&
                f.absEulerY <= 62f && !f.hasNoForegroundSubject && !f.isLandmarkOrScenicNonPortraitScene
        // Backfill/maintenance only extracts sharpness, edge acuity & norm for newly found faces;
        // preserved neighbours carry negative indices and rely on depth/YOLO body corroboration.
        fun peerReadable(f: FaceClusteringEngine.FaceSalienceInput) =
            if (f.index < 0) {
                f.aiDepthScore >= 0.30f && f.yoloPersonScore >= 0.60f && f.matchedPersonHeight >= 0.20f &&
                    !f.hasNoForegroundSubject && !f.isLandmarkOrScenicNonPortraitScene
            } else {
                readable(f)
            }
        if (peers.size !in 4..16 || !readable(face)) return false
        for (direction in listOf(-1f, 1f)) {
            val row = peers.filter { other ->
                val dx = (other.box.centerX - face.box.centerX) * direction
                dx in face.box.width..0.40f && peerReadable(other)
            }.sortedBy { abs(it.box.centerX - face.box.centerX) }.take(3)
            if (row.size < 3 || row.count { it.aiSubjectSaliency >= 0.35f } < 2) continue
            var previous = face
            var valid = true
            val dx = row.first().box.centerX - face.box.centerX
            val dy = row.first().box.centerY - face.box.centerY
            if (abs(dx) > 4f * face.box.width || abs(dy) > face.box.height) continue
            for (p in row) {
                if ((p.box.centerX - previous.box.centerX) / dx !in 0.6f..1.5f ||
                    abs(p.box.centerY - previous.box.centerY - dy) > 0.4f * previous.box.height ||
                    p.box.width / previous.box.width !in 0.85f..1.45f ||
                    p.aiDepthScore - previous.aiDepthScore !in -0.03f..0.12f
                ) {
                    valid = false
                    break
                }
                previous = p
            }
            if (valid) return true
        }
        return false
    }

    // A verified, turned participant can belong to the same row even at the edge of a photo.
    // Only the viewer gets this fallback. The identity matcher still requires visual agreement.
    fun role(
        face: FaceClusteringEngine.FaceSalienceInput,
        decision: FaceClusteringEngine.FaceSalienceDecision,
        peers: List<FaceClusteringEngine.FaceSalienceInput>,
        verified: Boolean
    ): Role {
        if (decision.isDistantBystander ||
            decision.sceneType == FaceClusteringEngine.PhotoSceneType.NON_FACE_MAIN_SUBJECT
        ) return Role.BYSTANDER
        if (decision.tier == FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT) return Role.SUBJECT
        if (!verified || face.hasNoForegroundSubject || face.isLandmarkOrScenicNonPortraitScene ||
            face.aiDepthScore < 0.32f || face.aiSubjectSaliency < 0.32f ||
            face.yoloPersonScore < 0.60f || face.matchedPersonHeight < 0.24f ||
            face.absEulerY > 66f || face.sharpnessScore < 10f || face.edgeAcuityScore < 22f
        ) return Role.UNCERTAIN
        val nearby = peers.count { other ->
            other.index != face.index && other.yoloPersonScore >= 0.55f &&
                other.aiSubjectSaliency >= 0.42f && other.aiDepthScore >= 0.32f &&
                abs(other.aiDepthScore - face.aiDepthScore) <= 0.14f &&
                other.box.width in face.box.width * 0.68f..face.box.width * 1.48f &&
                abs(other.box.centerY - face.box.centerY) <= maxOf(0.08f, face.box.height) &&
                abs(other.box.centerX - face.box.centerX) <= 0.32f
        }
        return if (nearby >= 2) Role.PROBABLE else Role.UNCERTAIN
    }
}
