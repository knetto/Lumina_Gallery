package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment

/** Reconsider a narrow miss only when the primary matcher has a clear visual leader. */
internal object FaceSecondOpinion {
    internal const val MIN_SECOND_OPINION_SIM = 0.48f

    fun retry(
        face: PhotoFaceForAssignment,
        others: List<PhotoFaceForAssignment>,
        candidates: List<ClusterCandidate>,
        unavailable: Set<String>,
        rejectedPairs: Set<String>,
        verify: (String) -> Float?
    ): FaceClusteringEngine.MatchResult? {
        if (face.ageBand.isYouth || face.isBackgroundPasserby || face.isUnclearBlurryOnly ||
            face.isSideProfileOnly || face.embedding.size != 512) return null
        val engine = FaceClusteringEngine
        var leader: ClusterCandidate? = null
        var best = -1f
        var runnerUp = -1f
        // Even excluded or already claimed identities count as lookalikes.
        for (person in candidates) {
            val score = similarity(face, person)
            if (score > best) {
                runnerUp = best
                leader = person
                best = score
            } else runnerUp = maxOf(runnerUp, score)
        }
        val winner = leader ?: return null
        val id = winner.personId
        val floor = engine.ARCFACE_CLUSTER_MATCH_THRESHOLD
        if (best < floor - engine.MAX_CALIBRATION_RELAXATION || best >= floor ||
            best - runnerUp < .09f || id in unavailable || id in face.forbiddenPersonIds ||
            winner.ageBand.isYouth || winner.prototypes.any { it.ageBand.isYouth } ||
            winner.sampleCount < 3 || !(winner.isNamed || winner.isFavorite) ||
            winner.centroid.size != 512 || engine.cosineSimilarity(face.embedding, winner.centroid) < .38f ||
            others.any { it.faceIndex != face.faceIndex && similarity(it, winner) >= best - .06f }
        ) return null

        val calibrate = engine.onDemandClusterCalibrations(candidates, rejectedPairs)
        val original = calibrate(winner)
        if (original.thresholdDelta > 0f || original.extraAmbiguityMargin > 0f) return null
        // Run all the usual negative-prototype, ambiguity and calibration checks before inference.
        val match = engine.findBestMatchingCluster(
            embedding = face.embedding, candidates = candidates,
            forbiddenPersonIds = face.forbiddenPersonIds + unavailable,
            faceAgeBand = face.ageBand, faceQuality = face.qualityScore, photoEpochMs = face.photoEpochMs,
            context = face.context, rejectedPairs = rejectedPairs,
            calibrations = { candidate ->
                if (candidate.personId == id) original.copy(thresholdDelta = -engine.MAX_CALIBRATION_RELAXATION)
                else calibrate(candidate)
            }
        ) ?: return null
        if (match.personId != id || match.rawVisualSimilarity < floor - engine.MAX_CALIBRATION_RELAXATION) return null
        val second = verify(id) ?: return null
        return match.takeIf { second in MIN_SECOND_OPINION_SIM..1.00001f }
    }

    private fun similarity(face: PhotoFaceForAssignment, person: ClusterCandidate): Float {
        fun score(v: FloatArray) = if (v.size == face.embedding.size)
            FaceClusteringEngine.cosineSimilarity(face.embedding, v) else -1f
        return maxOf(score(person.centroid), person.prototypes.maxOfOrNull { score(it.embedding) } ?: -1f)
    }
}
