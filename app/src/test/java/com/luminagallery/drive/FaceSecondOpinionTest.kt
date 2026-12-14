package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.AdaFaceVerifier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoFaceForAssignment
import com.luminagallery.drive.data.repository.ai.FaceSecondOpinion
import org.junit.Assert.*
import org.junit.Test

class FaceSecondOpinionTest {
    private fun vector(x: Float) = FloatArray(512).also {
        it[0] = x
        it[1] = kotlin.math.sqrt(1f - x * x)
    }

    private val person = ClusterCandidate("person", vector(1f), 5, isNamed = true)
    private val face = PhotoFaceForAssignment(1, vector(.44f), .85f)

    @Test fun onlyIndependentConfirmationCanRecoverANearMiss() {
        assertNull(FaceClusteringEngine.findBestMatchingCluster(face.embedding, listOf(person)))
        fun retry(value: Float?) = FaceSecondOpinion.retry(
            face, listOf(face), listOf(person), emptySet(), emptySet()
        ) { value }
        assertNull(retry(null))
        assertNull(retry(Float.NaN))
        assertNull(retry(.44f))
        assertNull(retry(.47f))
        val boundaryMatch = requireNotNull(retry(FaceSecondOpinion.MIN_SECOND_OPINION_SIM))
        assertEquals(person.personId, boundaryMatch.personId)
        val match = requireNotNull(retry(.55f))
        assertEquals(person.personId, match.personId)
        assertEquals(.44f, match.rawVisualSimilarity, 1e-5f)
    }

    @Test fun vetoesAndCompetingClaimsStopBeforeRunningTheModel() {
        fun blocked(query: PhotoFaceForAssignment = face, people: List<ClusterCandidate> = listOf(person),
                    used: Set<String> = emptySet(), others: List<PhotoFaceForAssignment> = emptyList()) {
            assertNull(FaceSecondOpinion.retry(query, others, people, used, emptySet()) {
                error("Unexpected second pass")
            })
        }
        blocked(face.copy(embedding = vector(.35f)))
        blocked(face.copy(isBackgroundPasserby = true))
        blocked(face.copy(ageBand = FaceAgeBand.YOUNG_CHILD))
        blocked(face.copy(isUnclearBlurryOnly = true))
        blocked(face.copy(forbiddenPersonIds = setOf(person.personId)))
        blocked(used = setOf(person.personId))
        blocked(others = listOf(face.copy(faceIndex = 2)))
        blocked(people = listOf(person, person.copy(personId = "rival")))
        blocked(people = listOf(person.copy(isNamed = false)))
        blocked(people = listOf(person.copy(sampleCount = 1)))
        blocked(people = listOf(person.copy(ageBand = FaceAgeBand.INFANT_OR_TODDLER)))
        blocked(people = listOf(person.copy(negativePrototypes = listOf(face.embedding))))
    }

    @Test fun inputHasNormalizedBlueGreenRedPlanesAndHorizontalMirror() {
        val pair = AdaFaceVerifier.bgrPair(intArrayOf(0xff0000, 0x0000ff, 0x00ff00, 0), 2)
        assertArrayEquals(floatArrayOf(
            -1f, 1f, -1f, -1f, -1f, -1f, 1f, -1f, 1f, -1f, -1f, -1f,
            1f, -1f, -1f, -1f, -1f, -1f, -1f, 1f, -1f, 1f, -1f, -1f
        ), pair, 0f)
    }
}
