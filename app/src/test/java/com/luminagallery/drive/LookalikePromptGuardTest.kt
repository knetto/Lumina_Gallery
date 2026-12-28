package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.ClusterCandidate
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.RetroactiveFaceCandidate
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.ui.screens.people.rankReassignCandidatesShared
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

class LookalikePromptGuardTest {

    private fun basis(dim: Int, vararg entries: Pair<Int, Float>): FloatArray {
        val out = FloatArray(dim)
        for ((idx, v) in entries) out[idx] = v
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun blended(dim: Int, targetCos: Float, primaryIdx: Int = 0, otherIdx: Int = 1): FloatArray {
        val out = FloatArray(dim)
        out[primaryIdx] = targetCos
        out[otherIdx] = sqrt((1f - targetCos * targetCos).coerceAtLeast(0f))
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun petV2CatVec(
        openNoodleVec: FloatArray,
        coatVal: Float = 0.35f,
        spatialVal: Float = 0.35f,
        megaBVec: FloatArray? = null
    ): FloatArray {
        val dim = PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM
        val out = FloatArray(dim)
        val coatStart = PetRecognitionEngine.PET_BREED_SLOTS
        val spatialStart = coatStart + PetRecognitionEngine.PET_COAT_SLOTS
        val onStart = PetRecognitionEngine.PET_EMBEDDING_DIM
        val mbStart = onStart + PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS
        for (i in coatStart until spatialStart) out[i] = coatVal * 0.08f
        for (i in spatialStart until onStart) out[i] = spatialVal * 0.06f
        val onLen = minOf(openNoodleVec.size, PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS)
        for (i in 0 until onLen) out[onStart + i] = openNoodleVec[i] * 0.80f
        if (megaBVec != null) {
            val mbLen = minOf(megaBVec.size, dim - mbStart)
            for (i in 0 until mbLen) out[mbStart + i] = megaBVec[i] * 0.45f
        }
        return FaceClusteringEngine.l2Normalize(out)
    }

    @Test
    fun borderlineMatches_blocksLookalikeBrothersWhoCoOccurOrScoreCloserToRival() {
        val vecA = basis(512, 0 to 1f)
        // Brother B shares ~0.35 cosine with Brother A
        val vecB = basis(512, 0 to 0.35f, 1 to sqrt(1f - 0.35f * 0.35f))

        // Brother A & B co-occurred in "fam_1" (proven distinct brothers!)
        val brotherA = ClusterCandidate(
            personId = "brother_a",
            centroid = vecA,
            sampleCount = 40,
            isNamed = false,
            photoIds = setOf("fam_1", "a1", "a2", "a3"),
            companionAdultCounts = mapOf("mom" to 8, "dad" to 6)
        )
        val brotherB = ClusterCandidate(
            personId = "brother_b",
            centroid = vecB,
            sampleCount = 37,
            isNamed = false,
            photoIds = setOf("fam_1", "b1", "b2", "b3"),
            companionAdultCounts = mapOf("mom" to 7, "dad" to 5)
        )

        // Ambiguous shot scoring 0.43 to A and 0.40 to B -> proven distinct brothers MUST NOT cross-prompt!
        val ambiguousBrotherShot = FaceClusteringEngine.l2Normalize(
            FloatArray(512) { i ->
                when (i) {
                    0 -> 0.43f
                    1 -> 0.266f // dot with vecB = 0.43*0.35 + 0.266*0.9367 = 0.400
                    2 -> 0.863f
                    else -> 0f
                }
            }
        )
        val soloCluster = ClusterCandidate(
            personId = "solo_1",
            centroid = ambiguousBrotherShot,
            sampleCount = 1,
            photoIds = setOf("p_amb")
        )
        val ambMatches = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = brotherA,
            allClusters = listOf(brotherA, brotherB, soloCluster),
            candidateFaces = listOf(
                RetroactiveFaceCandidate(
                    faceId = "f_amb",
                    itemId = "p_amb",
                    sourcePersonId = "solo_1",
                    embedding = ambiguousBrotherShot,
                    qualityScore = 0.8f
                )
            )
        )
        assertTrue("Proven distinct brothers within 0.03 margin must not cross-prompt", ambMatches.isEmpty())

        // Even WITHOUT co-occurring photo, if unnamed Brother B scores HIGHER (0.46) than Brother A (0.42),
        // Brother A must NOT prompt!
        val brotherBNoSharedPhoto = brotherB.copy(photoIds = setOf("b1", "b2", "b3", "b4"))
        val closerToB = FaceClusteringEngine.l2Normalize(
            FloatArray(512) { i ->
                when (i) {
                    0 -> 0.42f
                    1 -> 0.335f // dot with vecB = 0.42*0.35 + 0.335*0.9367 = 0.461
                    3 -> 0.843f
                    else -> 0f
                }
            }
        )
        val soloCloserB = ClusterCandidate("solo_b", closerToB, sampleCount = 1, photoIds = setOf("p_cb"))
        val eclipsed = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = brotherA,
            allClusters = listOf(brotherA, brotherBNoSharedPhoto, soloCloserB),
            candidateFaces = listOf(
                RetroactiveFaceCandidate(
                    faceId = "f_cb",
                    itemId = "p_cb",
                    sourcePersonId = "solo_b",
                    embedding = closerToB,
                    qualityScore = 0.8f
                )
            )
        )
        assertTrue("When unnamed rival scores 0.46 > target 0.42, target must be eclipsed", eclipsed.isEmpty())

        // Shared-family companion bonus must NOT boost Brother A over proven distinct Brother B!
        val companionBoostAttempt = FaceClusteringEngine.l2Normalize(
            FloatArray(512) { i ->
                when (i) {
                    0 -> 0.355f // below 0.37 eff floor without bonus; would become 0.41 with Mom+Dad bonus!
                    1 -> 0.230f // dot with vecB = 0.355*0.35 + 0.230*0.9367 = 0.340
                    4 -> 0.906f
                    else -> 0f
                }
            }
        )
        val compBlocked = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = brotherA,
            allClusters = listOf(brotherA, brotherB),
            candidateFaces = listOf(
                RetroactiveFaceCandidate(
                    faceId = "f_comp",
                    itemId = "p_comp",
                    sourcePersonId = "",
                    embedding = companionBoostAttempt,
                    qualityScore = 0.7f,
                    coOccurringAdultIds = setOf("mom", "dad")
                )
            )
        )
        assertTrue("Shared parents must not lift Brother A onto Brother B's borderline face", compBlocked.isEmpty())

        // Genuine clear photo of Brother A (0.52 to A, 0.18 to B) MUST still surface!
        val clearBrotherA = blended(512, 0.52f, primaryIdx = 0, otherIdx = 5)
        val soloA = ClusterCandidate("solo_a", clearBrotherA, sampleCount = 1, photoIds = setOf("p_a"))
        val validMatches = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = brotherA,
            allClusters = listOf(brotherA, brotherB, soloA),
            candidateFaces = listOf(
                RetroactiveFaceCandidate(
                    faceId = "f_a",
                    itemId = "p_a",
                    sourcePersonId = "solo_a",
                    embedding = clearBrotherA,
                    qualityScore = 0.8f
                )
            )
        )
        assertEquals("Genuine Brother A match must still surface", listOf("f_a"), validMatches.map { it.faceId })
    }

    @Test
    fun borderlineMatches_doesNotPluckFaceFromEstablishedUnnamedRivalCluster() {
        val vecA = basis(512, 0 to 1f)
        val vecB = basis(512, 0 to 0.42f, 1 to sqrt(1f - 0.42f * 0.42f))
        val brotherA = ClusterCandidate("brother_a", vecA, sampleCount = 20, photoIds = setOf("a1", "a2"))
        // Unnamed established 6-photo cluster of Brother B (no co-occurring photo with A yet)
        val brotherB = ClusterCandidate("brother_b", vecB, sampleCount = 6, isNamed = false, photoIds = setOf("b1", "b2", "b3", "b4", "b5", "b6"))
        val faceInB = RetroactiveFaceCandidate(
            faceId = "f_b1",
            itemId = "b1",
            sourcePersonId = "brother_b",
            embedding = vecB, // matches its own 6-photo cluster at 1.00, matches A at 0.42
            qualityScore = 0.85f
        )
        val found = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = brotherA,
            allClusters = listOf(brotherA, brotherB),
            candidateFaces = listOf(faceInB)
        )
        assertTrue("Face squarely inside established unnamed cluster must not prompt for rival", found.isEmpty())
    }

    @Test
    fun differentCatsWithSimilarCoats_vetoedByDisagreeingLocalizedHeads() {
        val bodyCatA = petV2CatVec(basis(512, 0 to 1f), coatVal = 0.35f, spatialVal = 0.35f)
        val bodyCatB = petV2CatVec(blended(512, 0.46f, primaryIdx = 0, otherIdx = 2), coatVal = 0.35f, spatialVal = 0.35f)
        val headCatA = basis(512, 10 to 1f)
        val headCatB = blended(512, 0.18f, primaryIdx = 10, otherIdx = 11)
        val headSameCatA = blended(512, 0.58f, primaryIdx = 10, otherIdx = 12)

        val catA = ClusterCandidate(
            personId = "cat_a",
            centroid = bodyCatA,
            sampleCount = 8,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("ca1", "ca2", "ca3"),
            petHeadCentroid = headCatA,
            petHeadPrototypes = listOf(headCatA)
        )
        val catBSolo = ClusterCandidate(
            personId = "cat_b_solo",
            centroid = bodyCatB,
            sampleCount = 1,
            isNamed = false,
            entityKind = PersonClusterEntity.KIND_PET_CAT,
            photoIds = setOf("cb1"),
            petHeadCentroid = headCatB,
            petHeadPrototypes = listOf(headCatB)
        )
        val sameCatSolo = catBSolo.copy(
            personId = "cat_a_dup",
            photoIds = setOf("ca_dup"),
            petHeadCentroid = headSameCatA,
            petHeadPrototypes = listOf(headSameCatA)
        )

        // Possible match prompt: different cat with similar fur coat MUST be vetoed by disagreeing head!
        val wrongCatPossible = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = catA,
            allClusters = listOf(catA, catBSolo),
            candidateFaces = listOf(
                RetroactiveFaceCandidate(
                    faceId = "f_cb1",
                    itemId = "cb1",
                    sourcePersonId = "cat_b_solo",
                    embedding = bodyCatB,
                    qualityScore = 0.8f,
                    petHeadEmbedding = headCatB,
                    entityKind = PersonClusterEntity.KIND_PET_CAT
                )
            )
        )
        assertTrue("Different cat with disagreeing visible head must be vetoed in possible matches", wrongCatPossible.isEmpty())

        // Merge suggestion: different cat with similar fur coat MUST be vetoed by disagreeing head!
        val wrongCatMerge = FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(catA, catBSolo))
        assertTrue("Different cat with disagreeing visible head must be vetoed in merge suggestions", wrongCatMerge.isEmpty())

        // Same cat with agreeing visible head MUST STILL prompt cleanly in both!
        val rightCatPossible = FaceClusteringEngine.findBorderlineMatchesForPerson(
            target = catA,
            allClusters = listOf(catA, sameCatSolo),
            candidateFaces = listOf(
                RetroactiveFaceCandidate(
                    faceId = "f_ca_dup",
                    itemId = "ca_dup",
                    sourcePersonId = "cat_a_dup",
                    embedding = bodyCatB,
                    qualityScore = 0.8f,
                    petHeadEmbedding = headSameCatA,
                    entityKind = PersonClusterEntity.KIND_PET_CAT
                )
            )
        )
        assertEquals("Same cat with matching visible head must still surface", listOf("f_ca_dup"), rightCatPossible.map { it.faceId })

        val rightCatMerge = FaceClusteringEngine.findInteractiveMergeSuggestions(listOf(catA, sameCatSolo))
        assertEquals("Same cat with matching visible head must still suggest merge", 1, rightCatMerge.size)
    }

    @Test
    fun mergeSuggestionsWithFocusPersonId_blocksSiblingTriangulationInsideWrongBrothersAlbum() {
        val vecA = basis(512, 0 to 1f)
        val vecB = basis(512, 0 to 0.36f, 1 to sqrt(1f - 0.36f * 0.36f))
        // Subcluster of Brother B: matches Brother B at ~0.62, Brother A at 0.44
        val vecSubB = FaceClusteringEngine.l2Normalize(
            FloatArray(512) { i ->
                when (i) {
                    0 -> 0.44f
                    1 -> 0.495f // dot with vecB = 0.44*0.36 + 0.495*0.933 = 0.620
                    2 -> 0.749f
                    else -> 0f
                }
            }
        )
        val brotherA = ClusterCandidate("brother_a", vecA, sampleCount = 40, photoIds = setOf("fam1", "a1"))
        val brotherB = ClusterCandidate("brother_b", vecB, sampleCount = 24, photoIds = setOf("fam1", "b1"))
        val subB = ClusterCandidate("sub_b", vecSubB, sampleCount = 3, photoIds = setOf("sb1", "sb2", "sb3"))

        val insideBrotherA = FaceClusteringEngine.findInteractiveMergeSuggestions(
            clusters = listOf(brotherA, brotherB, subB),
            focusPersonId = "brother_a"
        )
        assertTrue(
            "Inside Brother A's album, Brother B's subcluster (0.62 to B vs 0.44 to A) must be blocked",
            insideBrotherA.isEmpty()
        )

        val insideBrotherB = FaceClusteringEngine.findInteractiveMergeSuggestions(
            clusters = listOf(brotherA, brotherB, subB),
            focusPersonId = "brother_b"
        )
        assertEquals("Inside Brother B's album, SubB must still suggest combining", 1, insideBrotherB.size)
    }

    @Test
    fun rankReassignCandidatesShared_marksPetV2LikelyMatchAndSortsSameSpeciesFirst() {
        val catAEmb = petV2CatVec(basis(512, 0 to 1f))
        val catBEmb = petV2CatVec(blended(512, 0.50f, primaryIdx = 0, otherIdx = 3))
        val dogCEmb = petV2CatVec(basis(512, 8 to 1f))

        val catA = PersonSummary("cat_a", "Whiskers", false, false, null, "p1", 10, setOf("p1"), entityKind = PersonClusterEntity.KIND_PET_CAT)
        val catB = PersonSummary("cat_b", "Luna", false, false, null, "p2", 6, setOf("p2"), entityKind = PersonClusterEntity.KIND_PET_CAT)
        val dogC = PersonSummary("dog_c", "Buddy", false, false, null, "p3", 12, setOf("p3"), entityKind = PersonClusterEntity.KIND_PET_DOG)

        val entities = listOf(
            PersonClusterEntity(personId = "cat_a", name = "Whiskers", centroidBlob = FaceClusteringEngine.encodeEmbedding(catAEmb), sampleCount = 10, updatedAtEpochMs = 1_700_000_000_000L, entityKind = PersonClusterEntity.KIND_PET_CAT),
            PersonClusterEntity(personId = "cat_b", name = "Luna", centroidBlob = FaceClusteringEngine.encodeEmbedding(catBEmb), sampleCount = 6, updatedAtEpochMs = 1_700_000_000_000L, entityKind = PersonClusterEntity.KIND_PET_CAT),
            PersonClusterEntity(personId = "dog_c", name = "Buddy", centroidBlob = FaceClusteringEngine.encodeEmbedding(dogCEmb), sampleCount = 12, updatedAtEpochMs = 1_700_000_000_000L, entityKind = PersonClusterEntity.KIND_PET_DOG)
        )

        val ranked = rankReassignCandidatesShared(
            current = catA,
            otherPersons = listOf(dogC, catB),
            allEntities = entities,
            embeddings = listOf(catBEmb),
            alreadyInPhotoIds = emptySet()
        )
        assertEquals("cat_b", ranked.first().person.personId)
        assertTrue("PetV2 cat match must be flagged isLikelyMatch", ranked.first().isLikelyMatch)

        // Even with empty embeddings fallback, same-species cats must sort ahead of dogs!
        val fallbackOrder = rankReassignCandidatesShared(
            current = catA,
            otherPersons = listOf(dogC, catB),
            allEntities = entities,
            embeddings = emptyList(),
            alreadyInPhotoIds = emptySet()
        )
        assertEquals(listOf("cat_b", "dog_c"), fallbackOrder.map { it.person.personId })
        assertFalse(fallbackOrder.first().isLikelyMatch)
    }
}
