package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMergeSuggestionUi
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.ui.screens.people.PersonReviewItem
import com.luminagallery.drive.ui.screens.people.PersonReviewQueueMath
import com.luminagallery.drive.ui.screens.people.PossibleFaceMatchUi
import com.luminagallery.drive.ui.screens.people.TeachAiReviewItemUi
import com.luminagallery.drive.ui.screens.people.UncertainFaceMatchUi
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class UnifiedPersonReviewTest {

    private fun person(
        id: String,
        name: String,
        photoCount: Int = 10,
        isFavorite: Boolean = false,
        isPet: Boolean = false
    ): PersonSummary = PersonSummary(
        personId = id,
        name = name,
        photoCount = photoCount,
        coverCropPath = "/tmp/$id.jpg",
        coverPhotoId = "${id}_p1",
        photoIds = (1..photoCount).mapTo(HashSet()) { "${id}_p$it" },
        isFavorite = isFavorite,
        isHidden = false,
        entityKind = if (isPet) "PET_DOG" else "HUMAN"
    )

    private fun media(id: String): MediaItem = MediaItem(
        id = id,
        parentId = "alb_1",
        name = "$id.jpg",
        mimeType = "image/jpeg",
        mediaType = MediaType.PHOTO,
        sizeBytes = 1024L,
        createdTimeEpochMs = 1_700_000_000_000L,
        monthYearLabel = "Nov 2023",
        fullDateLabel = "14 Nov 2023",
        thumbnailLink = null,
        width = 1000,
        height = 1000,
        rotation = 0,
        durationMillis = null,
        exif = ExifMetadata(null, null, null, null, null, null, null, null),
        isLocal = true,
        localContentUri = "content://media/$id"
    )

    @Test
    fun buildUnifiedQueue_combinesMergesPossibleAndUncertainBackToBackWithoutDuplicateSources() {
        val target = person("p_corne", "Corne", 40)
        val mergeSource = person("p_src1", "", 4)
        val otherSource = person("p_src2", "", 2)

        val merges = listOf(
            PersonMergeSuggestionUi(target = target, source = mergeSource, similarity = 0.62f)
        )
        val possible = listOf(
            // Duplicate of mergeSource -> must be deduplicated cleanly!
            PossibleFaceMatchUi(
                faceId = "f_dup",
                item = media("m_dup"),
                cropPath = "/tmp/f_dup.jpg",
                similarity = 0.58f,
                bboxLeft = 0f,
                bboxTop = 0f,
                bboxRight = 1f,
                bboxBottom = 1f,
                sourcePersonId = mergeSource.personId
            ),
            // Distinct source -> kept right after merges!
            PossibleFaceMatchUi(
                faceId = "f_new",
                item = media("m_new"),
                cropPath = "/tmp/f_new.jpg",
                similarity = 0.55f,
                bboxLeft = 0f,
                bboxTop = 0f,
                bboxRight = 1f,
                bboxBottom = 1f,
                sourcePersonId = otherSource.personId
            )
        )
        val uncertain = listOf(
            UncertainFaceMatchUi(
                faceId = "f_unc",
                item = media("m_unc"),
                cropPath = "/tmp/f_unc.jpg",
                similarity = 0.31f,
                bboxLeft = 0f,
                bboxTop = 0f,
                bboxRight = 1f,
                bboxBottom = 1f
            )
        )

        val queue = PersonReviewQueueMath.buildUnifiedQueue(
            merges = merges,
            possibleMatches = possible,
            uncertainFaces = uncertain
        )
        assertEquals(3, queue.size)
        assertTrue(queue[0] is PersonReviewItem.Merge)
        assertTrue(queue[1] is PersonReviewItem.Possible)
        assertEquals("f_new", (queue[1] as PersonReviewItem.Possible).match.faceId)
        assertTrue(queue[2] is PersonReviewItem.Uncertain)
        assertEquals("f_unc", (queue[2] as PersonReviewItem.Uncertain).match.faceId)

        // Banner summary reports combined count & clear breakdown
        val summary = PersonReviewQueueMath.formatBannerSummary(
            personName = "Corne",
            isPet = false,
            merges = merges,
            possibleMatches = listOf(possible[1]),
            uncertainFaces = uncertain
        )
        assertEquals("3 items to review for Corne", summary.title)
        assertEquals("1 same person · 1 possible match · 1 to check", summary.subtitle)
        assertEquals("Review", summary.actionLabel)
        assertEquals(3, summary.previewCropPaths.size)
    }

    @Test
    fun shouldRunInSheetFollowUp_triggersOnlyWhenEmptyAfterPositiveMutationUpToMaxRounds() {
        assertFalse(
            PersonReviewQueueMath.shouldRunInSheetFollowUp(
                remainingCount = 1,
                hadPositiveMutation = true,
                followUpRound = 0
            )
        )
        assertFalse(
            PersonReviewQueueMath.shouldRunInSheetFollowUp(
                remainingCount = 0,
                hadPositiveMutation = false,
                followUpRound = 0
            )
        )
        assertTrue(
            PersonReviewQueueMath.shouldRunInSheetFollowUp(
                remainingCount = 0,
                hadPositiveMutation = true,
                followUpRound = 0
            )
        )
        assertTrue(
            PersonReviewQueueMath.shouldRunInSheetFollowUp(
                remainingCount = 0,
                hadPositiveMutation = true,
                followUpRound = PersonReviewQueueMath.MAX_FOLLOW_UP_ROUNDS - 1
            )
        )
        assertFalse(
            PersonReviewQueueMath.shouldRunInSheetFollowUp(
                remainingCount = 0,
                hadPositiveMutation = true,
                followUpRound = PersonReviewQueueMath.MAX_FOLLOW_UP_ROUNDS
            )
        )
    }

    @Test
    fun buildGroupedLibraryReviewQueue_groupsAllReviewKindsPerPersonConsecutively() {
        val favPerson = person("p_fav", "Mama", photoCount = 50, isFavorite = true)
        val otherPerson = person("p_other", "Corne", photoCount = 30)
        val srcCluster = person("p_src", "", photoCount = 3)

        val m1 = media("m1")
        val m2 = media("m2")
        val m3 = media("m3")

        val merges = listOf(
            PersonMergeSuggestionUi(target = otherPerson, source = srcCluster, similarity = 0.65f)
        )
        val possible = listOf(
            TeachAiReviewItemUi.PossibleMatch(
                id = "p_fav_f1",
                targetPerson = favPerson,
                faceId = "f1",
                item = m1,
                cropPath = "/tmp/f1.jpg",
                similarity = 0.56f,
                sourcePersonId = "p_x"
            ),
            // Duplicate of merge pair (otherPerson, srcCluster) -> must be skipped
            TeachAiReviewItemUi.PossibleMatch(
                id = "p_other_fdup",
                targetPerson = otherPerson,
                faceId = "f_dup",
                item = m2,
                cropPath = "/tmp/fdup.jpg",
                similarity = 0.61f,
                sourcePersonId = srcCluster.personId
            )
        )
        val uncertainByPerson = mapOf(
            favPerson.personId to listOf(
                FaceClusteringEngine.UncertainFaceMatch(
                    faceId = "f_unc_fav",
                    itemId = m2.id,
                    cropPath = "/tmp/u1.jpg",
                    similarity = 0.30f,
                    bboxLeft = 0f,
                    bboxTop = 0f,
                    bboxRight = 1f,
                    bboxBottom = 1f
                )
            ),
            otherPerson.personId to listOf(
                FaceClusteringEngine.UncertainFaceMatch(
                    faceId = "f_unc_other",
                    itemId = m3.id,
                    cropPath = "/tmp/u2.jpg",
                    similarity = 0.28f,
                    bboxLeft = 0f,
                    bboxTop = 0f,
                    bboxRight = 1f,
                    bboxBottom = 1f
                )
            )
        )

        val queue = PersonReviewQueueMath.buildGroupedLibraryReviewQueue(
            mergeSuggestions = merges,
            possiblePrompts = possible,
            uncertainByPerson = uncertainByPerson,
            personsById = listOf(favPerson, otherPerson, srcCluster).associateBy { it.personId },
            mediaById = listOf(m1, m2, m3).associateBy { it.id }
        )

        // Favorite person's items MUST appear strictly consecutive first (Possible + Uncertain),
        // followed by otherPerson's items strictly consecutive (Merge + Uncertain), with f_dup dropped!
        assertEquals(4, queue.size)
        assertTrue(queue[0] is TeachAiReviewItemUi.PossibleMatch)
        assertEquals("p_fav", (queue[0] as TeachAiReviewItemUi.PossibleMatch).targetPerson.personId)
        assertTrue(queue[1] is TeachAiReviewItemUi.UncertainOutlier)
        assertEquals("p_fav", (queue[1] as TeachAiReviewItemUi.UncertainOutlier).ownerPerson.personId)
        assertTrue(queue[2] is TeachAiReviewItemUi.MergePair)
        assertEquals("p_other", (queue[2] as TeachAiReviewItemUi.MergePair).suggestion.target.personId)
        assertTrue(queue[3] is TeachAiReviewItemUi.UncertainOutlier)
        assertEquals("p_other", (queue[3] as TeachAiReviewItemUi.UncertainOutlier).ownerPerson.personId)
    }

    @Test
    fun staleDotPruning_clearsDotsAtZeroMsWhenCachesAreEmptyOrHandled() {
        val p1 = person("p1", "Corne")
        val p2 = person("p2", "Mama")
        val p3 = person("p3", "Opa")
        val dummyMedia = media("m1")

        // p1 cache explicitly empty (just audited!), p2 has 1 remaining face, p3 cache unpopulated
        val prunedUncertain = PersonReviewQueueMath.pruneStaleUncertainAuditIds(
            uncertainAuditPersonIds = setOf("p1", "p2", "p3"),
            cachedUncertainByPerson = mapOf(
                "p1" to emptyList(),
                "p2" to listOf(
                    FaceClusteringEngine.UncertainFaceMatch(
                        faceId = "f_p2",
                        itemId = "m1",
                        cropPath = null,
                        similarity = 0.25f,
                        bboxLeft = 0f,
                        bboxTop = 0f,
                        bboxRight = 1f,
                        bboxBottom = 1f
                    )
                )
            ),
            handledUncertainFaceIds = emptySet()
        )
        assertEquals(setOf("p2", "p3"), prunedUncertain)

        // Once f_p2 is marked handled, p2 immediately clears too!
        val prunedAfterTap = PersonReviewQueueMath.pruneStaleUncertainAuditIds(
            uncertainAuditPersonIds = setOf("p1", "p2"),
            cachedUncertainByPerson = mapOf(
                "p1" to emptyList(),
                "p2" to listOf(
                    FaceClusteringEngine.UncertainFaceMatch(
                        faceId = "f_p2",
                        itemId = "m1",
                        cropPath = null,
                        similarity = 0.25f,
                        bboxLeft = 0f,
                        bboxTop = 0f,
                        bboxRight = 1f,
                        bboxBottom = 1f
                    )
                )
            ),
            handledUncertainFaceIds = setOf("f_p2")
        )
        assertTrue(prunedAfterTap.isEmpty())

        // Possible prompts pruned when LVFace-verified cache explicitly holds emptyList() for p1
        val prompts = listOf(
            TeachAiReviewItemUi.PossibleMatch(
                id = "p1_f1",
                targetPerson = p1,
                faceId = "f1",
                item = dummyMedia,
                cropPath = null,
                similarity = 0.52f
            ),
            TeachAiReviewItemUi.PossibleMatch(
                id = "p2_f2",
                targetPerson = p2,
                faceId = "f2",
                item = dummyMedia,
                cropPath = null,
                similarity = 0.54f
            )
        )
        val prunedPrompts = PersonReviewQueueMath.pruneStalePossiblePrompts(
            prompts = prompts,
            cachedPossibleByPerson = mapOf(
                "p1" to emptyList(),
                "p2" to listOf(
                    FaceClusteringEngine.PossibleFaceMatch(
                        faceId = "f2",
                        itemId = "m1",
                        cropPath = null,
                        similarity = 0.54f,
                        rawVisualSimilarity = 0.54f,
                        bboxLeft = 0f,
                        bboxTop = 0f,
                        bboxRight = 1f,
                        bboxBottom = 1f,
                        sourcePersonId = "p_src"
                    )
                )
            )
        )
        assertEquals(listOf("p2_f2"), prunedPrompts.map { it.id })
    }
}
