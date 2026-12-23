package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMergeSuggestionUi
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.ui.screens.people.FrozenReviewDeckState
import com.luminagallery.drive.ui.screens.people.PeopleReviewDeckEngine
import com.luminagallery.drive.ui.screens.people.PeopleReviewDeckItem
import com.luminagallery.drive.ui.screens.people.TeachAiReviewItemUi
import com.luminagallery.drive.ui.screens.people.computeFittedFaceRect
import com.luminagallery.drive.ui.screens.people.intersectSmallSet
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PeopleReviewDeckSessionTest {

    private fun person(
        id: String,
        name: String = "",
        photos: Set<String> = setOf("p_$id")
    ): PersonSummary = PersonSummary(
        personId = id,
        name = name,
        isHidden = false,
        isFavorite = false,
        coverCropPath = null,
        coverPhotoId = photos.firstOrNull(),
        photoCount = photos.size,
        photoIds = photos
    )

    private fun media(id: String): MediaItem = MediaItem(
        id = id,
        parentId = "bucket",
        name = "$id.jpg",
        mimeType = "image/jpeg",
        mediaType = MediaType.PHOTO,
        sizeBytes = 100_000L,
        createdTimeEpochMs = 1_000L,
        monthYearLabel = "Dec 2026",
        fullDateLabel = "Dec 17, 2026",
        thumbnailLink = null,
        width = 1000,
        height = 1000,
        rotation = 0,
        durationMillis = null,
        exif = ExifMetadata(null, null, null, null, null, null, null, null),
        isLocal = true,
        localContentUri = "content://media/external/images/media/$id",
        relativePath = "DCIM",
        storagePath = "DCIM/$id.jpg"
    )

    private fun mergeItem(
        target: PersonSummary,
        source: PersonSummary,
        sim: Float = 0.72f,
        memKey: String? = null
    ): PeopleReviewDeckItem.Merge = PeopleReviewDeckItem.Merge(
        PersonMergeSuggestionUi(
            target = target,
            source = source,
            similarity = sim,
            reason = FaceClusteringEngine.MergeSuggestionReason.SIMILAR_FACE,
            memoryPairKey = memKey
        )
    )

    private fun possibleItem(
        target: PersonSummary,
        faceId: String,
        itemId: String,
        sourcePersonId: String = "",
        sim: Float = 0.56f
    ): PeopleReviewDeckItem.PossibleMatch = PeopleReviewDeckItem.PossibleMatch(
        TeachAiReviewItemUi.PossibleMatch(
            id = "${target.personId}_${faceId}",
            targetPerson = target,
            faceId = faceId,
            item = media(itemId),
            cropPath = null,
            similarity = sim,
            sourcePersonId = sourcePersonId
        )
    )

    @Test
    fun frozenDeckNeverChangesCountOrHeadWhenLiveBackgroundEmissionsArrive() {
        val alex = person("alex", "Alex", setOf("p1", "p2", "p3"))
        val u1 = person("u1", "", setOf("p4"))
        val u2 = person("u2", "", setOf("p5"))
        val p1 = possibleItem(alex, "f_p6", "p6", sourcePersonId = "u3")

        val initialDeck = listOf(
            mergeItem(alex, u1),
            mergeItem(alex, u2),
            p1
        )
        var state: FrozenReviewDeckState<PeopleReviewDeckItem> = FrozenReviewDeckState()

        // 1. Cold open snapshots initial 3-card batch cleanly (`3 left`)
        state = PeopleReviewDeckEngine.onLiveCandidatesUpdated(state, initialDeck) { it.deckKey }
        assertEquals(3, state.activeItems.size)
        assertFalse(state.batchCompleted)
        assertEquals(0, state.pendingAvailableCount)
        assertEquals(initialDeck.map { it.deckKey }, state.activeItems.map { it.deckKey })

        // 2. Background scan + active learning emits a reordered list that ALSO drops m(alex, u2)
        //    and adds 2 brand-new suggestions: active deck MUST remain 100% frozen at 3 left!
        val bob = person("bob", "Bob", setOf("p7", "p8"))
        val newU4 = person("u4", "", setOf("p9"))
        val newU5 = person("u5", "", setOf("p10"))
        val liveAfterBgScan = listOf(
            mergeItem(bob, newU4),
            p1,
            mergeItem(bob, newU5),
            mergeItem(alex, u1)
        )
        state = PeopleReviewDeckEngine.onLiveCandidatesUpdated(state, liveAfterBgScan) { it.deckKey }
        assertEquals(3, state.activeItems.size)
        assertEquals(initialDeck.map { it.deckKey }, state.activeItems.map { it.deckKey })
        assertEquals(2, state.pendingAvailableCount)

        // 3. Monotonic tap countdown: 3 -> 2 -> 1 -> completed
        state = PeopleReviewDeckEngine.onTapAdvance(
            state = state,
            actedKey = initialDeck[0].deckKey,
            keyOf = { it.deckKey }
        )
        assertEquals(2, state.activeItems.size)
        assertFalse(state.batchCompleted)

        state = PeopleReviewDeckEngine.onTapAdvance(
            state = state,
            actedKey = initialDeck[1].deckKey,
            keyOf = { it.deckKey }
        )
        assertEquals(1, state.activeItems.size)
        assertEquals(p1.deckKey, state.activeItems.first().deckKey)
        assertFalse(state.batchCompleted)

        state = PeopleReviewDeckEngine.onTapAdvance(
            state = state,
            actedKey = p1.deckKey,
            keyOf = { it.deckKey }
        )
        assertTrue(state.activeItems.isEmpty())
        assertTrue(state.batchCompleted)

        // 4. Completing batch does NOT auto-pop new cards; shows calm pending count until user taps Review
        val pendingAfterSweep = listOf(mergeItem(bob, newU4), mergeItem(bob, newU5))
        state = PeopleReviewDeckEngine.onLiveCandidatesUpdated(state, pendingAfterSweep) { it.deckKey }
        assertTrue(state.activeItems.isEmpty())
        assertTrue(state.batchCompleted)
        assertEquals(2, state.pendingAvailableCount)

        // 5. Explicit user action loads the pending batch cleanly
        state = PeopleReviewDeckEngine.onReviewPendingBatch(pendingAfterSweep)
        assertEquals(2, state.activeItems.size)
        assertFalse(state.batchCompleted)
        assertEquals(0, state.pendingAvailableCount)
    }

    @Test
    fun pruneAfterMergeAccepted_handlesTrianglesDuplicatesAndAbsorbedPossibleMatches() {
        val alex = person("alex", "Alex", setOf("p1", "p2", "p3"))
        val u1 = person("u1", "", setOf("p4", "p5"))
        val u2 = person("u2", "", setOf("p6"))
        val uCoOccur = person("u_co", "", setOf("p1", "p99")) // already shares photo p1 with Alex!
        val accepted = PersonMergeSuggestionUi(
            target = alex,
            source = u1,
            similarity = 0.81f,
            reason = FaceClusteringEngine.MergeSuggestionReason.SIMILAR_FACE,
            memoryPairKey = "m_alex::m_u1"
        )

        val remaining = listOf(
            // Triangle (u1, u2): should remap cleanly to (alex, u2)
            mergeItem(u1, u2),
            // Source u1 <-> uCoOccur shares p1 with Alex -> must be dropped!
            mergeItem(u1, uCoOccur),
            // Duplicate PossibleMatch whose source was just absorbed (u1) -> must be dropped
            possibleItem(alex, "f_from_u1", "p4", sourcePersonId = "u1"),
            // PossibleMatch targeting u1 on new photo p7 -> should remap target to updated Alex
            possibleItem(u1, "f_u1_other", "p7", sourcePersonId = "u3"),
            // PossibleMatch for unrelated friend stays untouched
            possibleItem(person("sam", "Sam", setOf("p20")), "f_sam", "p21", sourcePersonId = "u4")
        )

        val pruned = PeopleReviewDeckEngine.pruneAfterMergeAccepted(remaining, accepted)
        assertEquals(3, pruned.size)

        val remappedMerge = pruned[0] as PeopleReviewDeckItem.Merge
        assertEquals("alex", remappedMerge.suggestion.target.personId)
        assertEquals("u2", remappedMerge.suggestion.source.personId)
        assertEquals(5, remappedMerge.suggestion.target.photoCount)

        val remappedPossible = pruned[1] as PeopleReviewDeckItem.PossibleMatch
        assertEquals("alex", remappedPossible.prompt.targetPerson.personId)
        assertEquals("alex_f_u1_other", remappedPossible.prompt.id)
        assertEquals(5, remappedPossible.prompt.targetPerson.photoCount)

        val samPossible = pruned[2] as PeopleReviewDeckItem.PossibleMatch
        assertEquals("sam", samPossible.prompt.targetPerson.personId)
    }

    @Test
    fun pruneAfterMergeDismissedAndPossibleActionsCleanlyPruneInvalidatedItemsOnly() {
        val alex = person("alex", "Alex", setOf("p1", "p2"))
        val u1 = person("u1", "", setOf("p3"))
        val u2 = person("u2", "", setOf("p4"))

        val dismissed = PersonMergeSuggestionUi(
            target = alex,
            source = u1,
            similarity = 0.62f,
            reason = FaceClusteringEngine.MergeSuggestionReason.SIMILAR_FACE,
            memoryPairKey = "m_alex::m_u1"
        )
        val deckAfterDismiss = PeopleReviewDeckEngine.pruneAfterMergeDismissed(
            remaining = listOf(
                mergeItem(alex, u1),
                mergeItem(alex, u2),
                possibleItem(alex, "f_u1", "p3", sourcePersonId = "u1"),
                possibleItem(alex, "f_u2", "p4", sourcePersonId = "u2")
            ),
            dismissed = dismissed
        )
        assertEquals(
            listOf(
                mergeItem(alex, u2).deckKey,
                possibleItem(alex, "f_u2", "p4", sourcePersonId = "u2").deckKey
            ),
            deckAfterDismiss.map { it.deckKey }
        )

        val confirmed = possibleItem(alex, "f_u2", "p4", sourcePersonId = "u2").prompt
        val afterConfirm = PeopleReviewDeckEngine.pruneAfterPossibleConfirmed(
            remaining = listOf(
                mergeItem(alex, u2), // redundant with confirmed (alex, u2)
                possibleItem(alex, "f_u2_dup", "p4", sourcePersonId = "u3"), // same photo for alex
                possibleItem(alex, "f_u2_other_photo", "p5", sourcePersonId = "u2"), // same source u2
                possibleItem(alex, "f_keep", "p6", sourcePersonId = "u9")
            ),
            confirmed = confirmed
        )
        assertEquals(
            listOf(possibleItem(alex, "f_keep", "p6", sourcePersonId = "u9").deckKey),
            afterConfirm.map { it.deckKey }
        )

        val rejected = possibleItem(alex, "f_keep", "p6", sourcePersonId = "u9").prompt
        val afterReject = PeopleReviewDeckEngine.pruneAfterPossibleRejected(
            remaining = listOf(
                possibleItem(alex, "f_keep", "p6", sourcePersonId = "u9"),
                possibleItem(alex, "f_sibling", "p7", sourcePersonId = "u10")
            ),
            rejected = rejected
        )
        assertEquals(
            listOf(possibleItem(alex, "f_sibling", "p7", sourcePersonId = "u10").deckKey),
            afterReject.map { it.deckKey }
        )
    }

    @Test
    fun externallyAuditedOrMergedItemsPrunedImmediatelyFromFrozenPeopleDeckAndOnReenter() {
        val alex = person("alex", "Alex", setOf("p1", "p2", "p3"))
        val u1 = person("u1", "", setOf("p4"))
        val u2 = person("u2", "", setOf("p5"))
        val bob = person("bob", "Bob", setOf("p6", "p7"))
        val u3 = person("u3", "", setOf("p8"))

        val mAlexU1 = mergeItem(alex, u1)
        val mAlexU2 = mergeItem(alex, u2)
        val mBobU3 = mergeItem(bob, u3)

        var state: FrozenReviewDeckState<PeopleReviewDeckItem> = FrozenReviewDeckState()
        state = PeopleReviewDeckEngine.onLiveCandidatesUpdated(
            state = state,
            liveCandidates = listOf(mAlexU1, mAlexU2, mBobU3),
            keyOf = { it.deckKey }
        )
        assertEquals(3, state.activeItems.size)

        // User opens Alex's folder and dismisses/combines (alex, u1): live updates MUST prune
        // (alex, u1) immediately from the People screen top banner instead of leaving a dead card!
        val blockedKeys = setOf(mAlexU1.deckKey)
        state = PeopleReviewDeckEngine.onLiveCandidatesUpdated(
            state = state,
            liveCandidates = listOf(mAlexU2, mBobU3),
            keyOf = { it.deckKey },
            isInvalidated = { it.deckKey in blockedKeys }
        )
        assertEquals(listOf(mAlexU2.deckKey, mBobU3.deckKey), state.activeItems.map { it.deckKey })

        // User returns to PeopleScreen after auditing (alex, u2) inside Alex's folder, and Bob
        // gained a new photo: reconcileOnReenter drops (alex, u2) and refreshes Bob's count!
        val bobUpdated = person("bob", "Bob", setOf("p6", "p7", "p9"))
        val mBobU3Refreshed = mergeItem(bobUpdated, u3)
        val newCard = mergeItem(alex, person("u4", "", setOf("p10")))
        state = PeopleReviewDeckEngine.reconcileOnReenter(
            state = state,
            liveCandidates = listOf(mBobU3Refreshed, newCard),
            keyOf = { it.deckKey },
            isInvalidated = { it.deckKey == mAlexU2.deckKey }
        )
        assertEquals(listOf(mBobU3Refreshed.deckKey), state.activeItems.map { it.deckKey })
        val keptMerge = state.activeItems.single() as PeopleReviewDeckItem.Merge
        assertEquals(3, keptMerge.suggestion.target.photoCount)
        assertEquals(1, state.pendingAvailableCount)

        // If ALL active cards were audited while inside folders, returning immediately surfaces
        // fresh remaining suggestions rather than getting stuck empty or dead.
        state = PeopleReviewDeckEngine.reconcileOnReenter(
            state = state,
            liveCandidates = listOf(newCard),
            keyOf = { it.deckKey },
            isInvalidated = { it.deckKey == mBobU3Refreshed.deckKey }
        )
        assertEquals(listOf(newCard.deckKey), state.activeItems.map { it.deckKey })
        assertFalse(state.batchCompleted)
    }

    @Test
    fun computeFittedFaceRect_rejectsNaNInfiniteAndInvertedBoxes() {
        assertNull(computeFittedFaceRect(400f, 300f, 1000f, 1000f, Float.NaN, 0.1f, 0.5f, 0.5f))
        assertNull(computeFittedFaceRect(400f, 300f, 1000f, 1000f, 0.1f, Float.POSITIVE_INFINITY, 0.5f, 0.5f))
        assertNull(computeFittedFaceRect(Float.NaN, 300f, 1000f, 1000f, 0.1f, 0.1f, 0.5f, 0.5f))
        assertNull(computeFittedFaceRect(400f, 300f, 1000f, 1000f, 0.6f, 0.2f, 0.4f, 0.5f))
        assertNull(computeFittedFaceRect(400f, 300f, 1000f, 1000f, 0.2f, 0.6f, 0.5f, 0.6f))
        assertNull(computeFittedFaceRect(0f, 300f, 1000f, 1000f, 0.2f, 0.2f, 0.5f, 0.5f))

        val valid = computeFittedFaceRect(400f, 300f, 1000f, 1000f, 0.2f, 0.1f, 0.6f, 0.5f)
        assertNotNull(valid)
        // Image is 1:1 fitted into 400x300 -> drawn 300x300 centered at offsetX = 50, offsetY = 0
        assertEquals(110f, valid!!.left, 0.01f)
        assertEquals(30f, valid.top, 0.01f)
        assertEquals(120f, valid.width, 0.01f)
        assertEquals(120f, valid.height, 0.01f)
    }

    @Test
    fun intersectSmallSet_matchesExactIntersectionRegardlessOfOperandSizes() {
        val big = (1..1000).map { "p$it" }.toHashSet()
        val smallDisjoint = setOf("x1", "x2", "x3")
        val smallOverlap = setOf("p5", "p999", "missing")

        assertTrue(intersectSmallSet(big, smallDisjoint).isEmpty())
        assertTrue(intersectSmallSet(smallDisjoint, big).isEmpty())
        assertTrue(intersectSmallSet(emptySet(), big).isEmpty())
        assertEquals(setOf("p5", "p999"), intersectSmallSet(big, smallOverlap))
        assertEquals(setOf("p5", "p999"), intersectSmallSet(smallOverlap, big))
    }
}
