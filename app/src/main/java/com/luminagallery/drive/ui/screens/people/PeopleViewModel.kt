package com.luminagallery.drive.ui.screens.people

import android.content.Context
import android.net.Uri
import androidx.compose.runtime.Immutable
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.luminagallery.drive.AppContainer
import com.luminagallery.drive.data.local.LocalMediaRepository
import com.luminagallery.drive.data.local.PreferencesManager
import com.luminagallery.drive.data.local.dao.LightFaceRow
import com.luminagallery.drive.data.local.entity.MediaAnnotationEntity
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.PhotoLocationEntity
import com.luminagallery.drive.data.local.entity.PhotoOcrEntity
import com.luminagallery.drive.data.local.entity.PhotoSmartIndexEntity
import com.luminagallery.drive.data.remote.NetworkMonitor
import com.luminagallery.drive.data.repository.CloudProfileSyncManager
import com.luminagallery.drive.data.repository.GalleryExtrasRepository
import com.luminagallery.drive.data.repository.GalleryRepository
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary.SearchTerm
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMergeSuggestionUi
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec
import com.luminagallery.drive.data.repository.ai.SmartIndexProgress
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.TeachAiReviewItem
import com.luminagallery.drive.data.repository.sync.SmartScanScheduler
import com.luminagallery.drive.domain.model.GalleryStory
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.StoryCategory
import com.luminagallery.drive.domain.model.StoryKind
import com.luminagallery.drive.domain.model.StoryLook
import com.luminagallery.drive.domain.usecase.ExportMediaUseCase
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.FlowPreview
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.debounce
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.shareIn
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.onStart
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.flow.updateAndGet
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.util.Calendar
import java.util.Locale

@Immutable
sealed interface TeachAiReviewItemUi {
    val id: String

    @Immutable
    data class MergePair(
        override val id: String,
        val suggestion: PersonMergeSuggestionUi
    ) : TeachAiReviewItemUi

    @Immutable
    data class PossibleMatch(
        override val id: String,
        val targetPerson: PersonSummary,
        val faceId: String,
        val item: MediaItem,
        val cropPath: String?,
        val similarity: Float,
        val bboxLeft: Float = 0f,
        val bboxTop: Float = 0f,
        val bboxRight: Float = 0f,
        val bboxBottom: Float = 0f,
        val sourcePersonId: String = ""
    ) : TeachAiReviewItemUi

    @Immutable
    data class UncertainOutlier(
        override val id: String,
        val ownerPerson: PersonSummary,
        val faceId: String,
        val item: MediaItem,
        val cropPath: String?,
        val similarity: Float,
        val bboxLeft: Float = 0f,
        val bboxTop: Float = 0f,
        val bboxRight: Float = 0f,
        val bboxBottom: Float = 0f
    ) : TeachAiReviewItemUi

    @Immutable
    data class SuspiciousUnnamed(
        override val id: String,
        val person: PersonSummary,
        val faceId: String,
        val item: MediaItem,
        val qualityScore: Float,
        val cropPath: String?,
        val bboxLeft: Float = 0f,
        val bboxTop: Float = 0f,
        val bboxRight: Float = 0f,
        val bboxBottom: Float = 0f
    ) : TeachAiReviewItemUi
}

@Immutable
data class CombineCandidateUi(
    val person: PersonSummary,
    val visualSimilarity: Float,
    val similarityPercent: Int,
    val sharedFamilyCount: Int,
    val isEarlierEra: Boolean,
    val isYouthCluster: Boolean,
    val sharesPhoto: Boolean,
    val tier: FaceClusteringEngine.CombineMatchTier,
    val subtitleHint: String
) {
    val isSuggested: Boolean
        get() = tier == FaceClusteringEngine.CombineMatchTier.STRONG ||
            tier == FaceClusteringEngine.CombineMatchTier.LIKELY ||
            tier == FaceClusteringEngine.CombineMatchTier.EARLIER_ERA
}

@Immutable
data class ReassignCandidateUi(
    val person: PersonSummary,
    val similarity: Float,
    val similarityPercent: Int,
    val isLikelyMatch: Boolean,
    val alreadyInPhoto: Boolean
)

internal fun rankReassignCandidatesShared(
    current: PersonSummary,
    otherPersons: List<PersonSummary>,
    allEntities: List<PersonClusterEntity>,
    embeddings: List<FloatArray>,
    alreadyInPhotoIds: Set<String>
): List<ReassignCandidateUi> {
    val sameKindOthers = otherPersons
        .filter { it.personId != current.personId && !it.isHidden && it.isPet == current.isPet }
        .sortedWith(
            compareByDescending<PersonSummary> { it.entityKind == current.entityKind }
                .thenByDescending { it.isNamed }
                .thenByDescending { it.photoCount }
        )
    if (sameKindOthers.isEmpty()) return emptyList()
    val entityById = allEntities.associateBy { it.personId }
    val otherById = sameKindOthers.associateBy { it.personId }
    val clusterCandidates = sameKindOthers.mapNotNull { s ->
        val entity = entityById[s.personId] ?: return@mapNotNull null
        val centroid = FaceClusteringEngine.decodeEmbedding(entity.centroidBlob)
        if (centroid.isEmpty()) return@mapNotNull null
        val protos = if (entity.prototypesBlob.isNotEmpty()) {
            FaceClusteringEngine.decodePrototypes(entity.prototypesBlob)
        } else emptyList()
        FaceClusteringEngine.ClusterCandidate(
            personId = s.personId,
            centroid = centroid,
            sampleCount = s.photoCount,
            isNamed = s.isNamed,
            photoIds = s.photoIds,
            memoryId = entity.memoryId,
            entityKind = entity.entityKind,
            prototypes = protos,
            embeddingModelVersion = entity.embeddingModelVersion
        )
    }
    val rankedPairs = FaceClusteringEngine.rankReassignTargetsForFaces(
        faceEmbeddings = embeddings,
        targetEntityKind = current.entityKind,
        otherClusters = clusterCandidates,
        alreadyInPhotoIds = alreadyInPhotoIds
    )
    val isPetV2 = current.isPet && embeddings.any { PetRecognitionEngine.isPetV2Embedding(it.size) }
    val likelyThreshold = when {
        !current.isPet -> 0.36f
        isPetV2 -> 0.34f
        else -> 0.50f
    }
    val rankedIds = HashSet<String>(rankedPairs.size * 2)
    val out = ArrayList<ReassignCandidateUi>(sameKindOthers.size)
    for ((pid, sim) in rankedPairs) {
        val summary = otherById[pid] ?: continue
        rankedIds.add(pid)
        val pct = (sim * 100f).toInt().coerceIn(0, 99)
        val inPhoto = pid in alreadyInPhotoIds
        out.add(
            ReassignCandidateUi(
                person = summary,
                similarity = sim,
                similarityPercent = pct,
                isLikelyMatch = !inPhoto && sim >= likelyThreshold,
                alreadyInPhoto = inPhoto
            )
        )
    }
    for (extra in sameKindOthers) {
        if (extra.personId in rankedIds) continue
        out.add(
            ReassignCandidateUi(
                person = extra,
                similarity = 0f,
                similarityPercent = 0,
                isLikelyMatch = false,
                alreadyInPhoto = extra.personId in alreadyInPhotoIds
            )
        )
    }
    return out
}

/**
 * Pure-Kotlin queue stabilizer for interactive People & Pets review prompts
 * (`MergeSuggestionCard`, `PossibleMatchesReviewSheet`, `UncertainFacesReviewSheet`):
 *  - Filters out any already-handled (accepted/dismissed) item or any item touching an in-flight
 *    database mutation so a tapped pair/face NEVER flashes back while Room commits.
 *  - Pins [pinnedKey] at index 0 and preserves previously shown order for remaining items,
 *    appending newly discovered items ONLY at the back so background AI scans NEVER swap the card
 *    out from under the user's finger milliseconds before they tap Yes / Combine.
 */
internal object PeopleReviewQueueStabilizer {
    data class MergeQueueState<T>(
        val orderKeys: List<String> = emptyList(),
        val pinnedKey: String? = null,
        val pinnedItem: T? = null,
        val items: List<T> = emptyList()
    )

    /**
     * Pure, monotonic append-only queue state machine for Combine-People suggestions:
     *  - Keeps the currently displayed head card ([previous.pinnedItem]) locked at index 0 until the
     *    user handles it, one of its people enters an in-flight merge, or it becomes invalid.
     *  - Preserves exact ordering of all previously queued items (even while an item is temporarily
     *    hidden during an in-flight merge touching one of its people) so cards NEVER shuffle or jump.
     *  - Appends newly discovered suggestions strictly at the END of the queue.
     *  - Filters duplicates by BOTH primary key (`personId` pair) AND optional secondary key (`memoryId` pair).
     */
    fun <T> advanceMergeQueue(
        previous: MergeQueueState<T>,
        fresh: List<T>,
        handledKeys: Set<String>,
        keyOf: (T) -> String,
        secondaryKeyOf: (T) -> String? = { null },
        isBlocked: (T) -> Boolean = { false },
        refreshRetainedHead: ((T) -> T?)? = null
    ): MergeQueueState<T> {
        fun isHandled(item: T): Boolean {
            if (keyOf(item) in handledKeys) return true
            val sec = secondaryKeyOf(item)
            return sec != null && sec in handledKeys
        }

        val freshByKey = LinkedHashMap<String, T>(fresh.size * 2)
        val seenSecondary = HashSet<String>(fresh.size * 2)
        for (item in fresh) {
            if (isHandled(item)) continue
            val k = keyOf(item)
            val sec = secondaryKeyOf(item)
            if (sec != null && sec in seenSecondary) continue
            if (freshByKey.putIfAbsent(k, item) == null && sec != null) {
                seenSecondary.add(sec)
            }
        }

        // Resolve retained head card: keep it rock-solid at slot 0 if still valid, unhandled & unblocked
        val prevHead = previous.pinnedItem
        val prevHeadKey = previous.pinnedKey
        val retainedHead: T? = if (prevHead != null && prevHeadKey != null && prevHeadKey !in handledKeys) {
            val freshHead = freshByKey[prevHeadKey]
            val candidate = freshHead ?: refreshRetainedHead?.invoke(prevHead)
            if (candidate != null && !isHandled(candidate) && !isBlocked(candidate)) candidate else null
        } else null

        val nextOrderKeys = ArrayList<String>(previous.orderKeys.size + freshByKey.size)
        val nextOrderKeySet = HashSet<String>((previous.orderKeys.size + freshByKey.size) * 2)
        val visibleItems = ArrayList<T>(freshByKey.size + 1)
        val emittedKeys = HashSet<String>((freshByKey.size + 1) * 2)
        val emittedSecondary = HashSet<String>((freshByKey.size + 1) * 2)

        fun emitVisible(item: T) {
            val k = keyOf(item)
            val sec = secondaryKeyOf(item)
            if (sec != null && sec in emittedSecondary) return
            if (emittedKeys.add(k)) {
                if (sec != null) emittedSecondary.add(sec)
                visibleItems.add(item)
            }
        }

        if (retainedHead != null) {
            val hk = keyOf(retainedHead)
            if (nextOrderKeySet.add(hk)) nextOrderKeys.add(hk)
            emitVisible(retainedHead)
        }

        // Preserve existing queue order strictly (keeping temporarily blocked keys in place)
        for (prevKey in previous.orderKeys) {
            if (prevKey in handledKeys) continue
            val freshItem = freshByKey[prevKey] ?: continue
            if (nextOrderKeySet.add(prevKey)) nextOrderKeys.add(prevKey)
            if (!isBlocked(freshItem)) {
                emitVisible(freshItem)
            }
        }

        // Append newly discovered items strictly at the END of the queue
        for ((k, item) in freshByKey) {
            if (k in nextOrderKeySet) continue
            if (nextOrderKeySet.add(k)) nextOrderKeys.add(k)
            if (!isBlocked(item)) {
                emitVisible(item)
            }
        }

        val nextHead = visibleItems.firstOrNull()
        return MergeQueueState(
            orderKeys = nextOrderKeys,
            pinnedKey = nextHead?.let(keyOf),
            pinnedItem = nextHead,
            items = visibleItems
        )
    }

    enum class ReviewCardKind { MERGE_SUGGESTION, POSSIBLE_MATCH }

    fun <T> filterPossiblePrompts(
        prompts: List<T>,
        handledKeys: Set<String>,
        inFlightPersonIds: Set<String>,
        mergePairKeys: Set<String>,
        targetPersonIdOf: (T) -> String,
        faceIdOf: (T) -> String,
        itemIdOf: (T) -> String,
        sourcePersonIdOf: (T) -> String
    ): List<T> {
        if (prompts.isEmpty()) return emptyList()
        val out = ArrayList<T>(prompts.size)
        val seenFaceIds = HashSet<String>(prompts.size * 2)
        val seenTargetPhotos = HashSet<String>(prompts.size * 2)
        val seenTargetSources = HashSet<String>(prompts.size * 2)
        for (prompt in prompts) {
            val targetId = targetPersonIdOf(prompt)
            val faceId = faceIdOf(prompt)
            val itemId = itemIdOf(prompt)
            val sourceId = sourcePersonIdOf(prompt)
            val promptKey = "${targetId}_${faceId}"
            if (promptKey in handledKeys ||
                "face_${faceId}" in handledKeys ||
                "photo_${targetId}_${itemId}" in handledKeys
            ) {
                continue
            }
            if (targetId in inFlightPersonIds || (sourceId.isNotBlank() && sourceId in inFlightPersonIds)) {
                continue
            }
            if (sourceId.isNotBlank() &&
                FaceClusteringEngine.canonicalPairKey(targetId, sourceId) in mergePairKeys
            ) {
                continue
            }
            if (!seenFaceIds.add(faceId)) continue
            if (!seenTargetPhotos.add("${targetId}_${itemId}")) continue
            if (sourceId.isNotBlank() && !seenTargetSources.add("${targetId}_${sourceId}")) continue
            out.add(prompt)
        }
        return out
    }

    fun selectActiveReviewCardKind(
        hasMergeSuggestion: Boolean,
        hasPossiblePrompt: Boolean,
        stickyPossibleSession: Boolean
    ): ReviewCardKind? = when {
        !hasMergeSuggestion && !hasPossiblePrompt -> null
        stickyPossibleSession && hasPossiblePrompt -> ReviewCardKind.POSSIBLE_MATCH
        hasMergeSuggestion -> ReviewCardKind.MERGE_SUGGESTION
        else -> ReviewCardKind.POSSIBLE_MATCH
    }

    fun <T> stabilizeQueue(
        fresh: List<T>,
        previousOrderKeys: List<String>,
        pinnedKey: String?,
        handledKeys: Set<String>,
        keyOf: (T) -> String,
        isBlocked: (T) -> Boolean = { false }
    ): List<T> {
        if (fresh.isEmpty()) return emptyList()
        val freshByKey = LinkedHashMap<String, T>(fresh.size * 2)
        for (item in fresh) {
            val k = keyOf(item)
            if (k in handledKeys || isBlocked(item)) continue
            freshByKey.putIfAbsent(k, item)
        }
        if (freshByKey.isEmpty()) return emptyList()

        val out = ArrayList<T>(freshByKey.size)
        val emitted = HashSet<String>(freshByKey.size * 2)
        if (pinnedKey != null && pinnedKey in freshByKey) {
            freshByKey[pinnedKey]?.let {
                out.add(it)
                emitted.add(pinnedKey)
            }
        }
        for (prevKey in previousOrderKeys) {
            if (prevKey !in emitted && prevKey in freshByKey) {
                freshByKey[prevKey]?.let {
                    out.add(it)
                    emitted.add(prevKey)
                }
            }
        }
        for ((k, item) in freshByKey) {
            if (emitted.add(k)) {
                out.add(item)
            }
        }
        return out
    }
}

@Immutable
sealed interface PeopleReviewDeckItem {
    val deckKey: String
    val isPet: Boolean
    val similarity: Float

    @Immutable
    data class Merge(
        val suggestion: PersonMergeSuggestionUi
    ) : PeopleReviewDeckItem {
        override val deckKey: String =
            "merge_${FaceClusteringEngine.canonicalPairKey(suggestion.target.personId, suggestion.source.personId)}"
        override val isPet: Boolean get() = suggestion.target.isPet
        override val similarity: Float get() = suggestion.similarity
    }

    @Immutable
    data class PossibleMatch(
        val prompt: TeachAiReviewItemUi.PossibleMatch
    ) : PeopleReviewDeckItem {
        override val deckKey: String = "possible_${prompt.id}"
        override val isPet: Boolean get() = prompt.targetPerson.isPet
        override val similarity: Float get() = prompt.similarity
    }
}

internal data class FrozenReviewDeckState<T>(
    val activeItems: List<T> = emptyList(),
    val batchCompleted: Boolean = false,
    val pendingAvailableCount: Int = 0
)

/**
 * Pure-Kotlin frozen review deck state machine for interactive People & Pets review cards.
 * Guarantees that once a batch of cards is shown (`N left`):
 *  - Background scans & async cluster emissions NEVER reorder, shrink, expand, or swap cards
 *    currently displayed in [FrozenReviewDeckState.activeItems]; newly arrived items accumulate
 *    strictly in [FrozenReviewDeckState.pendingAvailableCount].
 *  - Tapping a card advances monotonically (`N left -> (N - 1) left -> ... -> 0`) while
 *    synchronously pruning/remapping any remaining unshown card directly invalidated by that tap.
 *  - Reaching `0` holds [FrozenReviewDeckState.batchCompleted] = `true` so new cards never snap
 *    unexpectedly into slot 0 until the user taps the `"X more suggestions ready"` pill or leaves.
 */
internal object PeopleReviewDeckEngine {
    fun <T> onLiveCandidatesUpdated(
        state: FrozenReviewDeckState<T>,
        liveCandidates: List<T>,
        isInvalidated: (T) -> Boolean = { false },
        keyOf: (T) -> String
    ): FrozenReviewDeckState<T> {
        if (state.activeItems.isNotEmpty()) {
            val liveByKey = liveCandidates.associateBy(keyOf)
            var removedAny = false
            val surviving = ArrayList<T>(state.activeItems.size)
            for (item in state.activeItems) {
                if (isInvalidated(item)) {
                    removedAny = true
                } else {
                    surviving.add(liveByKey[keyOf(item)] ?: item)
                }
            }
            if (removedAny && surviving.isEmpty()) {
                return if (liveCandidates.isEmpty()) {
                    FrozenReviewDeckState()
                } else {
                    FrozenReviewDeckState(
                        activeItems = liveCandidates,
                        batchCompleted = false,
                        pendingAvailableCount = 0
                    )
                }
            }
            val effectiveActive = if (removedAny) surviving else state.activeItems
            val activeKeys = effectiveActive.mapTo(HashSet(effectiveActive.size * 2), keyOf)
            val newPendingCount = liveCandidates.count { keyOf(it) !in activeKeys }
            return state.copy(
                activeItems = effectiveActive,
                pendingAvailableCount = newPendingCount
            )
        }
        if (state.batchCompleted) {
            return state.copy(pendingAvailableCount = liveCandidates.size)
        }
        return if (liveCandidates.isEmpty()) {
            FrozenReviewDeckState()
        } else {
            FrozenReviewDeckState(
                activeItems = liveCandidates,
                batchCompleted = false,
                pendingAvailableCount = 0
            )
        }
    }

    /**
     * Reconciles a previously frozen deck when returning to `PeopleScreen` after review/audit
     * mutations occurred inside `PersonDetailScreen`: prunes any stale or already-audited card
     * while refreshing surviving cards with the latest cluster photo counts and names.
     */
    fun <T> reconcileOnReenter(
        state: FrozenReviewDeckState<T>,
        liveCandidates: List<T>,
        keyOf: (T) -> String,
        isInvalidated: (T) -> Boolean = { false }
    ): FrozenReviewDeckState<T> {
        if (state.activeItems.isEmpty()) {
            return if (state.batchCompleted) {
                state.copy(pendingAvailableCount = liveCandidates.size)
            } else if (liveCandidates.isEmpty()) {
                FrozenReviewDeckState()
            } else {
                FrozenReviewDeckState(
                    activeItems = liveCandidates,
                    batchCompleted = false,
                    pendingAvailableCount = 0
                )
            }
        }
        val liveByKey = liveCandidates.associateBy(keyOf)
        val surviving = state.activeItems.mapNotNull { item ->
            if (isInvalidated(item)) null else liveByKey[keyOf(item)]
        }
        if (surviving.isEmpty()) {
            return if (liveCandidates.isEmpty()) {
                FrozenReviewDeckState()
            } else {
                FrozenReviewDeckState(
                    activeItems = liveCandidates,
                    batchCompleted = false,
                    pendingAvailableCount = 0
                )
            }
        }
        val survivingKeys = surviving.mapTo(HashSet(surviving.size * 2), keyOf)
        val newPendingCount = liveCandidates.count { keyOf(it) !in survivingKeys }
        return state.copy(
            activeItems = surviving,
            pendingAvailableCount = newPendingCount
        )
    }

    fun <T> onTapAdvance(
        state: FrozenReviewDeckState<T>,
        actedKey: String,
        keyOf: (T) -> String,
        transformRemaining: (List<T>) -> List<T> = { it }
    ): FrozenReviewDeckState<T> {
        val unacted = state.activeItems.filterNot { keyOf(it) == actedKey }
        val remaining = transformRemaining(unacted)
        return if (remaining.isEmpty()) {
            FrozenReviewDeckState(
                activeItems = emptyList(),
                batchCompleted = true,
                pendingAvailableCount = state.pendingAvailableCount
            )
        } else {
            state.copy(activeItems = remaining)
        }
    }

    fun <T> onReviewPendingBatch(liveCandidates: List<T>): FrozenReviewDeckState<T> =
        FrozenReviewDeckState(
            activeItems = liveCandidates,
            batchCompleted = false,
            pendingAvailableCount = 0
        )

    fun <T> onResetSession(): FrozenReviewDeckState<T> = FrozenReviewDeckState()

    fun pruneAfterMergeAccepted(
        remaining: List<PeopleReviewDeckItem>,
        accepted: PersonMergeSuggestionUi,
        verifiedCollageIds: Set<String> = emptySet()
    ): List<PeopleReviewDeckItem> {
        if (remaining.isEmpty()) return emptyList()
        val targetId = accepted.target.personId
        val sourceId = accepted.source.personId
        val acceptedPairKey = FaceClusteringEngine.canonicalPairKey(targetId, sourceId)
        val acceptedMemKey = accepted.memoryPairKey
        val combinedPhotoIds = accepted.target.photoIds + accepted.source.photoIds
        val updatedTarget = accepted.target.copy(
            photoIds = combinedPhotoIds,
            photoCount = combinedPhotoIds.size,
            name = accepted.target.name.ifBlank { accepted.source.name },
            isFavorite = accepted.target.isFavorite || accepted.source.isFavorite
        )

        val seenMergePairs = HashSet<String>(remaining.size * 2)
        val seenMergeMemKeys = HashSet<String>(remaining.size * 2)

        val seenFaceIds = HashSet<String>(remaining.size * 2)
        val seenTargetPhotos = HashSet<String>(remaining.size * 2)
        val seenTargetSources = HashSet<String>(remaining.size * 2)
        val remappedByIndex = HashMap<Int, PeopleReviewDeckItem.Merge>(remaining.size)
        for ((idx, item) in remaining.withIndex()) {
            if (item !is PeopleReviewDeckItem.Merge) continue
            val s = item.suggestion
            val origPk = FaceClusteringEngine.canonicalPairKey(s.target.personId, s.source.personId)
            if (origPk == acceptedPairKey || (acceptedMemKey != null && s.memoryPairKey == acceptedMemKey)) {
                continue
            }
            val touchesSource = s.target.personId == sourceId || s.source.personId == sourceId
            val touchesTarget = s.target.personId == targetId || s.source.personId == targetId
            val remappedSuggestion: PersonMergeSuggestionUi = when {
                touchesSource -> {
                    val other = if (s.target.personId == sourceId) s.source else s.target
                    if (other.personId == targetId) continue
                    if (updatedTarget.isNamed && other.isNamed) continue
                    if (other.photoIds.any { it !in verifiedCollageIds && it in combinedPhotoIds }) continue
                    val (newT, newS) = PeopleViewModel.orderMergeSuggestionPair(updatedTarget, other)
                    s.copy(target = newT, source = newS, memoryPairKey = null)
                }
                touchesTarget -> {
                    val other = if (s.target.personId == targetId) s.source else s.target
                    if (other.photoIds.any { it !in verifiedCollageIds && it in combinedPhotoIds }) continue
                    val (newT, newS) = PeopleViewModel.orderMergeSuggestionPair(updatedTarget, other)
                    s.copy(target = newT, source = newS)
                }
                else -> s
            }
            val newPk = FaceClusteringEngine.canonicalPairKey(
                remappedSuggestion.target.personId,
                remappedSuggestion.source.personId
            )
            if (!seenMergePairs.add(newPk)) continue
            val memKey = remappedSuggestion.memoryPairKey
            if (memKey != null && !seenMergeMemKeys.add(memKey)) continue
            remappedByIndex[idx] = PeopleReviewDeckItem.Merge(remappedSuggestion)
        }

        val out = ArrayList<PeopleReviewDeckItem>(remaining.size)
        for ((idx, item) in remaining.withIndex()) {
            when (item) {
                is PeopleReviewDeckItem.Merge -> remappedByIndex[idx]?.let(out::add)
                is PeopleReviewDeckItem.PossibleMatch -> {
                    val p = item.prompt
                    if (p.sourcePersonId == sourceId) continue
                    val nextPrompt = when (p.targetPerson.personId) {
                        targetId -> {
                            if (p.item.id in combinedPhotoIds) continue
                            p.copy(targetPerson = updatedTarget)
                        }
                        sourceId -> {
                            if (p.sourcePersonId == targetId || p.item.id in combinedPhotoIds) continue
                            p.copy(id = "${targetId}_${p.faceId}", targetPerson = updatedTarget)
                        }
                        else -> p
                    }
                    if (nextPrompt.sourcePersonId.isNotBlank() &&
                        FaceClusteringEngine.canonicalPairKey(
                            nextPrompt.targetPerson.personId,
                            nextPrompt.sourcePersonId
                        ) in seenMergePairs
                    ) {
                        continue
                    }
                    if (!seenFaceIds.add(nextPrompt.faceId)) continue
                    if (!seenTargetPhotos.add("${nextPrompt.targetPerson.personId}_${nextPrompt.item.id}")) continue
                    if (nextPrompt.sourcePersonId.isNotBlank() &&
                        !seenTargetSources.add("${nextPrompt.targetPerson.personId}_${nextPrompt.sourcePersonId}")
                    ) {
                        continue
                    }
                    out.add(PeopleReviewDeckItem.PossibleMatch(nextPrompt))
                }
            }
        }
        return out
    }

    fun pruneAfterMergeDismissed(
        remaining: List<PeopleReviewDeckItem>,
        dismissed: PersonMergeSuggestionUi
    ): List<PeopleReviewDeckItem> {
        if (remaining.isEmpty()) return emptyList()
        val dismissedPairKey = FaceClusteringEngine.canonicalPairKey(
            dismissed.target.personId,
            dismissed.source.personId
        )
        val dismissedMemKey = dismissed.memoryPairKey
        return remaining.filterNot { item ->
            when (item) {
                is PeopleReviewDeckItem.Merge -> {
                    val pk = FaceClusteringEngine.canonicalPairKey(
                        item.suggestion.target.personId,
                        item.suggestion.source.personId
                    )
                    pk == dismissedPairKey ||
                        (dismissedMemKey != null && item.suggestion.memoryPairKey == dismissedMemKey)
                }
                is PeopleReviewDeckItem.PossibleMatch -> {
                    val p = item.prompt
                    p.sourcePersonId.isNotBlank() &&
                        FaceClusteringEngine.canonicalPairKey(p.targetPerson.personId, p.sourcePersonId) == dismissedPairKey
                }
            }
        }
    }

    fun pruneAfterPossibleConfirmed(
        remaining: List<PeopleReviewDeckItem>,
        confirmed: TeachAiReviewItemUi.PossibleMatch
    ): List<PeopleReviewDeckItem> {
        if (remaining.isEmpty()) return emptyList()
        val targetId = confirmed.targetPerson.personId
        val sourceId = confirmed.sourcePersonId
        val pairKey = sourceId.takeIf { it.isNotBlank() }?.let {
            FaceClusteringEngine.canonicalPairKey(targetId, it)
        }
        return remaining.filterNot { item ->
            when (item) {
                is PeopleReviewDeckItem.Merge -> {
                    pairKey != null &&
                        FaceClusteringEngine.canonicalPairKey(
                            item.suggestion.target.personId,
                            item.suggestion.source.personId
                        ) == pairKey
                }
                is PeopleReviewDeckItem.PossibleMatch -> {
                    val p = item.prompt
                    p.faceId == confirmed.faceId ||
                        (p.targetPerson.personId == targetId && p.item.id == confirmed.item.id) ||
                        (sourceId.isNotBlank() && p.targetPerson.personId == targetId && p.sourcePersonId == sourceId)
                }
            }
        }
    }

    fun pruneAfterPossibleRejected(
        remaining: List<PeopleReviewDeckItem>,
        rejected: TeachAiReviewItemUi.PossibleMatch
    ): List<PeopleReviewDeckItem> = remaining.filterNot { item ->
        item is PeopleReviewDeckItem.PossibleMatch && item.prompt.id == rejected.id
    }
}

@Immutable
sealed interface PersonReviewItem {
    val key: String

    @Immutable
    data class Merge(val suggestion: PersonMergeSuggestionUi) : PersonReviewItem {
        override val key: String =
            "merge_${FaceClusteringEngine.canonicalPairKey(suggestion.target.personId, suggestion.source.personId)}"
    }

    @Immutable
    data class Possible(val match: PossibleFaceMatchUi) : PersonReviewItem {
        override val key: String = "possible_${match.faceId}"
    }

    @Immutable
    data class Uncertain(val match: UncertainFaceMatchUi) : PersonReviewItem {
        override val key: String = "uncertain_${match.faceId}"
    }
}

@Immutable
data class PersonReviewBannerSummary(
    val title: String,
    val subtitle: String,
    val actionLabel: String,
    val previewCropPaths: List<String?>
)

/**
 * Pure-Kotlin queue builder & session helpers unifying Merge Suggestions, Possible Matches, and
 * Uncertain Auto-Grouped Photos into a single continuous back-to-back review flow (both inside
 * `PersonDetailScreen` and across all people on `PeopleScreen`).
 */
internal object PersonReviewQueueMath {
    const val MAX_FOLLOW_UP_ROUNDS = 3

    fun buildUnifiedQueue(
        merges: List<PersonMergeSuggestionUi>,
        possibleMatches: List<PossibleFaceMatchUi>,
        uncertainFaces: List<UncertainFaceMatchUi>,
        includeMerges: Boolean = true,
        possibleDismissed: Boolean = false,
        uncertainDismissed: Boolean = false
    ): List<PersonReviewItem> {
        val activeMerges = if (includeMerges) merges else emptyList()
        val mergeSourceIds = activeMerges.mapTo(HashSet(activeMerges.size * 2)) { it.source.personId }
        val activePossible = if (possibleDismissed) {
            emptyList()
        } else {
            possibleMatches.filterNot { it.sourcePersonId.isNotBlank() && it.sourcePersonId in mergeSourceIds }
        }
        val activeUncertain = if (uncertainDismissed) emptyList() else uncertainFaces
        val out = ArrayList<PersonReviewItem>(activeMerges.size + activePossible.size + activeUncertain.size)
        for (m in activeMerges) out.add(PersonReviewItem.Merge(m))
        for (p in activePossible) out.add(PersonReviewItem.Possible(p))
        for (u in activeUncertain) out.add(PersonReviewItem.Uncertain(u))
        return out
    }

    fun formatBannerSummary(
        personName: String,
        isPet: Boolean,
        merges: List<PersonMergeSuggestionUi>,
        possibleMatches: List<PossibleFaceMatchUi>,
        uncertainFaces: List<UncertainFaceMatchUi>
    ): PersonReviewBannerSummary {
        val total = merges.size + possibleMatches.size + uncertainFaces.size
        val kindCount = (if (merges.isNotEmpty()) 1 else 0) +
            (if (possibleMatches.isNotEmpty()) 1 else 0) +
            (if (uncertainFaces.isNotEmpty()) 1 else 0)
        val previews = buildList {
            for (m in merges) {
                if (size >= 3) break
                add(m.source.coverCropPath)
            }
            for (p in possibleMatches) {
                if (size >= 3) break
                add(p.cropPath)
            }
            for (u in uncertainFaces) {
                if (size >= 3) break
                add(u.cropPath)
            }
        }
        return when {
            kindCount > 1 -> {
                val parts = buildList {
                    if (merges.isNotEmpty()) {
                        val noun = if (isPet) "same pet" else "same person"
                        add("${merges.size} $noun")
                    }
                    if (possibleMatches.isNotEmpty()) {
                        add("${possibleMatches.size} possible match${if (possibleMatches.size == 1) "" else "es"}")
                    }
                    if (uncertainFaces.isNotEmpty()) {
                        add("${uncertainFaces.size} to check")
                    }
                }
                PersonReviewBannerSummary(
                    title = "$total items to review for $personName",
                    subtitle = parts.joinToString(" · "),
                    actionLabel = "Review",
                    previewCropPaths = previews
                )
            }
            possibleMatches.isNotEmpty() -> PersonReviewBannerSummary(
                title = if (possibleMatches.size == 1) {
                    "1 possible match for $personName"
                } else {
                    "${possibleMatches.size} possible matches for $personName"
                },
                subtitle = "Confirm or reject to make AI smarter",
                actionLabel = "Review",
                previewCropPaths = previews
            )
            uncertainFaces.isNotEmpty() -> PersonReviewBannerSummary(
                title = if (uncertainFaces.size == 1) {
                    "Check 1 auto-grouped photo"
                } else {
                    "Check ${uncertainFaces.size} auto-grouped photos"
                },
                subtitle = "Verify uncertain auto-matches in $personName",
                actionLabel = "Audit",
                previewCropPaths = previews
            )
            else -> PersonReviewBannerSummary(
                title = if (merges.size == 1) {
                    if (isPet) "1 possible same pet" else "1 possible same person"
                } else {
                    "${merges.size} possible matches for $personName"
                },
                subtitle = "Combine matching groups or mark different",
                actionLabel = "Review",
                previewCropPaths = previews
            )
        }
    }

    fun shouldRunInSheetFollowUp(
        remainingCount: Int,
        hadPositiveMutation: Boolean,
        followUpRound: Int,
        maxRounds: Int = MAX_FOLLOW_UP_ROUNDS
    ): Boolean = remainingCount == 0 && hadPositiveMutation && followUpRound < maxRounds

    fun buildGroupedLibraryReviewQueue(
        mergeSuggestions: List<PersonMergeSuggestionUi>,
        possiblePrompts: List<TeachAiReviewItemUi.PossibleMatch>,
        uncertainByPerson: Map<String, List<FaceClusteringEngine.UncertainFaceMatch>>,
        personsById: Map<String, PersonSummary>,
        mediaById: Map<String, MediaItem>,
        handledUncertainFaceIds: Set<String> = emptySet()
    ): List<TeachAiReviewItemUi> {
        val grouped = LinkedHashMap<String, MutableList<TeachAiReviewItemUi>>()
        val mergePairKeys = HashSet<String>(mergeSuggestions.size * 2)

        for (s in mergeSuggestions) {
            val pk = FaceClusteringEngine.canonicalPairKey(s.target.personId, s.source.personId)
            if (!mergePairKeys.add(pk)) continue
            grouped.getOrPut(s.target.personId) { ArrayList(4) }.add(
                TeachAiReviewItemUi.MergePair(id = "merge_$pk", suggestion = s)
            )
        }

        val seenPossibleFaces = HashSet<String>(possiblePrompts.size * 2)
        for (p in possiblePrompts) {
            if (p.sourcePersonId.isNotBlank() &&
                FaceClusteringEngine.canonicalPairKey(p.targetPerson.personId, p.sourcePersonId) in mergePairKeys
            ) {
                continue
            }
            if (!seenPossibleFaces.add(p.faceId)) continue
            grouped.getOrPut(p.targetPerson.personId) { ArrayList(4) }.add(p)
        }

        val seenUncertainFaces = HashSet<String>()
        for ((pid, matches) in uncertainByPerson) {
            val owner = personsById[pid] ?: continue
            if (owner.isHidden) continue
            for (u in matches) {
                if (u.faceId in handledUncertainFaceIds || !seenUncertainFaces.add(u.faceId)) continue
                val media = mediaById[u.itemId] ?: continue
                grouped.getOrPut(pid) { ArrayList(4) }.add(
                    TeachAiReviewItemUi.UncertainOutlier(
                        id = "unc_${pid}_${u.faceId}",
                        ownerPerson = owner,
                        faceId = u.faceId,
                        item = media,
                        cropPath = u.cropPath,
                        similarity = u.similarity,
                        bboxLeft = u.bboxLeft,
                        bboxTop = u.bboxTop,
                        bboxRight = u.bboxRight,
                        bboxBottom = u.bboxBottom
                    )
                )
            }
        }

        val orderedPersonIds = grouped.keys.sortedWith(
            compareByDescending<String> { personsById[it]?.isFavorite == true }
                .thenByDescending { personsById[it]?.isNamed == true }
                .thenByDescending { personsById[it]?.photoCount ?: 0 }
                .thenBy { it }
        )
        val out = ArrayList<TeachAiReviewItemUi>()
        for (pid in orderedPersonIds) {
            grouped[pid]?.let(out::addAll)
        }
        return out
    }

    fun pruneStaleUncertainAuditIds(
        uncertainAuditPersonIds: Set<String>,
        cachedUncertainByPerson: Map<String, List<FaceClusteringEngine.UncertainFaceMatch>>,
        handledUncertainFaceIds: Set<String> = emptySet()
    ): Set<String> {
        if (uncertainAuditPersonIds.isEmpty()) return emptySet()
        return uncertainAuditPersonIds.filterTo(LinkedHashSet(uncertainAuditPersonIds.size)) { pid ->
            val cached = cachedUncertainByPerson[pid]
            if (cached == null) {
                true
            } else {
                cached.any { it.faceId !in handledUncertainFaceIds }
            }
        }
    }

    fun pruneStalePossiblePrompts(
        prompts: List<TeachAiReviewItemUi.PossibleMatch>,
        cachedPossibleByPerson: Map<String, List<FaceClusteringEngine.PossibleFaceMatch>>
    ): List<TeachAiReviewItemUi.PossibleMatch> {
        if (prompts.isEmpty()) return emptyList()
        return prompts.filter { p ->
            val cached = cachedPossibleByPerson[p.targetPerson.personId]
            cached == null || cached.any { it.faceId == p.faceId }
        }
    }
}

@Immutable
data class PeopleUiState(
    val visiblePersons: List<PersonSummary> = emptyList(),
    val singlePhotoPersons: List<PersonSummary> = emptyList(),
    val hiddenPersons: List<PersonSummary> = emptyList(),
    val mergeSuggestions: List<PersonMergeSuggestionUi> = emptyList(),
    val possibleFacePrompts: List<TeachAiReviewItemUi.PossibleMatch> = emptyList(),
    val activeReviewDeck: List<PeopleReviewDeckItem> = emptyList(),
    val reviewBatchCompleted: Boolean = false,
    val pendingReviewCount: Int = 0,
    val teachAiQueue: List<TeachAiReviewItemUi> = emptyList(),
    val teachAiDismissed: Boolean = false,
    val unifiedLibraryReviewItems: List<TeachAiReviewItemUi> = emptyList(),
    val activeLibraryReviewSession: List<TeachAiReviewItemUi> = emptyList(),
    val isCheckingLibraryFollowUp: Boolean = false,
    val canCheckLibraryFollowUp: Boolean = false,
    val personIdsWithPendingReviews: Set<String> = emptySet(),
    val isUnmeteredWifi: Boolean = true,
    val showHiddenSection: Boolean = false,
    val showSinglePhotoSection: Boolean = false,
    val selectedPersonIds: Set<String> = emptySet(),
    val isSelectionMode: Boolean = false,
    val progress: SmartIndexProgress = SmartIndexProgress(),
    val snackbarMessage: String? = null
)

@OptIn(FlowPreview::class)
class PeopleViewModel(
    private val appContext: Context,
    private val repository: GalleryRepository,
    private val localMediaRepository: LocalMediaRepository,
    private val extrasRepository: GalleryExtrasRepository,
    private val smartRecognitionManager: SmartRecognitionManager,
    private val preferencesManager: PreferencesManager,
    private val networkMonitor: NetworkMonitor,
    private val cloudProfileSyncManager: CloudProfileSyncManager? = null
) : ViewModel() {

    private val showHiddenFlow = MutableStateFlow(false)
    private val showSinglePhotoFlow = MutableStateFlow(false)
    private val selectedIdsFlow = MutableStateFlow<Set<String>>(emptySet())
    private val selectionModeActiveFlow = MutableStateFlow(false)
    private val pendingMergedAwayIdsFlow = MutableStateFlow<Set<String>>(emptySet())
    private val snackbarFlow = MutableStateFlow<String?>(null)
    private val isPeopleScreenActiveFlow = MutableStateFlow(true)
    val scanProgress: StateFlow<SmartIndexProgress> = smartRecognitionManager.progress
    private val teachAiQueueFlow = MutableStateFlow<List<TeachAiReviewItemUi>>(emptyList())
    private val teachAiDismissedFlow = MutableStateFlow(false)
    private val teachAiRefreshTick = MutableStateFlow(0)
    private val possibleFacePromptsFlow = MutableStateFlow<List<TeachAiReviewItemUi.PossibleMatch>>(emptyList())
    private val uncertainAuditPersonIdsFlow = MutableStateFlow<Set<String>>(emptySet())
    private val handledPossiblePromptKeysFlow = MutableStateFlow<Set<String>>(emptySet())
    private val handledUncertainFaceIdsFlow = MutableStateFlow<Set<String>>(emptySet())
    private val possiblePromptsRefreshTick = MutableStateFlow(0)
    private val activeLibraryReviewSessionFlow = MutableStateFlow<List<TeachAiReviewItemUi>>(emptyList())
    private val isCheckingLibraryFollowUpFlow = MutableStateFlow(false)
    private val libraryReviewHadPositiveFlow = MutableStateFlow(false)
    private val libraryReviewFollowUpRoundFlow = MutableStateFlow(0)
    private val latestUnifiedLibraryReviewItemsRef =
        java.util.concurrent.atomic.AtomicReference<List<TeachAiReviewItemUi>>(emptyList())
    private val categoryFilterFlow = MutableStateFlow(0)
    private val deckSessionEpochFlow = MutableStateFlow(0)
    private val reviewDeckStateFlow = MutableStateFlow(FrozenReviewDeckState<PeopleReviewDeckItem>())
    private val latestLiveDeckCandidatesRef = java.util.concurrent.atomic.AtomicReference<List<PeopleReviewDeckItem>>(emptyList())
    private val latestPersonsByIdRef = java.util.concurrent.atomic.AtomicReference<Map<String, PersonSummary>>(emptyMap())
    @Volatile
    private var lastSeenAuditEpochOnPeopleScreen: Long = smartRecognitionManager.reviewAuditMutationFlow.value
    private val mergeQueueStateRef = java.util.concurrent.atomic.AtomicReference(
        PeopleReviewQueueStabilizer.MergeQueueState<PersonMergeSuggestionUi>()
    )

    private val visibleMediaByIdFlow: StateFlow<Map<String, MediaItem>> = combine(
        localMediaRepository.observeAllLocalMedia(),
        repository.searchMedia("", null, null, null),
        extrasRepository.excludedAlbumIdsFlow
    ) { local, drive, excluded ->
        val blocked = repository.expandBlockedFolderIds(excluded)
        val map = HashMap<String, MediaItem>(local.size + drive.size)
        for (item in local) if (!item.isRaw && item.parentId !in blocked) map[item.id] = item
        for (item in drive) if (!item.isRaw && item.parentId !in blocked) map[item.id] = item
        map
    }.flowOn(Dispatchers.Default).stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5_000L),
        initialValue = buildInstantVisibleMediaById()
    )

    private val visibleMediaIdsFlow = visibleMediaByIdFlow.map { it.keys }

    private val allPersonsWithHiddenFlow = smartRecognitionManager.observeVisiblePersons(
        visibleItemIdsFlow = visibleMediaIdsFlow,
        includeHidden = true,
        includeSinglePhotoPets = true
    )

    @Volatile
    private var latestVerifiedCollageIds: Set<String> = emptySet()

    @OptIn(ExperimentalCoroutinesApi::class, kotlinx.coroutines.FlowPreview::class)
    private val rawMergeSuggestionsFlow = isPeopleScreenActiveFlow.flatMapLatest { active ->
        if (!active) {
            emptyFlow<Triple<List<PersonMergeSuggestionUi>, Map<String, PersonSummary>, Set<String>>>()
        } else {
            combine(
                allPersonsWithHiddenFlow,
                smartRecognitionManager.allPersonsFlow,
                smartRecognitionManager.allActiveLightFacesFlow,
                smartRecognitionManager.rejectedMergePairsFlow,
                smartRecognitionManager.qwenSuppressedMergePairsFlow
            ) { summaries, rawEntities, allFaces, rejectedPairs, qwenSuppressedPairs ->
                listOf(summaries, rawEntities, allFaces, rejectedPairs, qwenSuppressedPairs)
            }.debounce(250L).map { raw ->
                @Suppress("UNCHECKED_CAST")
                val summaries = raw[0] as List<PersonSummary>
                @Suppress("UNCHECKED_CAST")
                val rawEntities = raw[1] as List<PersonClusterEntity>
                @Suppress("UNCHECKED_CAST")
                val allFaces = raw[2] as List<LightFaceRow>
                @Suppress("UNCHECKED_CAST")
                val rejectedPairs = raw[3] as Set<String>
                @Suppress("UNCHECKED_CAST")
                val qwenSuppressedPairs = raw[4] as Set<String>
                val nonHidden = summaries.filterNot { it.isHidden }
                if (nonHidden.size < 2) return@map Triple(emptyList(), emptyMap(), rejectedPairs)
                val effectiveBlockedPairs = if (qwenSuppressedPairs.isEmpty()) rejectedPairs else rejectedPairs + qwenSuppressedPairs
                val summaryById = nonHidden.associateBy { it.personId }
                val entityById = rawEntities.associateBy { it.personId }
                val companionsByPerson = SmartRecognitionManager.computeCompanionAdultCountsByPersonId(
                    persons = rawEntities,
                    faces = allFaces
                )
                val petIds = nonHidden.filter { it.isPet }.map { it.personId }
                val petHeadBanks = if (petIds.isNotEmpty()) {
                    smartRecognitionManager.loadPetHeadBanksByPersonId(petIds)
                } else {
                    emptyMap()
                }
                val verifiedCollageIds = smartRecognitionManager.loadVerifiedCollageItemIds()
                latestVerifiedCollageIds = verifiedCollageIds
                val cleanPhotoIdsByPerson = HashMap<String, HashSet<String>>(nonHidden.size)
                for (lf in allFaces) {
                    val pid = lf.personId ?: continue
                    if (lf.itemId in verifiedCollageIds || SmartRecognitionManager.isBodyOnlyFaceId(lf.faceId)) continue
                    cleanPhotoIdsByPerson.getOrPut(pid) { HashSet() }.add(lf.itemId)
                }
                val candidates = nonHidden.mapNotNull { s ->
                    val entity = entityById[s.personId] ?: return@mapNotNull null
                    val centroid = FaceClusteringEngine.decodeEmbedding(entity.centroidBlob)
                    if (centroid.isEmpty()) return@mapNotNull null
                    val protos = if (entity.prototypesBlob.isNotEmpty()) {
                        FaceClusteringEngine.decodePrototypes(entity.prototypesBlob)
                    } else {
                        emptyList()
                    }
                    val negatives = if (entity.negativePrototypesBlob.isNotEmpty()) {
                        FaceClusteringEngine.decodeNegativePrototypes(entity.negativePrototypesBlob)
                    } else {
                        emptyList()
                    }
                    val cleanPhotoIds = cleanPhotoIdsByPerson[s.personId]?.takeIf { it.isNotEmpty() }
                        ?: if (verifiedCollageIds.isEmpty()) s.photoIds else s.photoIds.filterNotTo(HashSet()) { it in verifiedCollageIds }
                    val petBank = petHeadBanks[s.personId]
                    FaceClusteringEngine.ClusterCandidate(
                        personId = s.personId,
                        centroid = centroid,
                        sampleCount = s.photoCount,
                        isNamed = s.isNamed,
                        photoIds = cleanPhotoIds,
                        memoryId = entity.memoryId,
                        entityKind = entity.entityKind,
                        ageBand = FaceClusteringEngine.FaceAgeBand.fromStorageKey(entity.ageBand),
                        minPhotoEpochMs = entity.minPhotoEpochMs,
                        maxPhotoEpochMs = entity.maxPhotoEpochMs,
                        prototypes = protos,
                        negativePrototypes = negatives,
                        companionAdultCounts = companionsByPerson[s.personId].orEmpty(),
                        petHeadCentroid = petBank?.first,
                        petHeadPrototypes = petBank?.second.orEmpty(),
                        embeddingModelVersion = entity.embeddingModelVersion
                    )
                }
                val preferredOrder = mergeQueueStateRef.get().orderKeys
                val pairFilter: (FaceClusteringEngine.ClusterCandidate, FaceClusteringEngine.ClusterCandidate, Float, FaceClusteringEngine.MergeSuggestionReason) -> Boolean =
                    filter@{ cA, cB, sim, reason ->
                        val rawTarget = summaryById[cA.personId] ?: return@filter false
                        val rawSource = summaryById[cB.personId] ?: return@filter false
                        val pairKey = FaceClusteringEngine.canonicalPairKey(rawTarget.personId, rawSource.personId)
                        if (pairKey in qwenSuppressedPairs) return@filter false
                        if (!rawTarget.isPet && !rawSource.isPet &&
                            !rawTarget.isNamed && !rawSource.isNamed &&
                            rawTarget.photoCount <= 1 && rawSource.photoCount <= 1 &&
                            rawTarget.ageBand == rawSource.ageBand &&
                            reason != FaceClusteringEngine.MergeSuggestionReason.AGE_PROGRESSION_BRIDGE
                        ) {
                            return@filter false
                        }
                        val targetDim = entityById[rawTarget.personId]?.centroidBlob?.size?.div(4) ?: 512
                        val pairModelVersion = minOf(
                            entityById[rawTarget.personId]?.embeddingModelVersion ?: 0,
                            entityById[rawSource.personId]?.embeddingModelVersion ?: 0
                        )
                        shouldSurfaceMergeSuggestion(rawTarget, rawSource, sim, targetDim, reason, pairModelVersion)
                    }
                val humanCandidates = candidates.filter { it.entityKind == PersonClusterEntity.KIND_HUMAN }
                val petCandidates = candidates.filter { it.entityKind != PersonClusterEntity.KIND_HUMAN }
                val humanSuggestions = if (humanCandidates.size >= 2) {
                    FaceClusteringEngine.findInteractiveMergeSuggestions(
                        clusters = humanCandidates,
                        rejectedPairs = effectiveBlockedPairs,
                        maxSuggestions = 24,
                        preferredPairKeys = preferredOrder,
                        pairFilter = pairFilter
                    )
                } else emptyList()
                val petSuggestions = if (petCandidates.size >= 2) {
                    FaceClusteringEngine.findInteractiveMergeSuggestions(
                        clusters = petCandidates,
                        rejectedPairs = effectiveBlockedPairs,
                        maxSuggestions = 16,
                        preferredPairKeys = preferredOrder,
                        pairFilter = pairFilter
                    )
                } else emptyList()
                val suggestions = (humanSuggestions + petSuggestions).mapNotNull { m ->
                    val rawTarget = summaryById[m.targetPersonId] ?: return@mapNotNull null
                    val rawSource = summaryById[m.sourcePersonId] ?: return@mapNotNull null
                    val (target, source) = orderMergeSuggestionPair(rawTarget, rawSource)
                    val memA = entityById[target.personId]?.memoryId?.takeIf { it.isNotBlank() }
                    val memB = entityById[source.personId]?.memoryId?.takeIf { it.isNotBlank() }
                    val memKey = if (memA != null && memB != null && memA != memB) {
                        FaceClusteringEngine.canonicalPairKey(memA, memB)
                    } else null
                    PersonMergeSuggestionUi(
                        target = target,
                        source = source,
                        similarity = m.similarity,
                        reason = m.reason,
                        memoryPairKey = memKey
                    )
                }.sortedWith(
                    compareByDescending<PersonMergeSuggestionUi> {
                        it.reason == FaceClusteringEngine.MergeSuggestionReason.AGE_PROGRESSION_BRIDGE ||
                            (!it.target.isPet && !it.source.isPet && it.target.ageBand != it.source.ageBand)
                    }.thenByDescending { minOf(it.target.photoCount, it.source.photoCount) >= 2 }
                        .thenByDescending { it.target.photoCount + it.source.photoCount }
                        .thenByDescending { it.similarity }
                )
                Triple(suggestions, summaryById, effectiveBlockedPairs)
            }
        }
    }.flowOn(Dispatchers.Default).shareIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5_000L),
        replay = 1
    )

    private val mergeSuggestionsFlow = combine(
        rawMergeSuggestionsFlow,
        smartRecognitionManager.handledMergePairKeysFlow,
        combine(
            smartRecognitionManager.inFlightMergePersonIdsFlow,
            smartRecognitionManager.inFlightConfirmPairKeysFlow
        ) { inFlightIds, inFlightConfirmPairs -> inFlightIds to inFlightConfirmPairs }
    ) { (fresh, summaryById, rejectedPairs), handledKeys, (inFlightIds, inFlightConfirmPairs) ->
        val allBlockedPairKeys = if (rejectedPairs.isEmpty()) handledKeys else handledKeys + rejectedPairs
        val updatedState = mergeQueueStateRef.updateAndGet { prev ->
            PeopleReviewQueueStabilizer.advanceMergeQueue(
                previous = prev,
                fresh = fresh,
                handledKeys = allBlockedPairKeys,
                keyOf = { FaceClusteringEngine.canonicalPairKey(it.target.personId, it.source.personId) },
                secondaryKeyOf = { it.memoryPairKey },
                isBlocked = {
                    val pk = FaceClusteringEngine.canonicalPairKey(it.target.personId, it.source.personId)
                    it.target.personId in inFlightIds || it.source.personId in inFlightIds || pk in inFlightConfirmPairs
                },
                refreshRetainedHead = { retained ->
                    val latestTarget = summaryById[retained.target.personId]
                    val latestSource = summaryById[retained.source.personId]
                    val verifiedCollageIds = latestVerifiedCollageIds
                    val sharesPhoto = latestTarget != null && latestSource != null &&
                        latestTarget.photoIds.isNotEmpty() &&
                        latestSource.photoIds.any { it !in verifiedCollageIds && it in latestTarget.photoIds }
                    if (latestTarget != null && latestSource != null &&
                        !latestTarget.isHidden && !latestSource.isHidden &&
                        !(latestTarget.isNamed && latestSource.isNamed) &&
                        !sharesPhoto
                    ) {
                        retained.copy(target = latestTarget, source = latestSource)
                    } else {
                        null
                    }
                }
            )
        }
        smartRecognitionManager.updateCachedMergeHints(
            updatedState.items.map { s ->
                SmartRecognitionManager.CachedMergeHint(
                    targetPersonId = s.target.personId,
                    sourcePersonId = s.source.personId,
                    similarity = s.similarity,
                    reason = s.reason,
                    memoryPairKey = s.memoryPairKey
                )
            }
        )
        updatedState.items
    }.flowOn(Dispatchers.Default).onStart {
        val blockedKeys = smartRecognitionManager.handledMergePairKeysFlow.value +
            smartRecognitionManager.rejectedMergePairsFlow.value
        val inFlightIds = smartRecognitionManager.inFlightMergePersonIdsFlow.value
        val inFlightConfirmPairs = smartRecognitionManager.inFlightConfirmPairKeysFlow.value
        val cached = mergeQueueStateRef.get().items.filterNot { item ->
            val primaryKey = FaceClusteringEngine.canonicalPairKey(item.target.personId, item.source.personId)
            primaryKey in blockedKeys ||
                (item.memoryPairKey != null && item.memoryPairKey in blockedKeys) ||
                item.target.personId in inFlightIds ||
                item.source.personId in inFlightIds ||
                primaryKey in inFlightConfirmPairs
        }
        emit(cached)
    }

    val uiState: StateFlow<PeopleUiState> = combine(
        combine(allPersonsWithHiddenFlow, mergeSuggestionsFlow, reviewDeckStateFlow) { persons, suggs, deckState ->
            Triple(persons, suggs, deckState)
        },
        combine(
            showHiddenFlow,
            showSinglePhotoFlow,
            networkMonitor.networkState.map { it.isUnmeteredWifi }
        ) { hidden, singlePhoto, wifi -> Triple(hidden, singlePhoto, wifi) },
        combine(
            selectedIdsFlow,
            selectionModeActiveFlow,
            pendingMergedAwayIdsFlow
        ) { ids, active, pendingMerged -> Triple(ids, active, pendingMerged) },
        combine(
            combine(
                teachAiQueueFlow,
                teachAiDismissedFlow,
                activeLibraryReviewSessionFlow,
                isCheckingLibraryFollowUpFlow,
                combine(libraryReviewHadPositiveFlow, libraryReviewFollowUpRoundFlow, categoryFilterFlow) { pos, rnd, cat ->
                    Triple(pos, rnd, cat)
                }
            ) { queue, dismissed, sessionItems, checkingFollowUp, (hadPos, round, cat) ->
                LibraryReviewUiSlice(queue, dismissed, sessionItems, checkingFollowUp, hadPos, round, cat)
            },
            combine(
                possibleFacePromptsFlow,
                handledPossiblePromptKeysFlow,
                smartRecognitionManager.handledPossiblePromptKeysFlow,
                smartRecognitionManager.inFlightMergePersonIdsFlow,
                combine(
                    uncertainAuditPersonIdsFlow,
                    handledUncertainFaceIdsFlow,
                    smartRecognitionManager.reviewAuditMutationFlow
                ) { uncIds, handledUnc, _ -> uncIds to handledUnc }
            ) { prompts, vmHandled, mgrHandled, inFlight, (uncertainIds, handledUnc) ->
                PromptsSyncSlice(prompts, vmHandled + mgrHandled, inFlight, uncertainIds, handledUnc)
            }
        ) { reviewSlice, promptsSlice -> reviewSlice to promptsSlice },
        combine(
            smartRecognitionManager.progress
                .map { p ->
                    SmartIndexProgress(
                        isIndexing = p.isIndexing,
                        isDownloadingModels = p.isDownloadingModels,
                        isPausedByUser = p.isPausedByUser,
                        remainingPhotos = if (p.remainingPhotos > 0) 1 else 0
                    )
                }
                .distinctUntilChanged(),
            snackbarFlow
        ) { progress, snackbar -> progress to snackbar }
    ) { (allPersons, suggestions, deckState), (showHidden, showSinglePhoto, isWifi), (selectedIds, modeActive, pendingMergedAway), (reviewSlice, promptsSlice), (progress, snackbar) ->
        val rawPossiblePrompts = promptsSlice.prompts
        val handledPromptKeys = promptsSlice.handledPromptKeys
        val inFlightPersonIds = promptsSlice.inFlightPersonIds
        val cachedPossibleSnapshot = smartRecognitionManager.getCachedPossibleMatchesSnapshot()
        val cachedUncertainSnapshot = smartRecognitionManager.getCachedUncertainFacesSnapshot()
        val uncertainAuditPersonIds = PersonReviewQueueMath.pruneStaleUncertainAuditIds(
            uncertainAuditPersonIds = promptsSlice.uncertainAuditPersonIds,
            cachedUncertainByPerson = cachedUncertainSnapshot,
            handledUncertainFaceIds = promptsSlice.handledUncertainFaceIds
        )
        val mergePairKeys = HashSet<String>(
            suggestions.size + smartRecognitionManager.rejectedMergePairsFlow.value.size +
                smartRecognitionManager.handledMergePairKeysFlow.value.size
        ).apply {
            for (s in suggestions) add(FaceClusteringEngine.canonicalPairKey(s.target.personId, s.source.personId))
            addAll(smartRecognitionManager.rejectedMergePairsFlow.value)
            addAll(smartRecognitionManager.handledMergePairKeysFlow.value)
        }
        val filteredPrompts = PersonReviewQueueMath.pruneStalePossiblePrompts(
            prompts = PeopleReviewQueueStabilizer.filterPossiblePrompts(
                prompts = rawPossiblePrompts,
                handledKeys = handledPromptKeys,
                inFlightPersonIds = inFlightPersonIds + pendingMergedAway,
                mergePairKeys = mergePairKeys,
                targetPersonIdOf = { it.targetPerson.personId },
                faceIdOf = { it.faceId },
                itemIdOf = { it.item.id },
                sourcePersonIdOf = { it.sourcePersonId }
            ),
            cachedPossibleByPerson = cachedPossibleSnapshot
        )
        val personIdsWithPendingReviews = computePersonIdsWithPendingReviews(
            mergeSuggestions = suggestions,
            possiblePrompts = filteredPrompts,
            uncertainAuditPersonIds = uncertainAuditPersonIds,
            pendingMergedAwayIds = pendingMergedAway
        )
        val livePersons = if (pendingMergedAway.isEmpty()) {
            allPersons
        } else {
            allPersons.filterNot { it.personId in pendingMergedAway }
        }
        val livePersonsById = livePersons.associateBy { it.personId }
        val filteredCategoryMerges = when (reviewSlice.categoryFilter) {
            1 -> suggestions.filterNot { it.target.isPet }
            2 -> suggestions.filter { it.target.isPet }
            else -> suggestions
        }
        val filteredCategoryPrompts = when (reviewSlice.categoryFilter) {
            1 -> filteredPrompts.filterNot { it.targetPerson.isPet }
            2 -> filteredPrompts.filter { it.targetPerson.isPet }
            else -> filteredPrompts
        }
        val filteredCategoryUncertain = cachedUncertainSnapshot.filterKeys { pid ->
            if (pid !in uncertainAuditPersonIds || pid in pendingMergedAway) {
                false
            } else {
                val p = livePersonsById[pid]
                p != null && !p.isHidden && when (reviewSlice.categoryFilter) {
                    1 -> !p.isPet
                    2 -> p.isPet
                    else -> true
                }
            }
        }
        val unifiedLibraryReview = PersonReviewQueueMath.buildGroupedLibraryReviewQueue(
            mergeSuggestions = filteredCategoryMerges,
            possiblePrompts = filteredCategoryPrompts,
            uncertainByPerson = filteredCategoryUncertain,
            personsById = livePersonsById,
            mediaById = visibleMediaByIdFlow.value,
            handledUncertainFaceIds = promptsSlice.handledUncertainFaceIds
        )
        latestUnifiedLibraryReviewItemsRef.set(unifiedLibraryReview)
        val nonHidden = livePersons.filterNot { it.isHidden }
        val visible = nonHidden.filter { isPrimaryVisibleGroup(it) }
        val singlePhotoList = nonHidden.filterNot { isPrimaryVisibleGroup(it) }
        val hidden = livePersons.filter { it.isHidden }
        val activeSectionIds = when {
            showHidden -> hidden
            showSinglePhoto -> singlePhotoList
            else -> visible
        }.mapTo(HashSet()) { it.personId }
        val cleanSelectedIds = if (selectedIds.isEmpty()) {
            emptySet()
        } else {
            selectedIds.filterTo(LinkedHashSet(selectedIds.size)) {
                it in activeSectionIds && it !in pendingMergedAway
            }
        }
        val canFollowUp = PersonReviewQueueMath.shouldRunInSheetFollowUp(
            remainingCount = 0,
            hadPositiveMutation = reviewSlice.hadPositiveMutation || smartRecognitionManager.hasPendingDeferredReviewSweeps(),
            followUpRound = reviewSlice.followUpRound
        )
        PeopleUiState(
            visiblePersons = visible,
            singlePhotoPersons = singlePhotoList,
            hiddenPersons = hidden,
            mergeSuggestions = suggestions,
            possibleFacePrompts = filteredPrompts.take(24),
            activeReviewDeck = deckState.activeItems,
            reviewBatchCompleted = deckState.batchCompleted,
            pendingReviewCount = deckState.pendingAvailableCount,
            teachAiQueue = reviewSlice.teachQueue,
            teachAiDismissed = reviewSlice.teachDismissed,
            unifiedLibraryReviewItems = unifiedLibraryReview,
            activeLibraryReviewSession = reviewSlice.sessionItems,
            isCheckingLibraryFollowUp = reviewSlice.isCheckingFollowUp,
            canCheckLibraryFollowUp = canFollowUp,
            personIdsWithPendingReviews = personIdsWithPendingReviews,
            isUnmeteredWifi = isWifi || !preferencesManager.latestPreferences.wifiOnlyHighRes,
            showHiddenSection = showHidden,
            showSinglePhotoSection = !showHidden && showSinglePhoto,
            selectedPersonIds = cleanSelectedIds,
            isSelectionMode = modeActive || cleanSelectedIds.isNotEmpty(),
            progress = progress,
            snackbarMessage = snackbar
        )
    }.flowOn(Dispatchers.Default).stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5_000L),
        initialValue = buildInstantInitialState()
    )

    private fun buildInstantVisibleMediaById(): Map<String, MediaItem> {
        val blocked = repository.expandBlockedFolderIds(
            extrasRepository.latestLockedAlbumIds + extrasRepository.latestHiddenAlbumIds
        )
        val local = localMediaRepository.getCachedAllMedia()
        val drive = repository.getCachedAllMedia()
        val map = HashMap<String, MediaItem>(local.size + drive.size)
        for (item in local) if (!item.isRaw && item.parentId !in blocked) map[item.id] = item
        for (item in drive) if (!item.isRaw && item.parentId !in blocked) map[item.id] = item
        return map
    }

    private fun buildInstantInitialState(): PeopleUiState {
        val visibleIds = visibleMediaByIdFlow.value.keys
        val allPersons = smartRecognitionManager.computeVisiblePersonsSync(
            visibleIds = visibleIds,
            includeHidden = true,
            includeSinglePhotoPets = true
        )
        val nonHidden = allPersons.filterNot { it.isHidden }
        return PeopleUiState(
            visiblePersons = nonHidden.filter { isPrimaryVisibleGroup(it) },
            singlePhotoPersons = nonHidden.filterNot { isPrimaryVisibleGroup(it) },
            hiddenPersons = allPersons.filter { it.isHidden },
            progress = smartRecognitionManager.progress.value
        )
    }

    init {
        viewModelScope.launch(Dispatchers.IO) {
            // Defer incremental AI scan briefly so the entrance transition & avatars paint at 120fps
            delay(800L)
            if (smartRecognitionManager.isScanPausedByUser) {
                smartRecognitionManager.refreshProgressSnapshot()
            } else {
                smartRecognitionManager.syncSmartIndex(
                    maxNewItemsPerRun = 140,
                    includeDrive = true,
                    respectWifiOnlyForDrive = true
                )
            }
        }
        @OptIn(ExperimentalCoroutinesApi::class)
        viewModelScope.launch(Dispatchers.Default) {
            delay(250L)
            var initialPossibleLoadDone = false
            var lastProcessedAuditEpoch = 0L
            isPeopleScreenActiveFlow
                .flatMapLatest { active ->
                    if (!active) {
                        emptyFlow()
                    } else {
                        combine(
                            allPersonsWithHiddenFlow,
                            visibleMediaByIdFlow,
                            smartRecognitionManager.progress.map { it.isIndexing }.distinctUntilChanged(),
                            combine(
                                possiblePromptsRefreshTick,
                                smartRecognitionManager.allPersonsFlow
                                    .map { list -> list.sumOf { it.updatedAtEpochMs } }
                                    .distinctUntilChanged(),
                                smartRecognitionManager.reviewAuditMutationFlow
                            ) { tick, updatedStamp, auditEpoch -> Triple(tick, updatedStamp, auditEpoch) }
                        ) { persons, mediaById, isIndexing, tickMeta ->
                            Tuple4Compat(persons, mediaById, isIndexing, tickMeta.first to tickMeta.third)
                        }
                    }
                }
                .debounce { (_, _, _, tickAndAudit) ->
                    val auditChanged = tickAndAudit.second != lastProcessedAuditEpoch
                    when {
                        !initialPossibleLoadDone -> 150L
                        auditChanged || tickAndAudit.first > 0 -> 100L
                        else -> 900L
                    }
                }
                .collectLatest { (persons, mediaById, isIndexing, tickAndAudit) ->
                    val (tick, auditEpoch) = tickAndAudit
                    val auditChanged = auditEpoch != lastProcessedAuditEpoch
                    if (mediaById.isEmpty() || persons.isEmpty()) {
                        possibleFacePromptsFlow.value = emptyList()
                        uncertainAuditPersonIdsFlow.value = emptySet()
                        lastProcessedAuditEpoch = auditEpoch
                        initialPossibleLoadDone = true
                        return@collectLatest
                    }
                    if (isIndexing && tick == 0 && !auditChanged && initialPossibleLoadDone) {
                        return@collectLatest
                    }
                    lastProcessedAuditEpoch = auditEpoch
                    // Run uncertain-face dot check and library possible-match scan sequentially
                    // so peak People heap is halved instead of allocating two giant DB scans at once!
                    val uncertainIds = runCatching {
                        smartRecognitionManager.getPersonIdsWithUncertainFaces(
                            summaries = persons,
                            visibleItemIds = mediaById.keys
                        )
                    }.getOrDefault(emptySet())
                    uncertainAuditPersonIdsFlow.value = uncertainIds
                    val raw = runCatching {
                        smartRecognitionManager.getLibraryPossibleMatchesForPrompts(
                            summaries = persons,
                            visibleItemIds = mediaById.keys,
                            maxTotal = 96
                        )
                    }.getOrDefault(emptyList())
                    val mapped = raw.mapNotNull { item ->
                        val media = mediaById[item.match.itemId] ?: return@mapNotNull null
                        TeachAiReviewItemUi.PossibleMatch(
                            id = "${item.targetPerson.personId}_${item.match.faceId}",
                            targetPerson = item.targetPerson,
                            faceId = item.match.faceId,
                            item = media,
                            cropPath = item.match.cropPath,
                            similarity = item.match.similarity,
                            bboxLeft = item.match.bboxLeft,
                            bboxTop = item.match.bboxTop,
                            bboxRight = item.match.bboxRight,
                            bboxBottom = item.match.bboxBottom,
                            sourcePersonId = item.match.sourcePersonId
                        )
                    }
                    possibleFacePromptsFlow.update { current ->
                        val allHandled = handledPossiblePromptKeysFlow.value +
                            smartRecognitionManager.handledPossiblePromptKeysFlow.value
                        PeopleReviewQueueStabilizer.stabilizeQueue(
                            fresh = mapped,
                            previousOrderKeys = current.map { it.id },
                            pinnedKey = current.firstOrNull()?.id,
                            handledKeys = allHandled,
                            keyOf = { it.id },
                            isBlocked = { p ->
                                "face_${p.faceId}" in allHandled ||
                                    "photo_${p.targetPerson.personId}_${p.item.id}" in allHandled
                            }
                        )
                    }
                    initialPossibleLoadDone = true
                }
        }
        viewModelScope.launch(Dispatchers.Default) {
            combine(
                mergeSuggestionsFlow,
                possibleFacePromptsFlow,
                allPersonsWithHiddenFlow,
                combine(
                    handledPossiblePromptKeysFlow,
                    smartRecognitionManager.handledPossiblePromptKeysFlow,
                    smartRecognitionManager.handledMergePairKeysFlow,
                    smartRecognitionManager.rejectedMergePairsFlow,
                    smartRecognitionManager.inFlightMergePersonIdsFlow
                ) { vmPos, mgrPos, handledMerges, rejectedMerges, inFlight ->
                    Tuple4Compat(vmPos + mgrPos, handledMerges + rejectedMerges, inFlight, Unit)
                },
                combine(categoryFilterFlow, deckSessionEpochFlow) { filter, _ -> filter }
            ) { merges, possible, allPersons, handledTuple, filter ->
                val personById = allPersons.associateBy { it.personId }
                latestPersonsByIdRef.set(personById)
                val handledPossibleKeys = handledTuple.a
                val blockedMergeKeys = handledTuple.b
                val inFlightIds = handledTuple.c
                val filteredMerges = when (filter) {
                    1 -> merges.filterNot { it.target.isPet }
                    2 -> merges.filter { it.target.isPet }
                    else -> merges
                }
                val filteredRawPossible = when (filter) {
                    1 -> possible.filterNot { it.targetPerson.isPet }
                    2 -> possible.filter { it.targetPerson.isPet }
                    else -> possible
                }
                val mergePairKeys = HashSet<String>(
                    filteredMerges.size + blockedMergeKeys.size
                ).apply {
                    for (s in filteredMerges) add(FaceClusteringEngine.canonicalPairKey(s.target.personId, s.source.personId))
                    addAll(blockedMergeKeys)
                }
                val dedupedPossible = PeopleReviewQueueStabilizer.filterPossiblePrompts(
                    prompts = filteredRawPossible,
                    handledKeys = handledPossibleKeys,
                    inFlightPersonIds = inFlightIds,
                    mergePairKeys = mergePairKeys,
                    targetPersonIdOf = { it.targetPerson.personId },
                    faceIdOf = { it.faceId },
                    itemIdOf = { it.item.id },
                    sourcePersonIdOf = { it.sourcePersonId }
                )
                // Surface ONLY cluster-to-cluster Merge / Age-Bridge cards on the main People tab
                // (no endless 200+ single-photo PossibleMatch chore queue). Per-person "Find more photos"
                // inside PersonDetailViewModel remains available whenever the user wants it.
                val live = filteredMerges.map { PeopleReviewDeckItem.Merge(it) }
                Tuple4Compat(live, personById, blockedMergeKeys, handledPossibleKeys to inFlightIds)
            }.collectLatest { (liveCandidates, personById, blockedMergeKeys, possibleAndInFlight) ->
                val (handledPossibleKeys, inFlightIds) = possibleAndInFlight
                latestLiveDeckCandidatesRef.set(liveCandidates)
                reviewDeckStateFlow.update { current ->
                    PeopleReviewDeckEngine.onLiveCandidatesUpdated(
                        state = current,
                        liveCandidates = liveCandidates,
                        keyOf = { it.deckKey },
                        isInvalidated = { item ->
                            isDeckItemInvalidated(
                                item = item,
                                personById = personById,
                                blockedMergeKeys = blockedMergeKeys,
                                handledPossibleKeys = handledPossibleKeys,
                                inFlightIds = inFlightIds
                            )
                        }
                    )
                }
            }
        }
    }

    private fun isDeckItemInvalidated(
        item: PeopleReviewDeckItem,
        personById: Map<String, PersonSummary>,
        blockedMergeKeys: Set<String>,
        handledPossibleKeys: Set<String>,
        inFlightIds: Set<String>
    ): Boolean = when (item) {
        is PeopleReviewDeckItem.Merge -> {
            val s = item.suggestion
            val pk = FaceClusteringEngine.canonicalPairKey(s.target.personId, s.source.personId)
            val memBlocked = s.memoryPairKey != null && s.memoryPairKey in blockedMergeKeys
            if (pk in blockedMergeKeys || memBlocked ||
                s.target.personId in inFlightIds || s.source.personId in inFlightIds
            ) {
                true
            } else if (personById.isNotEmpty()) {
                val liveT = personById[s.target.personId]
                val liveS = personById[s.source.personId]
                val verifiedCollageIds = latestVerifiedCollageIds
                liveT == null || liveS == null ||
                    liveT.isHidden || liveS.isHidden ||
                    (liveT.isNamed && liveS.isNamed) ||
                    liveT.photoIds.any { it !in verifiedCollageIds && it in liveS.photoIds }
            } else {
                false
            }
        }
        is PeopleReviewDeckItem.PossibleMatch -> {
            val p = item.prompt
            val tid = p.targetPerson.personId
            val key = "${tid}_${p.faceId}"
            if (key in handledPossibleKeys ||
                "face_${p.faceId}" in handledPossibleKeys ||
                "photo_${tid}_${p.item.id}" in handledPossibleKeys ||
                tid in inFlightIds ||
                (p.sourcePersonId.isNotBlank() && p.sourcePersonId in inFlightIds)
            ) {
                true
            } else if (personById.isNotEmpty()) {
                val liveT = personById[tid]
                liveT == null || liveT.isHidden || p.item.id in liveT.photoIds ||
                    (p.sourcePersonId.isNotBlank() && p.sourcePersonId !in personById)
            } else {
                false
            }
        }
    }

    private fun resetReviewDeckSession() {
        reviewDeckStateFlow.value = PeopleReviewDeckEngine.onResetSession()
        deckSessionEpochFlow.update { it + 1 }
    }

    private fun flushDeferredReviewSweeps() {
        smartRecognitionManager.flushDeferredReviewSweepsAsync {
            possiblePromptsRefreshTick.update { it + 1 }
        }
    }

    fun setCategoryFilter(filter: Int) {
        if (categoryFilterFlow.value == filter) return
        clearSelection()
        reviewDeckStateFlow.value = PeopleReviewDeckEngine.onResetSession()
        categoryFilterFlow.value = filter
        deckSessionEpochFlow.update { it + 1 }
        if (smartRecognitionManager.hasPendingDeferredReviewSweeps()) {
            flushDeferredReviewSweeps()
        }
    }

    fun loadPendingReviewBatch() {
        val fresh = latestLiveDeckCandidatesRef.get()
        reviewDeckStateFlow.value = PeopleReviewDeckEngine.onReviewPendingBatch(fresh)
    }

    fun onEnterPeopleScreen() {
        isPeopleScreenActiveFlow.value = true
        val currentAuditEpoch = smartRecognitionManager.reviewAuditMutationFlow.value
        val auditMutatedWhileAway = currentAuditEpoch != lastSeenAuditEpochOnPeopleScreen
        lastSeenAuditEpochOnPeopleScreen = currentAuditEpoch
        // Synchronously prune stale uncertain/possible dot state against detail caches on Frame 0!
        val cachedUncertain = smartRecognitionManager.getCachedUncertainFacesSnapshot()
        if (cachedUncertain.isNotEmpty()) {
            uncertainAuditPersonIdsFlow.update { cur ->
                PersonReviewQueueMath.pruneStaleUncertainAuditIds(cur, cachedUncertain, handledUncertainFaceIdsFlow.value)
            }
        }
        val cachedPossible = smartRecognitionManager.getCachedPossibleMatchesSnapshot()
        if (cachedPossible.isNotEmpty()) {
            possibleFacePromptsFlow.update { cur ->
                PersonReviewQueueMath.pruneStalePossiblePrompts(cur, cachedPossible)
            }
        }
        val personById = latestPersonsByIdRef.get()
        val blockedMergeKeys = smartRecognitionManager.handledMergePairKeysFlow.value +
            smartRecognitionManager.rejectedMergePairsFlow.value
        val handledPossibleKeys = handledPossiblePromptKeysFlow.value +
            smartRecognitionManager.handledPossiblePromptKeysFlow.value
        val inFlightIds = smartRecognitionManager.inFlightMergePersonIdsFlow.value
        val live = latestLiveDeckCandidatesRef.get()
        if (auditMutatedWhileAway) {
            reviewDeckStateFlow.update { state ->
                PeopleReviewDeckEngine.reconcileOnReenter(
                    state = state,
                    liveCandidates = live,
                    keyOf = { it.deckKey },
                    isInvalidated = { item ->
                        isDeckItemInvalidated(
                            item = item,
                            personById = personById,
                            blockedMergeKeys = blockedMergeKeys,
                            handledPossibleKeys = handledPossibleKeys,
                            inFlightIds = inFlightIds
                        )
                    }
                )
            }
            deckSessionEpochFlow.update { it + 1 }
            possiblePromptsRefreshTick.update { it + 1 }
        } else {
            reviewDeckStateFlow.update { state ->
                PeopleReviewDeckEngine.onLiveCandidatesUpdated(
                    state = state,
                    liveCandidates = live,
                    keyOf = { it.deckKey },
                    isInvalidated = { item ->
                        isDeckItemInvalidated(
                            item = item,
                            personById = personById,
                            blockedMergeKeys = blockedMergeKeys,
                            handledPossibleKeys = handledPossibleKeys,
                            inFlightIds = inFlightIds
                        )
                    }
                )
            }
            if (reviewDeckStateFlow.value.activeItems.isEmpty() && !reviewDeckStateFlow.value.batchCompleted) {
                deckSessionEpochFlow.update { it + 1 }
            }
        }
    }

    fun onPeopleScreenStopped() {
        isPeopleScreenActiveFlow.value = false
        lastSeenAuditEpochOnPeopleScreen = smartRecognitionManager.reviewAuditMutationFlow.value
        if (smartRecognitionManager.hasPendingDeferredReviewSweeps()) {
            resetReviewDeckSession()
            flushDeferredReviewSweeps()
        }
    }

    fun onLeavePeopleScreen() {
        isPeopleScreenActiveFlow.value = false
        reviewDeckStateFlow.value = PeopleReviewDeckEngine.onResetSession()
        if (smartRecognitionManager.hasPendingDeferredReviewSweeps()) {
            flushDeferredReviewSweeps()
        }
    }

    override fun onCleared() {
        super.onCleared()
        smartRecognitionManager.flushDeferredReviewSweepsAsync()
    }

    private data class Tuple4Compat<A, B, C, D>(val a: A, val b: B, val c: C, val d: D)

    private data class LibraryReviewUiSlice(
        val teachQueue: List<TeachAiReviewItemUi>,
        val teachDismissed: Boolean,
        val sessionItems: List<TeachAiReviewItemUi>,
        val isCheckingFollowUp: Boolean,
        val hadPositiveMutation: Boolean,
        val followUpRound: Int,
        val categoryFilter: Int
    )

    private data class PromptsSyncSlice(
        val prompts: List<TeachAiReviewItemUi.PossibleMatch>,
        val handledPromptKeys: Set<String>,
        val inFlightPersonIds: Set<String>,
        val uncertainAuditPersonIds: Set<String>,
        val handledUncertainFaceIds: Set<String>
    )

    fun startLibraryReviewSession() {
        val snapshot = latestUnifiedLibraryReviewItemsRef.get()
        if (snapshot.isEmpty()) return
        libraryReviewHadPositiveFlow.value = false
        libraryReviewFollowUpRoundFlow.value = 0
        isCheckingLibraryFollowUpFlow.value = false
        activeLibraryReviewSessionFlow.value = snapshot
    }

    fun closeLibraryReviewSession() {
        activeLibraryReviewSessionFlow.value = emptyList()
        isCheckingLibraryFollowUpFlow.value = false
        libraryReviewHadPositiveFlow.value = false
        if (smartRecognitionManager.hasPendingDeferredReviewSweeps()) {
            flushDeferredReviewSweeps()
        }
    }

    fun checkLibraryReviewFollowUpInSheet() {
        if (isCheckingLibraryFollowUpFlow.value) return
        val hadPos = libraryReviewHadPositiveFlow.value || smartRecognitionManager.hasPendingDeferredReviewSweeps()
        val round = libraryReviewFollowUpRoundFlow.value
        if (!PersonReviewQueueMath.shouldRunInSheetFollowUp(0, hadPos, round)) {
            return
        }
        libraryReviewHadPositiveFlow.value = false
        libraryReviewFollowUpRoundFlow.value = round + 1
        isCheckingLibraryFollowUpFlow.value = true
        viewModelScope.launch(Dispatchers.Default) {
            try {
                smartRecognitionManager.awaitPendingReviewFlushAndSweeps()
                val mediaById = visibleMediaByIdFlow.value
                val persons = smartRecognitionManager.computeVisiblePersonsSync(
                    visibleIds = mediaById.keys,
                    includeHidden = true,
                    includeSinglePhotoPets = true
                )
                if (mediaById.isNotEmpty() && persons.isNotEmpty()) {
                    val uncertainIds = runCatching {
                        smartRecognitionManager.getPersonIdsWithUncertainFaces(
                            summaries = persons,
                            visibleItemIds = mediaById.keys
                        )
                    }.getOrDefault(emptySet())
                    uncertainAuditPersonIdsFlow.value = uncertainIds
                    val raw = runCatching {
                        smartRecognitionManager.getLibraryPossibleMatchesForPrompts(
                            summaries = persons,
                            visibleItemIds = mediaById.keys,
                            maxTotal = 96
                        )
                    }.getOrDefault(emptyList())
                    val mapped = raw.mapNotNull { item ->
                        val media = mediaById[item.match.itemId] ?: return@mapNotNull null
                        TeachAiReviewItemUi.PossibleMatch(
                            id = "${item.targetPerson.personId}_${item.match.faceId}",
                            targetPerson = item.targetPerson,
                            faceId = item.match.faceId,
                            item = media,
                            cropPath = item.match.cropPath,
                            similarity = item.match.similarity,
                            bboxLeft = item.match.bboxLeft,
                            bboxTop = item.match.bboxTop,
                            bboxRight = item.match.bboxRight,
                            bboxBottom = item.match.bboxBottom,
                            sourcePersonId = item.match.sourcePersonId
                        )
                    }
                    val allHandled = handledPossiblePromptKeysFlow.value +
                        smartRecognitionManager.handledPossiblePromptKeysFlow.value
                    val freshPrompts = PeopleReviewQueueStabilizer.stabilizeQueue(
                        fresh = mapped,
                        previousOrderKeys = emptyList(),
                        pinnedKey = null,
                        handledKeys = allHandled,
                        keyOf = { it.id },
                        isBlocked = { p ->
                            "face_${p.faceId}" in allHandled ||
                                "photo_${p.targetPerson.personId}_${p.item.id}" in allHandled
                        }
                    )
                    possibleFacePromptsFlow.value = freshPrompts

                    val cat = categoryFilterFlow.value
                    val livePersonsById = persons.filterNot { it.personId in pendingMergedAwayIdsFlow.value }
                        .associateBy { it.personId }
                    val currentMerges = uiState.value.mergeSuggestions.filter { s ->
                        val pk = FaceClusteringEngine.canonicalPairKey(s.target.personId, s.source.personId)
                        pk !in smartRecognitionManager.handledMergePairKeysFlow.value &&
                            pk !in smartRecognitionManager.rejectedMergePairsFlow.value &&
                            when (cat) {
                                1 -> !s.target.isPet
                                2 -> s.target.isPet
                                else -> true
                            }
                    }
                    val mergePairKeys = currentMerges.mapTo(HashSet()) {
                        FaceClusteringEngine.canonicalPairKey(it.target.personId, it.source.personId)
                    }
                    val catPrompts = PeopleReviewQueueStabilizer.filterPossiblePrompts(
                        prompts = when (cat) {
                            1 -> freshPrompts.filterNot { it.targetPerson.isPet }
                            2 -> freshPrompts.filter { it.targetPerson.isPet }
                            else -> freshPrompts
                        },
                        handledKeys = allHandled,
                        inFlightPersonIds = smartRecognitionManager.inFlightMergePersonIdsFlow.value + pendingMergedAwayIdsFlow.value,
                        mergePairKeys = mergePairKeys,
                        targetPersonIdOf = { it.targetPerson.personId },
                        faceIdOf = { it.faceId },
                        itemIdOf = { it.item.id },
                        sourcePersonIdOf = { it.sourcePersonId }
                    )
                    val catUncertain = smartRecognitionManager.getCachedUncertainFacesSnapshot().filterKeys { pid ->
                        val p = livePersonsById[pid]
                        pid in uncertainIds && p != null && !p.isHidden && when (cat) {
                            1 -> !p.isPet
                            2 -> p.isPet
                            else -> true
                        }
                    }
                    val nextBatch = PersonReviewQueueMath.buildGroupedLibraryReviewQueue(
                        mergeSuggestions = currentMerges,
                        possiblePrompts = catPrompts,
                        uncertainByPerson = catUncertain,
                        personsById = livePersonsById,
                        mediaById = mediaById,
                        handledUncertainFaceIds = handledUncertainFaceIdsFlow.value
                    )
                    activeLibraryReviewSessionFlow.value = nextBatch
                }
            } finally {
                isCheckingLibraryFollowUpFlow.value = false
            }
        }
    }

    fun handleLibraryReviewPositive(item: TeachAiReviewItemUi) {
        libraryReviewHadPositiveFlow.value = true
        when (item) {
            is TeachAiReviewItemUi.MergePair -> {
                val s = item.suggestion
                val acceptedPairKey = FaceClusteringEngine.canonicalPairKey(s.target.personId, s.source.personId)
                activeLibraryReviewSessionFlow.update { list ->
                    list.filterNot { entry ->
                        when (entry) {
                            is TeachAiReviewItemUi.MergePair -> {
                                val pk = FaceClusteringEngine.canonicalPairKey(
                                    entry.suggestion.target.personId,
                                    entry.suggestion.source.personId
                                )
                                pk == acceptedPairKey ||
                                    entry.suggestion.target.personId == s.source.personId ||
                                    entry.suggestion.source.personId == s.source.personId
                            }
                            is TeachAiReviewItemUi.PossibleMatch -> {
                                entry.sourcePersonId == s.source.personId ||
                                    entry.targetPerson.personId == s.source.personId ||
                                    (entry.targetPerson.personId == s.target.personId && entry.item.id in s.source.photoIds)
                            }
                            is TeachAiReviewItemUi.UncertainOutlier ->
                                entry.ownerPerson.personId == s.source.personId
                            is TeachAiReviewItemUi.SuspiciousUnnamed ->
                                entry.person.personId == s.source.personId
                        }
                    }
                }
                acceptMergeSuggestion(s)
            }
            is TeachAiReviewItemUi.PossibleMatch -> {
                activeLibraryReviewSessionFlow.update { list ->
                    list.filterNot { entry ->
                        when (entry) {
                            is TeachAiReviewItemUi.PossibleMatch ->
                                entry.id == item.id ||
                                    entry.faceId == item.faceId ||
                                    (entry.targetPerson.personId == item.targetPerson.personId && entry.item.id == item.item.id) ||
                                    (item.sourcePersonId.isNotBlank() &&
                                        entry.targetPerson.personId == item.targetPerson.personId &&
                                        entry.sourcePersonId == item.sourcePersonId)
                            is TeachAiReviewItemUi.MergePair ->
                                item.sourcePersonId.isNotBlank() &&
                                    FaceClusteringEngine.canonicalPairKey(
                                        entry.suggestion.target.personId,
                                        entry.suggestion.source.personId
                                    ) == FaceClusteringEngine.canonicalPairKey(
                                        item.targetPerson.personId,
                                        item.sourcePersonId
                                    )
                            else -> false
                        }
                    }
                }
                confirmPossibleFacePrompt(item)
            }
            is TeachAiReviewItemUi.UncertainOutlier -> {
                activeLibraryReviewSessionFlow.update { list -> list.filterNot { it.id == item.id } }
                handledUncertainFaceIdsFlow.update { it + item.faceId }
                val label = item.ownerPerson.displayTitle
                smartRecognitionManager.confirmUncertainFaceAsync(item.ownerPerson.personId, item.faceId) { ok ->
                    if (!ok) {
                        handledUncertainFaceIdsFlow.update { it - item.faceId }
                    }
                    snackbarFlow.value = if (ok) "Confirmed in $label" else "Could not save confirmation — please retry"
                }
            }
            is TeachAiReviewItemUi.SuspiciousUnnamed -> {
                activeLibraryReviewSessionFlow.update { list -> list.filterNot { it.id == item.id } }
                handledUncertainFaceIdsFlow.update { it + item.faceId }
                smartRecognitionManager.confirmUncertainFaceAsync(item.person.personId, item.faceId) { ok ->
                    if (!ok) {
                        handledUncertainFaceIdsFlow.update { it - item.faceId }
                    }
                    snackbarFlow.value = if (ok) "Kept face in People" else "Could not save — please retry"
                }
            }
        }
    }

    fun handleLibraryReviewNegative(item: TeachAiReviewItemUi) {
        when (item) {
            is TeachAiReviewItemUi.MergePair -> {
                val s = item.suggestion
                val pk = FaceClusteringEngine.canonicalPairKey(s.target.personId, s.source.personId)
                activeLibraryReviewSessionFlow.update { list ->
                    list.filterNot { entry ->
                        when (entry) {
                            is TeachAiReviewItemUi.MergePair ->
                                FaceClusteringEngine.canonicalPairKey(
                                    entry.suggestion.target.personId,
                                    entry.suggestion.source.personId
                                ) == pk
                            is TeachAiReviewItemUi.PossibleMatch ->
                                entry.sourcePersonId.isNotBlank() &&
                                    FaceClusteringEngine.canonicalPairKey(
                                        entry.targetPerson.personId,
                                        entry.sourcePersonId
                                    ) == pk
                            else -> false
                        }
                    }
                }
                dismissMergeSuggestion(s)
            }
            is TeachAiReviewItemUi.PossibleMatch -> {
                activeLibraryReviewSessionFlow.update { list -> list.filterNot { it.id == item.id } }
                rejectPossibleFacePrompt(item)
            }
            is TeachAiReviewItemUi.UncertainOutlier -> {
                activeLibraryReviewSessionFlow.update { list -> list.filterNot { it.id == item.id } }
                handledUncertainFaceIdsFlow.update { it + item.faceId }
                val label = item.ownerPerson.displayTitle
                smartRecognitionManager.excludeSingleFaceAsync(item.faceId, ownerPersonId = item.ownerPerson.personId) { ok ->
                    if (!ok) {
                        handledUncertainFaceIdsFlow.update { it - item.faceId }
                    }
                    snackbarFlow.value = if (ok) "Removed from $label" else "Could not remove photo — please retry"
                }
            }
            is TeachAiReviewItemUi.SuspiciousUnnamed -> {
                activeLibraryReviewSessionFlow.update { list -> list.filterNot { it.id == item.id } }
                handleTeachAiNegative(item)
            }
        }
    }

    /** Moves an audited uncertain face inside the library-wide review sheet to another person/pet or a separate 1-photo group. */
    fun handleLibraryReviewReassignUncertain(
        item: TeachAiReviewItemUi.UncertainOutlier,
        targetPersonId: String?,
        newPersonName: String = ""
    ) {
        activeLibraryReviewSessionFlow.update { list -> list.filterNot { it.id == item.id } }
        handledUncertainFaceIdsFlow.update { it + item.faceId }
        val ownerLabel = item.ownerPerson.displayTitle
        val isKeepSeparate = targetPersonId == null && newPersonName.isBlank()
        val targetSummary = targetPersonId?.let { tid ->
            uiState.value.visiblePersons.firstOrNull { it.personId == tid }
                ?: uiState.value.singlePhotoPersons.firstOrNull { it.personId == tid }
        }
        val destLabel = targetSummary?.displayTitle
            ?: newPersonName.trim().ifBlank { if (item.ownerPerson.isPet) "new pet" else "new person" }
        smartRecognitionManager.reassignFaceAsync(
            faceId = item.faceId,
            targetPersonId = targetPersonId,
            newPersonName = newPersonName,
            ownerPersonId = item.ownerPerson.personId
        ) { ok ->
            if (!ok) {
                handledUncertainFaceIdsFlow.update { it - item.faceId }
                snackbarFlow.value = "Could not move photo — please retry"
            } else {
                snackbarFlow.value = if (isKeepSeparate) {
                    "Kept separate from $ownerLabel · will group future matches"
                } else {
                    "Moved to $destLabel"
                }
            }
        }
    }

    /** Ranks same-kind people/pets from highest to lowest AI similarity for an audited face inside `TeachAiReviewSheet`. */
    suspend fun rankReassignCandidatesForFace(
        ownerPersonId: String,
        faceId: String,
        itemId: String
    ): List<ReassignCandidateUi> = withContext(Dispatchers.Default) {
        val allVisible = uiState.value.visiblePersons + uiState.value.singlePhotoPersons
        val owner = allVisible.firstOrNull { it.personId == ownerPersonId } ?: return@withContext emptyList()
        val others = allVisible.filter { it.personId != ownerPersonId && !it.isHidden }
        val activeFaces = smartRecognitionManager.getActiveFacesForPhotos(listOf(itemId))
        val targetFace = activeFaces.firstOrNull { it.faceId == faceId }
        val emb = targetFace?.embeddingBlob?.takeIf { it.isNotEmpty() }
            ?.let { FaceClusteringEngine.decodeEmbedding(it) }
            ?.takeIf { it.isNotEmpty() }
        val alreadyInPhoto = activeFaces.mapNotNullTo(HashSet()) { f -> f.personId?.takeIf { it != ownerPersonId } }
        rankReassignCandidatesShared(
            current = owner,
            otherPersons = others,
            allEntities = smartRecognitionManager.allPersonsFlow.value,
            embeddings = listOfNotNull(emb),
            alreadyInPhotoIds = alreadyInPhoto
        )
    }

    fun confirmPossibleFacePrompt(prompt: TeachAiReviewItemUi.PossibleMatch) {
        val targetId = prompt.targetPerson.personId
        val key = "${targetId}_${prompt.faceId}"
        val faceKey = "face_${prompt.faceId}"
        val photoKey = "photo_${targetId}_${prompt.item.id}"
        val handled = handledPossiblePromptKeysFlow.value + smartRecognitionManager.handledPossiblePromptKeysFlow.value
        if (key in handled || faceKey in handled || photoKey in handled) {
            possibleFacePromptsFlow.update { list -> list.filterNot { it.id == key || it.faceId == prompt.faceId } }
            reviewDeckStateFlow.update { state ->
                PeopleReviewDeckEngine.onTapAdvance(
                    state = state,
                    actedKey = "possible_${prompt.id}",
                    keyOf = { it.deckKey },
                    transformRemaining = { PeopleReviewDeckEngine.pruneAfterPossibleConfirmed(it, prompt) }
                )
            }
            return
        }
        val started = smartRecognitionManager.confirmPossibleMatchAsync(
            targetPersonId = targetId,
            faceId = prompt.faceId,
            itemId = prompt.item.id,
            sourcePersonId = prompt.sourcePersonId,
            deferActiveLearning = true
        ) { ok ->
            if (ok) {
                snackbarFlow.value = "Added to ${prompt.targetPerson.displayTitle}"
            } else {
                handledPossiblePromptKeysFlow.update { it - key - faceKey - photoKey }
                snackbarFlow.value = "Could not save match — please retry"
                possiblePromptsRefreshTick.update { it + 1 }
            }
        }
        if (!started) {
            possibleFacePromptsFlow.update { list -> list.filterNot { it.id == key || it.faceId == prompt.faceId } }
            reviewDeckStateFlow.update { state ->
                PeopleReviewDeckEngine.onTapAdvance(
                    state = state,
                    actedKey = "possible_${prompt.id}",
                    keyOf = { it.deckKey },
                    transformRemaining = { PeopleReviewDeckEngine.pruneAfterPossibleConfirmed(it, prompt) }
                )
            }
            return
        }
        handledPossiblePromptKeysFlow.update { it + key + faceKey + photoKey }
        possibleFacePromptsFlow.update { list ->
            list.filterNot {
                it.id == key ||
                    it.faceId == prompt.faceId ||
                    (it.targetPerson.personId == targetId && it.item.id == prompt.item.id) ||
                    (prompt.sourcePersonId.isNotBlank() &&
                        it.targetPerson.personId == targetId &&
                        it.sourcePersonId == prompt.sourcePersonId)
            }
        }
        val nextDeck = reviewDeckStateFlow.updateAndGet { state ->
            PeopleReviewDeckEngine.onTapAdvance(
                state = state,
                actedKey = "possible_${prompt.id}",
                keyOf = { it.deckKey },
                transformRemaining = { PeopleReviewDeckEngine.pruneAfterPossibleConfirmed(it, prompt) }
            )
        }
        if (nextDeck.activeItems.isEmpty() && nextDeck.batchCompleted && activeLibraryReviewSessionFlow.value.isEmpty()) {
            flushDeferredReviewSweeps()
        }
    }

    fun rejectPossibleFacePrompt(prompt: TeachAiReviewItemUi.PossibleMatch) {
        val key = "${prompt.targetPerson.personId}_${prompt.faceId}"
        val handled = handledPossiblePromptKeysFlow.value + smartRecognitionManager.handledPossiblePromptKeysFlow.value
        if (key in handled) {
            possibleFacePromptsFlow.update { list -> list.filterNot { it.id == key } }
            reviewDeckStateFlow.update { state ->
                PeopleReviewDeckEngine.onTapAdvance(
                    state = state,
                    actedKey = "possible_${prompt.id}",
                    keyOf = { it.deckKey },
                    transformRemaining = { PeopleReviewDeckEngine.pruneAfterPossibleRejected(it, prompt) }
                )
            }
            return
        }
        val started = smartRecognitionManager.rejectPossibleMatchAsync(
            targetPersonId = prompt.targetPerson.personId,
            faceId = prompt.faceId,
            serializeInReviewQueue = true
        ) { ok ->
            if (ok) {
                snackbarFlow.value = "Marked not ${prompt.targetPerson.displayTitle}"
            } else {
                handledPossiblePromptKeysFlow.update { it - key }
                snackbarFlow.value = "Could not save feedback — please retry"
                possiblePromptsRefreshTick.update { it + 1 }
            }
        }
        if (!started) {
            possibleFacePromptsFlow.update { list -> list.filterNot { it.id == key } }
            reviewDeckStateFlow.update { state ->
                PeopleReviewDeckEngine.onTapAdvance(
                    state = state,
                    actedKey = "possible_${prompt.id}",
                    keyOf = { it.deckKey },
                    transformRemaining = { PeopleReviewDeckEngine.pruneAfterPossibleRejected(it, prompt) }
                )
            }
            return
        }
        handledPossiblePromptKeysFlow.update { it + key }
        possibleFacePromptsFlow.update { list -> list.filterNot { it.id == key } }
        val nextDeck = reviewDeckStateFlow.updateAndGet { state ->
            PeopleReviewDeckEngine.onTapAdvance(
                state = state,
                actedKey = "possible_${prompt.id}",
                keyOf = { it.deckKey },
                transformRemaining = { PeopleReviewDeckEngine.pruneAfterPossibleRejected(it, prompt) }
            )
        }
        if (nextDeck.activeItems.isEmpty() && nextDeck.batchCompleted && activeLibraryReviewSessionFlow.value.isEmpty()) {
            flushDeferredReviewSweeps()
        }
    }

    fun dismissTeachAiBanner() {
        teachAiDismissedFlow.value = true
    }

    fun handleTeachAiPositive(item: TeachAiReviewItemUi) {
        teachAiQueueFlow.update { list -> list.filterNot { it.id == item.id } }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                when (item) {
                    is TeachAiReviewItemUi.MergePair -> {
                        val s = item.suggestion
                        smartRecognitionManager.mergePersons(s.target.personId, listOf(s.source.personId))
                        val label = s.target.name.ifBlank { s.source.name }.ifBlank { "1 person" }
                        snackbarFlow.value = "Combined into $label"
                    }
                    is TeachAiReviewItemUi.PossibleMatch -> {
                        val saved = smartRecognitionManager.confirmPossibleMatchForPerson(
                            personId = item.targetPerson.personId,
                            faceId = item.faceId,
                            itemId = item.item.id
                        )
                        snackbarFlow.value = if (saved) {
                            "Added to ${item.targetPerson.displayTitle} · AI learning updated"
                        } else {
                            "Could not save match — please retry"
                        }
                    }
                    is TeachAiReviewItemUi.UncertainOutlier -> {
                        smartRecognitionManager.confirmUncertainFaceForPerson(item.ownerPerson.personId, item.faceId)
                        snackbarFlow.value = "Confirmed in ${item.ownerPerson.displayTitle}"
                    }
                    is TeachAiReviewItemUi.SuspiciousUnnamed -> {
                        smartRecognitionManager.confirmUncertainFaceForPerson(item.person.personId, item.faceId)
                        snackbarFlow.value = "Kept face in People"
                    }
                }
                teachAiRefreshTick.update { it + 1 }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
                snackbarFlow.value = "Could not save AI feedback — please retry"
            }
        }
    }

    fun handleTeachAiNegative(item: TeachAiReviewItemUi) {
        teachAiQueueFlow.update { list -> list.filterNot { it.id == item.id } }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                when (item) {
                    is TeachAiReviewItemUi.MergePair -> {
                        val s = item.suggestion
                        smartRecognitionManager.dismissMergeSuggestion(s.target.personId, s.source.personId)
                        snackbarFlow.value = "Marked as different people"
                    }
                    is TeachAiReviewItemUi.PossibleMatch -> {
                        smartRecognitionManager.rejectPossibleMatchForPerson(item.targetPerson.personId, item.faceId)
                        snackbarFlow.value = "Marked not ${item.targetPerson.displayTitle} · look-alike repelled"
                    }
                    is TeachAiReviewItemUi.UncertainOutlier -> {
                        smartRecognitionManager.excludeSingleFaceDetection(item.faceId)
                        snackbarFlow.value = "Removed from ${item.ownerPerson.displayTitle} · AI updated"
                    }
                    is TeachAiReviewItemUi.SuspiciousUnnamed -> {
                        val removed = smartRecognitionManager.teachNotAFaceAndIgnoreSimilar(item.faceId)
                        snackbarFlow.value = if (removed > 1) {
                            "Not a face · removed $removed similar detections (undo in Settings)"
                        } else {
                            "Ignored similar non-faces across your library (undo in Settings)"
                        }
                    }
                }
                teachAiRefreshTick.update { it + 1 }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
                snackbarFlow.value = "Could not save AI feedback — please retry"
            }
        }
    }

    fun triggerScan(maxNewItems: Int = 600) {
        viewModelScope.launch(Dispatchers.IO) {
            smartRecognitionManager.syncSmartIndex(
                maxNewItemsPerRun = maxNewItems,
                includeDrive = true,
                respectWifiOnlyForDrive = true,
                userInitiatedResume = true
            )
        }
    }

    fun scanEntireLibrary() {
        val wasPaused = smartRecognitionManager.isScanPausedByUser
        smartRecognitionManager.resumeLibraryScan()
        SmartScanScheduler.startBackgroundLibraryScan(appContext)
        snackbarFlow.value = if (wasPaused) "Library scan resumed" else "Scanning library in background"
    }

    fun pauseScan() {
        smartRecognitionManager.pauseLibraryScan()
        SmartScanScheduler.cancelActiveScan(appContext)
        snackbarFlow.value = "Library scan paused · stays paused until you resume"
    }

    fun rebuildAllSmartIndex(clearSavedPeopleMemory: Boolean = false) {
        viewModelScope.launch(Dispatchers.IO) {
            clearSelection()
            smartRecognitionManager.pauseActiveScanForMaintenance()
            SmartScanScheduler.cancelActiveScan(appContext)
            if (clearSavedPeopleMemory) {
                snackbarFlow.value = "Resetting People, Pets & Google backup memory…"
                smartRecognitionManager.resetAllIndexData(preserveNames = false)
                val syncedCloud = cloudProfileSyncManager?.clearSavedPeopleBackupAndSync() == true
                snackbarFlow.value = if (syncedCloud) {
                    "Reset People & Google backup — scanning fresh from scratch…"
                } else {
                    "Reset People locally (Google backup will sync when online) — scanning fresh…"
                }
            } else {
                snackbarFlow.value = "Rebuilding People & Objects in background (keeping saved names & combines)…"
                smartRecognitionManager.resetAllIndexData(preserveNames = true)
            }
            smartRecognitionManager.resumeLibraryScan()
            SmartScanScheduler.startBackgroundLibraryScan(appContext)
        }
    }

    fun acceptMergeSuggestion(suggestion: PersonMergeSuggestionUi) {
        val targetId = suggestion.target.personId
        val sourceId = suggestion.source.personId
        val pairKey = FaceClusteringEngine.canonicalPairKey(targetId, sourceId)
        val extraKeys = listOfNotNull(suggestion.memoryPairKey)
        val label = suggestion.target.name.ifBlank { suggestion.source.name }.ifBlank { "1 person" }
        val twoYearsMs = 2L * 365L * 24L * 3_600_000L
        val spanGapMs = when {
            suggestion.target.maxPhotoEpochMs > 0L && suggestion.source.minPhotoEpochMs > suggestion.target.maxPhotoEpochMs ->
                suggestion.source.minPhotoEpochMs - suggestion.target.maxPhotoEpochMs
            suggestion.source.maxPhotoEpochMs > 0L && suggestion.target.minPhotoEpochMs > suggestion.source.maxPhotoEpochMs ->
                suggestion.target.minPhotoEpochMs - suggestion.source.maxPhotoEpochMs
            else -> 0L
        }
        val isAgeOrMultiPhotoBridge = suggestion.reason == FaceClusteringEngine.MergeSuggestionReason.AGE_PROGRESSION_BRIDGE ||
            suggestion.target.ageBand != suggestion.source.ageBand ||
            spanGapMs >= twoYearsMs ||
            minOf(suggestion.target.photoCount, suggestion.source.photoCount) >= 2
        val accepted = smartRecognitionManager.acceptMergeSuggestionAsync(
            targetPersonId = targetId,
            sourcePersonId = sourceId,
            extraPairKeys = extraKeys,
            deferActiveLearning = !isAgeOrMultiPhotoBridge
        ) { ok ->
            if (ok) {
                snackbarFlow.value = "Combined into $label"
            } else {
                snackbarFlow.value = "Could not combine — please retry"
                resetReviewDeckSession()
                possiblePromptsRefreshTick.update { it + 1 }
            }
        }
        if (!accepted) {
            // Card was already handled (e.g. inside PersonDetailScreen) — advance immediately so
            // tapping a stale card never silently does nothing!
            reviewDeckStateFlow.update { state ->
                PeopleReviewDeckEngine.onTapAdvance(
                    state = state,
                    actedKey = "merge_$pairKey",
                    keyOf = { it.deckKey },
                    transformRemaining = { PeopleReviewDeckEngine.pruneAfterMergeAccepted(it, suggestion, latestVerifiedCollageIds) }
                )
            }
            return
        }
        val nextDeck = reviewDeckStateFlow.updateAndGet { state ->
            PeopleReviewDeckEngine.onTapAdvance(
                state = state,
                actedKey = "merge_$pairKey",
                keyOf = { it.deckKey },
                transformRemaining = { PeopleReviewDeckEngine.pruneAfterMergeAccepted(it, suggestion, latestVerifiedCollageIds) }
            )
        }
        if (nextDeck.activeItems.isEmpty() && nextDeck.batchCompleted && activeLibraryReviewSessionFlow.value.isEmpty()) {
            flushDeferredReviewSweeps()
        }
    }

    fun dismissMergeSuggestion(suggestion: PersonMergeSuggestionUi) {
        val targetId = suggestion.target.personId
        val sourceId = suggestion.source.personId
        val pairKey = FaceClusteringEngine.canonicalPairKey(targetId, sourceId)
        val handled = smartRecognitionManager.handledMergePairKeysFlow.value
        if (pairKey in handled || (suggestion.memoryPairKey != null && suggestion.memoryPairKey in handled)) {
            reviewDeckStateFlow.update { state ->
                PeopleReviewDeckEngine.onTapAdvance(
                    state = state,
                    actedKey = "merge_$pairKey",
                    keyOf = { it.deckKey },
                    transformRemaining = { PeopleReviewDeckEngine.pruneAfterMergeDismissed(it, suggestion) }
                )
            }
            return
        }
        smartRecognitionManager.dismissMergeSuggestion(
            personIdA = targetId,
            personIdB = sourceId,
            extraPairKeys = listOfNotNull(suggestion.memoryPairKey)
        )
        val nextDeck = reviewDeckStateFlow.updateAndGet { state ->
            PeopleReviewDeckEngine.onTapAdvance(
                state = state,
                actedKey = "merge_$pairKey",
                keyOf = { it.deckKey },
                transformRemaining = { PeopleReviewDeckEngine.pruneAfterMergeDismissed(it, suggestion) }
            )
        }
        if (nextDeck.activeItems.isEmpty() && nextDeck.batchCompleted && activeLibraryReviewSessionFlow.value.isEmpty()) {
            flushDeferredReviewSweeps()
        }
    }

    fun toggleShowHidden() {
        clearSelection()
        showHiddenFlow.update { next ->
            val flipped = !next
            if (flipped) showSinglePhotoFlow.value = false
            flipped
        }
    }

    fun toggleShowSinglePhotoSection() {
        clearSelection()
        showHiddenFlow.value = false
        showSinglePhotoFlow.update { !it }
    }

    fun enterSelectionMode(initialPersonId: String? = null) {
        val pending = pendingMergedAwayIdsFlow.value
        val validInitial = initialPersonId?.takeIf { it !in pending }
        val activeIds = currentActiveSectionIds()
        selectedIdsFlow.update { cur ->
            val pruned = cur.filterTo(LinkedHashSet()) { it in activeIds && it !in pending }
            if (validInitial != null && validInitial in activeIds) pruned + validInitial else pruned
        }
        selectionModeActiveFlow.value = true
    }

    fun togglePersonSelected(personId: String) {
        val pending = pendingMergedAwayIdsFlow.value
        if (personId in pending) return
        val activeIds = currentActiveSectionIds()
        selectedIdsFlow.update { cur ->
            val cleaned = cur.filterTo(LinkedHashSet()) { it in activeIds && it !in pending }
            val next = if (personId in cleaned) cleaned - personId else cleaned + personId
            if (next.isEmpty()) selectionModeActiveFlow.value = false
            next
        }
    }

    private fun currentActiveSectionIds(): Set<String> {
        val state = uiState.value
        val list = when {
            state.showHiddenSection -> state.hiddenPersons
            state.showSinglePhotoSection -> state.singlePhotoPersons
            else -> state.visiblePersons
        }
        return list.mapTo(HashSet(list.size)) { it.personId }
    }

    fun clearSelection() {
        selectedIdsFlow.value = emptySet()
        selectionModeActiveFlow.value = false
    }

    fun renamePerson(personId: String, newName: String, mergeIfDuplicate: Boolean = false) {
        clearSelection()
        viewModelScope.launch {
            val clean = newName.trim()
            if (mergeIfDuplicate && clean.isNotEmpty()) {
                val existing = smartRecognitionManager.findExistingPersonByName(clean, excludePersonId = personId)
                if (existing != null) {
                    val mergedOut = setOf(personId)
                    pendingMergedAwayIdsFlow.update { it + mergedOut }
                    try {
                        val res = smartRecognitionManager.mergePersonsWithResult(
                            targetPersonId = existing.personId,
                            sourcePersonIds = listOf(personId),
                            overrideName = existing.name
                        )
                        if (res.mergedSourceCount > 0) {
                            awaitMergedAwayRemovedFromLivePersons(mergedOut)
                            resetReviewDeckSession()
                            possiblePromptsRefreshTick.update { it + 1 }
                            snackbarFlow.value = "Combined with ${existing.name}"
                        } else {
                            snackbarFlow.value = "People and pets can't be combined together"
                        }
                    } catch (ce: CancellationException) {
                        throw ce
                    } catch (_: Throwable) {
                        snackbarFlow.value = "Could not combine — please retry"
                    } finally {
                        pendingMergedAwayIdsFlow.update { it - mergedOut }
                    }
                    return@launch
                }
            }
            val cameosFound = smartRecognitionManager.renamePerson(personId, clean)
            resetReviewDeckSession()
            possiblePromptsRefreshTick.update { it + 1 }
            snackbarFlow.value = when {
                clean.isEmpty() -> "Name cleared"
                cameosFound > 0 -> "Named \"$clean\" · found $cameosFound background ${if (cameosFound == 1) "cameo" else "cameos"}!"
                else -> "Named \"$clean\""
            }
        }
    }

    suspend fun findDuplicateNameTarget(name: String, excludePersonId: String): String? =
        smartRecognitionManager.findExistingPersonByName(name, excludePersonId)?.name

    private suspend fun awaitMergedAwayRemovedFromLivePersons(removedIds: Set<String>) {
        if (removedIds.isEmpty()) return
        withTimeoutOrNull(1_500L) {
            allPersonsWithHiddenFlow.first { persons ->
                val liveIds = persons.mapTo(HashSet(persons.size)) { it.personId }
                removedIds.none { it in liveIds }
            }
        }
    }

    fun showMessage(message: String) {
        snackbarFlow.value = message
    }

    fun combineSelectedPersons(
        combinedName: String,
        explicitSourcePersonIds: List<String>? = null
    ) {
        val pending = pendingMergedAwayIdsFlow.value
        val selected = (explicitSourcePersonIds ?: selectedIdsFlow.value.toList())
            .distinct()
            .filter { it !in pending }
        if (selected.size < 2) {
            clearSelection()
            return
        }
        val all = uiState.value.visiblePersons + uiState.value.singlePhotoPersons + uiState.value.hiddenPersons
        val selectedSummaries = selected.mapNotNull { id -> all.firstOrNull { it.personId == id } }
        if (selectedSummaries.size >= 2 && !(selectedSummaries.all { it.isPet } || selectedSummaries.none { it.isPet })) {
            snackbarFlow.value = "People and pets can't be combined together"
            return
        }
        val primary = selectedSummaries
            .sortedWith(compareByDescending<PersonSummary> { it.isNamed }.thenByDescending { it.photoCount })
            .firstOrNull()
        if (primary == null) {
            clearSelection()
            return
        }
        val others = selected.filter { it != primary.personId }
        if (others.isEmpty()) {
            clearSelection()
            return
        }
        val othersSet = others.toSet()
        val cleanName = combinedName.trim()
        val label = cleanName.ifBlank { primary.name }.ifBlank { if (primary.isPet) "1 pet" else "1 person" }

        // Clear selection & optimistically hide merged-away circles IMMEDIATELY so rapid follow-up
        // selections never collide with previously combined IDs while Room finishes merging!
        clearSelection()
        pendingMergedAwayIdsFlow.update { it + othersSet }
        viewModelScope.launch {
            try {
                val res = smartRecognitionManager.mergePersonsWithResult(
                    targetPersonId = primary.personId,
                    sourcePersonIds = others,
                    overrideName = cleanName.takeIf { it.isNotEmpty() },
                    isUserInitiated = true
                )
                if (res.mergedSourceCount > 0) {
                    awaitMergedAwayRemovedFromLivePersons(othersSet)
                    resetReviewDeckSession()
                    possiblePromptsRefreshTick.update { it + 1 }
                    snackbarFlow.value = "Combined ${res.mergedSourceCount + 1} groups into $label"
                } else {
                    snackbarFlow.value = "People and pets can't be combined together"
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
                snackbarFlow.value = "Could not combine — please retry"
            } finally {
                pendingMergedAwayIdsFlow.update { it - othersSet }
            }
        }
    }

    /**
     * Combines multiple selected people/pets directly into one already-existing [targetPersonId]
     * in a single atomic transaction while immediately clearing selection & hiding merged sources.
     */
    fun combineSelectedIntoExisting(
        sourcePersonIds: List<String>,
        targetPersonId: String,
        combinedName: String
    ) {
        val pending = pendingMergedAwayIdsFlow.value
        val sources = sourcePersonIds
            .distinct()
            .filter { it != targetPersonId && it !in pending }
        if (sources.isEmpty() || targetPersonId in pending) {
            clearSelection()
            return
        }
        val all = uiState.value.visiblePersons + uiState.value.singlePhotoPersons + uiState.value.hiddenPersons
        val target = all.firstOrNull { it.personId == targetPersonId }
        val sourceSummaries = sources.mapNotNull { id -> all.firstOrNull { it.personId == id } }
        if (target != null && sourceSummaries.any { it.isPet != target.isPet }) {
            clearSelection()
            snackbarFlow.value = "People and pets can't be combined together"
            return
        }
        val sourceSet = sources.toSet()
        val cleanName = combinedName.trim()
        val label = cleanName
            .ifBlank { target?.name.orEmpty() }
            .ifBlank { if (target?.isPet == true) "1 pet" else "1 person" }

        clearSelection()
        pendingMergedAwayIdsFlow.update { it + sourceSet }
        viewModelScope.launch {
            try {
                val res = smartRecognitionManager.mergePersonsWithResult(
                    targetPersonId = targetPersonId,
                    sourcePersonIds = sources,
                    overrideName = cleanName.takeIf { it.isNotEmpty() },
                    isUserInitiated = true
                )
                if (res.mergedSourceCount > 0) {
                    awaitMergedAwayRemovedFromLivePersons(sourceSet)
                    resetReviewDeckSession()
                    possiblePromptsRefreshTick.update { it + 1 }
                    val groupWord = if (res.mergedSourceCount == 1) "group" else "groups"
                    snackbarFlow.value = "Combined ${res.mergedSourceCount} $groupWord into $label"
                } else {
                    snackbarFlow.value = "People and pets can't be combined together"
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
                snackbarFlow.value = "Could not combine — please retry"
            } finally {
                pendingMergedAwayIdsFlow.update { it - sourceSet }
            }
        }
    }

    fun combineTwoPersons(
        draggedPersonId: String,
        targetPersonId: String,
        combinedName: String
    ) {
        val pending = pendingMergedAwayIdsFlow.value
        if (draggedPersonId == targetPersonId || draggedPersonId in pending || targetPersonId in pending) {
            clearSelection()
            return
        }
        val all = uiState.value.visiblePersons + uiState.value.singlePhotoPersons + uiState.value.hiddenPersons
        val dragged = all.firstOrNull { it.personId == draggedPersonId }
        val target = all.firstOrNull { it.personId == targetPersonId }
        if (dragged == null || target == null) {
            clearSelection()
            return
        }
        if (dragged.isPet != target.isPet) {
            clearSelection()
            snackbarFlow.value = "People and pets can't be combined together"
            return
        }
        val (primary, secondary) = resolveCombineOrder(dragged = dragged, target = target)
        val cleanName = combinedName.trim()
        val label = cleanName.ifBlank { primary.name }.ifBlank { if (primary.isPet) "1 pet" else "1 person" }
        val mergedOut = setOf(secondary.personId)

        clearSelection()
        pendingMergedAwayIdsFlow.update { it + mergedOut }
        viewModelScope.launch {
            try {
                val res = smartRecognitionManager.mergePersonsWithResult(
                    targetPersonId = primary.personId,
                    sourcePersonIds = listOf(secondary.personId),
                    overrideName = cleanName.takeIf { it.isNotEmpty() },
                    isUserInitiated = true
                )
                if (res.mergedSourceCount > 0) {
                    awaitMergedAwayRemovedFromLivePersons(mergedOut)
                    resetReviewDeckSession()
                    possiblePromptsRefreshTick.update { it + 1 }
                    snackbarFlow.value = "Combined into $label"
                } else {
                    snackbarFlow.value = "People and pets can't be combined together"
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
                snackbarFlow.value = "Could not combine — please retry"
            } finally {
                pendingMergedAwayIdsFlow.update { it - mergedOut }
            }
        }
    }

    fun setSelectedHidden(hidden: Boolean) {
        val ids = uiState.value.selectedPersonIds.toList()
        clearSelection()
        if (ids.isEmpty()) return
        viewModelScope.launch {
            ids.forEach { smartRecognitionManager.setPersonHidden(it, hidden) }
            resetReviewDeckSession()
            possiblePromptsRefreshTick.update { it + 1 }
            snackbarFlow.value = if (hidden) {
                if (ids.size == 1) "Hidden 1 person" else "Hidden ${ids.size} people"
            } else {
                if (ids.size == 1) "Restored 1 person" else "Restored ${ids.size} people"
            }
        }
    }

    /** Non-destructively hides a batch of 1-photo unnamed faces so People stays clean (reversible under Hidden). */
    fun hideSinglePhotoUnnamedFaces(personIds: Collection<String>) {
        val ids = personIds.distinct()
        if (ids.isEmpty()) return
        viewModelScope.launch {
            ids.forEach { smartRecognitionManager.setPersonHidden(it, true) }
            resetReviewDeckSession()
            possiblePromptsRefreshTick.update { it + 1 }
            snackbarFlow.value = if (ids.size == 1) {
                "Hidden 1 face · restore anytime under Hidden"
            } else {
                "Hidden ${ids.size} unnamed faces · restore anytime under Hidden"
            }
        }
    }

    /**
     * Synchronously resolves visible (unlocked) full [MediaItem]s for [person] with the person's
     * cover photo placed first so tapping an avatar inside "Same person?" / Combine popups opens
     * the exact full-resolution photo immediately.
     */
    fun getPhotosForPerson(person: PersonSummary): List<MediaItem> {
        val blocked = repository.expandBlockedFolderIds(
            extrasRepository.latestLockedAlbumIds + extrasRepository.latestHiddenAlbumIds
        )
        val localById = localMediaRepository.getCachedMediaById()
        val driveById = repository.getCachedMediaById()
        val items = person.photoIds.mapNotNull { id ->
            val item = localById[id] ?: driveById[id]
            if (item != null && item.parentId !in blocked) item else null
        }.sortedByDescending { it.createdTimeEpochMs }
        val coverId = person.coverPhotoId ?: return items
        val coverIndex = items.indexOfFirst { it.id == coverId }
        if (coverIndex <= 0) return items
        return buildList(items.size) {
            add(items[coverIndex])
            for (i in items.indices) {
                if (i != coverIndex) add(items[i])
            }
        }
    }

    /**
     * Ranks all visible same-kind people/pets from highest to lowest AI match likelihood against
     * [sourcePersonId] for the single-person "Combine with…" dialog on PeopleScreen.
     */
    fun rankCombineCandidatesForPerson(sourcePersonId: String): List<CombineCandidateUi> {
        val blocked = pendingMergedAwayIdsFlow.value + smartRecognitionManager.inFlightMergePersonIdsFlow.value
        val visible = (uiState.value.visiblePersons + uiState.value.singlePhotoPersons)
            .filterNot { it.personId in blocked }
        val source = visible.firstOrNull { it.personId == sourcePersonId } ?: return emptyList()
        val others = visible.filter { it.personId != sourcePersonId && it.isPet == source.isPet }
        if (others.isEmpty()) return emptyList()
        val rawPersons = smartRecognitionManager.allPersonsFlow.value
        val allFaces = smartRecognitionManager.allActiveLightFacesFlow.value
        val entityById = rawPersons.associateBy { it.personId }
        val verifiedCollageIds = latestVerifiedCollageIds
        val companionsByPerson = SmartRecognitionManager.computeCompanionAdultCountsByPersonId(rawPersons, allFaces)
        return buildRankedCombineCandidates(
            current = source,
            sameKindOthers = others,
            rawPersons = rawPersons,
            allFaces = allFaces,
            rejectedPairs = smartRecognitionManager.rejectedMergePairsFlow.value,
            precomputedCompanionsByPerson = companionsByPerson,
            precomputedCandidateProvider = { summary ->
                val entity = entityById[summary.personId] ?: return@buildRankedCombineCandidates null
                val centroid = FaceClusteringEngine.decodeEmbedding(entity.centroidBlob)
                if (centroid.isEmpty()) return@buildRankedCombineCandidates null
                val protos = if (entity.prototypesBlob.isNotEmpty()) {
                    FaceClusteringEngine.decodePrototypes(entity.prototypesBlob)
                } else emptyList()
                val negatives = if (entity.negativePrototypesBlob.isNotEmpty()) {
                    FaceClusteringEngine.decodeNegativePrototypes(entity.negativePrototypesBlob)
                } else emptyList()
                val cleanPhotoIds = if (verifiedCollageIds.isEmpty()) {
                    summary.photoIds
                } else {
                    summary.photoIds.filterNotTo(HashSet()) { it in verifiedCollageIds }
                }
                FaceClusteringEngine.ClusterCandidate(
                    personId = summary.personId,
                    centroid = centroid,
                    sampleCount = summary.photoCount,
                    isNamed = summary.isNamed,
                    photoIds = cleanPhotoIds,
                    memoryId = entity.memoryId,
                    entityKind = entity.entityKind,
                    ageBand = FaceClusteringEngine.FaceAgeBand.fromStorageKey(entity.ageBand),
                    minPhotoEpochMs = entity.minPhotoEpochMs,
                    maxPhotoEpochMs = entity.maxPhotoEpochMs,
                    prototypes = protos,
                    negativePrototypes = negatives,
                    companionAdultCounts = companionsByPerson[summary.personId].orEmpty(),
                    embeddingModelVersion = entity.embeddingModelVersion
                )
            }
        )
    }

    /**
     * Ranks all non-selected same-kind existing people/pets from highest to lowest AI match
     * likelihood against a multi-selected group [sourcePersonIds], so the user can combine
     * multiple selected groups straight into 1 already-existing person/pet!
     */
    fun rankCombineCandidatesForPersons(sourcePersonIds: List<String>): List<CombineCandidateUi> {
        val sourceIdSet = sourcePersonIds.toSet()
        if (sourceIdSet.isEmpty()) return emptyList()
        val blocked = pendingMergedAwayIdsFlow.value + smartRecognitionManager.inFlightMergePersonIdsFlow.value
        val allLive = (uiState.value.visiblePersons + uiState.value.singlePhotoPersons + uiState.value.hiddenPersons)
            .filterNot { it.personId in blocked }
        val sources = sourcePersonIds.distinct().mapNotNull { id -> allLive.firstOrNull { it.personId == id } }
        if (sources.isEmpty()) return emptyList()
        val allPets = sources.all { it.isPet }
        val allHumans = sources.none { it.isPet }
        if (!allPets && !allHumans) return emptyList()
        val existingPool = (uiState.value.visiblePersons + uiState.value.singlePhotoPersons)
            .filter { it.personId !in sourceIdSet && it.personId !in blocked && it.isPet == allPets }
        if (existingPool.isEmpty()) return emptyList()
        return buildRankedCombineCandidatesForMultiple(
            sources = sources,
            sameKindOthers = existingPool,
            rawPersons = smartRecognitionManager.allPersonsFlow.value,
            allFaces = smartRecognitionManager.allActiveLightFacesFlow.value,
            rejectedPairs = smartRecognitionManager.rejectedMergePairsFlow.value
        )
    }

    fun clearSnackbar() {
        snackbarFlow.value = null
    }

    class Factory(private val container: AppContainer) : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T = PeopleViewModel(
            appContext = container.appContext,
            repository = container.galleryRepository,
            localMediaRepository = container.localMediaRepository,
            extrasRepository = container.galleryExtrasRepository,
            smartRecognitionManager = container.smartRecognitionManager,
            preferencesManager = container.preferencesManager,
            networkMonitor = container.networkMonitor,
            cloudProfileSyncManager = container.cloudProfileSyncManager
        ) as T
    }

    internal companion object {
        internal const val MIN_DISTINCT_MOMENT_SPAN_MS = 60_000L

        internal fun isPrimaryVisibleGroup(
            person: PersonSummary,
            photoSpanMs: Long = if (person.minPhotoEpochMs > 0L && person.maxPhotoEpochMs >= person.minPhotoEpochMs) {
                person.maxPhotoEpochMs - person.minPhotoEpochMs
            } else {
                Long.MAX_VALUE
            },
            distinctDays: Int = if (photoSpanMs in 0L until MIN_DISTINCT_MOMENT_SPAN_MS) 1 else Int.MAX_VALUE
        ): Boolean {
            if (person.isNamed || person.isFavorite) return true
            if (person.photoCount >= 3) return true
            if (person.photoCount < 2) return false
            // Keep unnamed 2-frame burst strangers (< 60s apart on the same day) out of People grid.
            return photoSpanMs >= MIN_DISTINCT_MOMENT_SPAN_MS || distinctDays >= 2
        }

        internal fun orderMergeSuggestionPair(
            a: PersonSummary,
            b: PersonSummary
        ): Pair<PersonSummary, PersonSummary> {
            val aPrimary = isPrimaryVisibleGroup(a)
            val bPrimary = isPrimaryVisibleGroup(b)
            return when {
                aPrimary && !bPrimary -> a to b
                bPrimary && !aPrimary -> b to a
                a.isNamed && !b.isNamed -> a to b
                b.isNamed && !a.isNamed -> b to a
                b.photoCount > a.photoCount -> b to a
                else -> a to b
            }
        }

        internal fun shouldSurfaceMergeSuggestion(
            target: PersonSummary,
            source: PersonSummary,
            similarity: Float,
            embeddingDim: Int = 512,
            reason: FaceClusteringEngine.MergeSuggestionReason = FaceClusteringEngine.MergeSuggestionReason.SIMILAR_FACE,
            embeddingModelVersion: Int = 0
        ): Boolean {
            val tPrimary = isPrimaryVisibleGroup(target)
            val sPrimary = isPrimaryVisibleGroup(source)
            if (tPrimary && sPrimary) return true
            val isHuman = !target.isPet
            val adultModelDelta = if (isHuman && !target.isYouth && !source.isYouth) {
                FaceClusteringEngine.adultCosineDeltaForModelVersion(embeddingDim, embeddingModelVersion)
            } else {
                0f
            }
            if (tPrimary || sPrimary) {
                return if (isHuman) {
                    val dominant = if (tPrimary) target else source
                    val arcFace = FaceClusteringEngine.isArcFace512(embeddingDim)
                    val minSim = when {
                        dominant.isNamed || dominant.isFavorite -> when {
                            reason == FaceClusteringEngine.MergeSuggestionReason.COMPANION_CONTEXT ->
                                if (arcFace) 0.35f else 0.46f
                            else -> if (arcFace) 0.37f else 0.48f
                        }
                        else -> if (arcFace) 0.41f else 0.52f
                    } + adultModelDelta
                    similarity >= minSim
                } else {
                    val dominant = if (tPrimary) target else source
                    val species = PetRecognitionEngine.PetSpecies.fromEntityKind(dominant.entityKind)
                    similarity >= PetRecognitionEngine.suggestMergeMinThresholdFor(embeddingDim, species) + 0.03f
                }
            }
            return if (isHuman) {
                val isYouthPair = target.isYouth || source.isYouth
                val minSingletonSim = when {
                    isYouthPair -> if (FaceClusteringEngine.isArcFace512(embeddingDim)) 0.62f else 0.74f
                    FaceClusteringEngine.isArcFace512(embeddingDim) -> 0.56f
                    else -> 0.68f
                } + adultModelDelta
                similarity >= minSingletonSim
            } else {
                val species = PetRecognitionEngine.PetSpecies.fromEntityKind(target.entityKind)
                similarity >= PetRecognitionEngine.autoConsolidateThresholdFor(embeddingDim, species) - 0.02f
            }
        }

        /**
         * Resolves which person stays as the merge target when dragging [dragged] onto [target]:
         *  - Named person always takes priority over an unnamed face.
         *  - When both are named, the target circle dropped onto stays primary.
         *  - When both are unnamed, the cluster with more photos stays primary.
         */
        internal fun resolveCombineOrder(
            dragged: PersonSummary,
            target: PersonSummary
        ): Pair<PersonSummary, PersonSummary> = when {
            target.isNamed && !dragged.isNamed -> target to dragged
            dragged.isNamed && !target.isNamed -> dragged to target
            target.isNamed && dragged.isNamed -> target to dragged
            !target.isYouth && dragged.isYouth -> target to dragged
            !dragged.isYouth && target.isYouth -> dragged to target
            dragged.photoCount > target.photoCount -> dragged to target
            else -> target to dragged
        }

        /**
         * Aggregates all person/pet IDs that currently have actionable reviews, audits, merge
         * suggestions, or possible matches inside `PersonDetailScreen` so round avatars on
         * `PeopleScreen` show an accurate notification dot with zero stale or phantom dots.
         */
        internal fun computePersonIdsWithPendingReviews(
            mergeSuggestions: List<PersonMergeSuggestionUi>,
            possiblePrompts: List<TeachAiReviewItemUi.PossibleMatch>,
            uncertainAuditPersonIds: Set<String>,
            pendingMergedAwayIds: Set<String> = emptySet()
        ): Set<String> {
            val ids = HashSet<String>(
                mergeSuggestions.size * 2 + possiblePrompts.size + uncertainAuditPersonIds.size
            )
            for (s in mergeSuggestions) {
                ids.add(s.target.personId)
                ids.add(s.source.personId)
            }
            for (p in possiblePrompts) {
                ids.add(p.targetPerson.personId)
            }
            ids.addAll(uncertainAuditPersonIds)
            if (pendingMergedAwayIds.isNotEmpty()) {
                ids.removeAll(pendingMergedAwayIds)
            }
            return ids
        }
    }
}

@Immutable
data class PhotoFaceAnnotation(
    val faceId: String,
    val personId: String?,
    val personName: String,
    val isCurrentPerson: Boolean,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val cropPath: String?
)

@Immutable
data class SelectedWrongPersonPhotoInfo(
    val photo: MediaItem,
    val detectedFacesForCurrentPerson: List<PhotoFaceAnnotation>,
    val otherFacesInPhoto: List<PhotoFaceAnnotation>
) {
    val totalFacesCount: Int get() = detectedFacesForCurrentPerson.size + otherFacesInPhoto.size
    val isGroupPhoto: Boolean get() = totalFacesCount > 1
    val primaryDetectedFace: PhotoFaceAnnotation? get() = detectedFacesForCurrentPerson.firstOrNull()
}

@Immutable
data class LinkableAgeCandidateUi(
    val person: PersonSummary,
    val sharedFamilyCount: Int,
    val isEarlierEra: Boolean,
    val isYouthCluster: Boolean,
    val isRecommended: Boolean,
    val subtitleHint: String
)

enum class PersonPhotoFilter(val label: String) {
    ALL("All"),
    SOLO("Solo"),
    FAVORITES("Favorites"),
    VIDEOS("Videos"),
    CAMEOS("Cameos")
}

enum class PersonPhotoSort(val label: String) {
    NEWEST("Newest"),
    OLDEST("Oldest"),
    BEST_SHOTS("Best shots")
}

@Immutable
data class PossibleFaceMatchUi(
    val faceId: String,
    val item: MediaItem,
    val cropPath: String?,
    val similarity: Float,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val sourcePersonId: String = ""
)

@Immutable
data class UncertainFaceMatchUi(
    val faceId: String,
    val item: MediaItem,
    val cropPath: String?,
    val similarity: Float,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float
)

@Immutable
data class PersonDetailUiState(
    val person: PersonSummary? = null,
    val photos: List<MediaItem> = emptyList(),
    val allPhotosCount: Int = 0,
    val personFaces: List<LightFaceRow> = emptyList(),
    val faceCropByItemId: Map<String, String> = emptyMap(),
    val otherPersons: List<PersonSummary> = emptyList(),
    val hasAnyCombineCandidate: Boolean = false,
    val linkableEarlierCandidates: List<LinkableAgeCandidateUi> = emptyList(),
    val combineCandidates: List<CombineCandidateUi> = emptyList(),
    val folderMergeSuggestions: List<PersonMergeSuggestionUi> = emptyList(),
    val possibleMatches: List<PossibleFaceMatchUi> = emptyList(),
    val possibleMatchesDismissed: Boolean = false,
    val uncertainFaces: List<UncertainFaceMatchUi> = emptyList(),
    val uncertainFacesDismissed: Boolean = false,
    val unifiedReviewQueue: List<PersonReviewItem> = emptyList(),
    val isCheckingFollowUpReviews: Boolean = false,
    val canCheckFollowUpReviews: Boolean = false,
    val isFindingMorePhotos: Boolean = false,
    val frequentCompanions: List<PersonSummary> = emptyList(),
    val selectedCompanion: PersonSummary? = null,
    val searchQuery: String = "",
    val isSearchActive: Boolean = false,
    val isSemanticSearchReady: Boolean = false,
    val activeFilter: PersonPhotoFilter = PersonPhotoFilter.ALL,
    val selectedYear: Int? = null,
    val availableYears: List<Int> = emptyList(),
    val sortMode: PersonPhotoSort = PersonPhotoSort.NEWEST,
    val showFacePortraitsMode: Boolean = false,
    val soloCount: Int = 0,
    val favoritesCount: Int = 0,
    val videosCount: Int = 0,
    val cameosCount: Int = 0,
    val highlightStory: GalleryStory? = null,
    val gridColumns: Int = 4,
    val isUnmeteredWifi: Boolean = true,
    val selectedIds: Set<String> = emptySet(),
    val isExporting: Boolean = false,
    val exportProgressText: String? = null,
    val infoItem: MediaItem? = null,
    val infoFolderPath: String = "Google Drive",
    val pendingShareUris: List<Uri>? = null,
    val snackbarMessage: String? = null,
    val personRemovedOrMerged: Boolean = false
) {
    val isSelectionMode: Boolean get() = selectedIds.isNotEmpty()
    val hasActivePhotoFilters: Boolean
        get() = activeFilter != PersonPhotoFilter.ALL || selectedYear != null || searchQuery.isNotBlank()
}

@OptIn(FlowPreview::class)
class PersonDetailViewModel(
    private val personId: String,
    private val repository: GalleryRepository,
    private val localMediaRepository: LocalMediaRepository,
    private val extrasRepository: GalleryExtrasRepository,
    private val smartRecognitionManager: SmartRecognitionManager,
    private val preferencesManager: PreferencesManager,
    private val exportMediaUseCase: ExportMediaUseCase,
    networkMonitor: NetworkMonitor
) : ViewModel() {

    private val selectedIdsFlow = MutableStateFlow<Set<String>>(emptySet())
    private val selectedCompanionIdFlow = MutableStateFlow<String?>(null)
    private val searchQueryFlow = MutableStateFlow("")
    private val isSearchActiveFlow = MutableStateFlow(false)
    private val activeFilterFlow = MutableStateFlow(PersonPhotoFilter.ALL)
    private val selectedYearFlow = MutableStateFlow<Int?>(null)
    private val sortModeFlow = MutableStateFlow(PersonPhotoSort.NEWEST)
    private val showFacePortraitsModeFlow = MutableStateFlow(false)
    private val isExportingFlow = MutableStateFlow(false)
    private val exportProgressFlow = MutableStateFlow<String?>(null)
    private val infoSheetFlow = MutableStateFlow<Pair<MediaItem, String>?>(null)
    private val pendingShareFlow = MutableStateFlow<List<Uri>?>(null)
    private val snackbarFlow = MutableStateFlow<String?>(null)
    private val mergedAwayFlow = MutableStateFlow(false)
    private val initialVisibleMediaById: Map<String, MediaItem> = buildInstantVisibleMediaById()
    private val initialInstantSnapshot: InitialDetailSnapshot = buildInstantInitialSnapshot(networkMonitor)

    private val possibleMatchesFlow = MutableStateFlow(initialInstantSnapshot.possibleMatches)
    private val handledPossibleFaceIdsFlow = MutableStateFlow<Set<String>>(emptySet())
    private val possibleMatchesDismissedFlow = MutableStateFlow(false)
    private val possibleMatchesRefreshTick = MutableStateFlow(0)
    private val uncertainFacesFlow = MutableStateFlow(initialInstantSnapshot.uncertainFaces)
    private val handledUncertainFaceIdsFlow = MutableStateFlow<Set<String>>(emptySet())
    private val uncertainFacesDismissedFlow = MutableStateFlow(false)
    private val uncertainRefreshTick = MutableStateFlow(0)
    private val isFindingMorePhotosFlow = MutableStateFlow(false)
    private val isPossibleMatchesSheetOpenFlow = MutableStateFlow(false)
    private val isUncertainFacesSheetOpenFlow = MutableStateFlow(false)
    private val isUnifiedReviewSheetOpenFlow = MutableStateFlow(false)
    private val isCheckingFollowUpReviewsFlow = MutableStateFlow(false)
    private val reviewSheetHadPositiveMutationFlow = MutableStateFlow(false)
    private val reviewSheetFollowUpRoundFlow = MutableStateFlow(0)
    private val isCombineSheetOpenFlow = MutableStateFlow(false)
    private val hadWarmPossibleMatchesCache: Boolean =
        smartRecognitionManager.getCachedPossibleMatchesForPerson(personId) != null
    private val hadWarmUncertainFacesCache: Boolean =
        smartRecognitionManager.getCachedUncertainFacesForPerson(personId) != null
    private val folderDeckEpochFlow = MutableStateFlow(0)
    private val latestLiveFolderSuggestionsRef =
        java.util.concurrent.atomic.AtomicReference<List<PersonMergeSuggestionUi>>(emptyList())
    private val folderDeckStateFlow = MutableStateFlow(
        if (initialInstantSnapshot.folderMergeSuggestions.isNotEmpty()) {
            FrozenReviewDeckState(activeItems = initialInstantSnapshot.folderMergeSuggestions)
        } else {
            FrozenReviewDeckState()
        }
    )
    private val folderMergeQueueStateRef = java.util.concurrent.atomic.AtomicReference(
        PeopleReviewQueueStabilizer.MergeQueueState(
            items = initialInstantSnapshot.folderMergeSuggestions,
            orderKeys = initialInstantSnapshot.folderMergeSuggestions.map {
                FaceClusteringEngine.canonicalPairKey(it.target.personId, it.source.personId)
            }
        )
    )

    private data class InitialDetailSnapshot(
        val uiState: PersonDetailUiState,
        val folderMergeSuggestions: List<PersonMergeSuggestionUi>,
        val possibleMatches: List<PossibleFaceMatchUi>,
        val uncertainFaces: List<UncertainFaceMatchUi>
    )

    private fun buildInstantVisibleMediaById(): Map<String, MediaItem> {
        val blocked = repository.expandBlockedFolderIds(
            extrasRepository.latestLockedAlbumIds + extrasRepository.latestHiddenAlbumIds
        )
        val localById = localMediaRepository.getCachedMediaById()
        val driveById = repository.getCachedMediaById()
        val byId = HashMap<String, MediaItem>(localById.size + driveById.size)
        for ((id, item) in localById) if (!item.isRaw && item.parentId !in blocked) byId[id] = item
        for ((id, item) in driveById) if (!item.isRaw && item.parentId !in blocked) byId[id] = item
        return byId
    }

    private val visibleMediaIndexFlow: StateFlow<Map<String, MediaItem>> = combine(
        localMediaRepository.observeAllLocalMedia(),
        repository.searchMedia("", null, null, null),
        extrasRepository.excludedAlbumIdsFlow
    ) { local, drive, excluded ->
        val blocked = repository.expandBlockedFolderIds(excluded)
        val byId = HashMap<String, MediaItem>(local.size + drive.size)
        for (item in local) {
            if (!item.isRaw && item.parentId !in blocked) byId[item.id] = item
        }
        for (item in drive) {
            if (!item.isRaw && item.parentId !in blocked) byId[item.id] = item
        }
        byId
    }.flowOn(Dispatchers.Default).stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5_000L),
        initialValue = initialVisibleMediaById
    )

    private val visibleMediaIdsFlow = visibleMediaIndexFlow
        .map { it.keys }

    private val allVisiblePersonsFlow = smartRecognitionManager.observeVisiblePersons(
        visibleItemIdsFlow = visibleMediaIdsFlow,
        includeHidden = true,
        includeSinglePhotoPets = true
    )

    private val personContentFlow = combine(
        allVisiblePersonsFlow,
        visibleMediaIndexFlow,
        smartRecognitionManager.observeLightFacesForPerson(personId),
        combine(
            smartRecognitionManager.allPersonsFlow,
            smartRecognitionManager.allActiveLightFacesFlow,
            smartRecognitionManager.rejectedMergePairsFlow,
            smartRecognitionManager.qwenSuppressedMergePairsFlow
        ) { rawPersons, allFaces, rejected, qwenSuppressed ->
            Triple(rawPersons, allFaces, rejected + qwenSuppressed)
        }
    ) { allPersons, mediaById, faces, (rawPersons, allFaces, rejectedPairs) ->
        val current = allPersons.firstOrNull { it.personId == personId }
        val nonHiddenOthers = allPersons.filter { it.personId != personId && !it.isHidden }
        val safeFaces = faces.filter { it.itemId in mediaById && !it.cropPath.isNullOrBlank() }

        val companions = if (current != null) {
            nonHiddenOthers
                .filter { PeopleViewModel.isPrimaryVisibleGroup(it) }
                .mapNotNull { other ->
                    val shared = intersectSmallSet(current.photoIds, other.photoIds)
                    if (shared.isEmpty()) null else other.copy(photoCount = shared.size, photoIds = shared)
                }.sortedByDescending { it.photoCount }.take(12)
        } else {
            emptyList()
        }

        // Memoize decoded ClusterCandidates ONCE per emission for folderMergeRaw.
        val entityById = rawPersons.associateBy { it.personId }
        val petHeadBanks = if (current?.isPet == true) {
            val petIds = (listOf(current) + nonHiddenOthers.filter { it.isPet }).map { it.personId }
            runCatching { smartRecognitionManager.loadPetHeadBanksByPersonId(petIds) }.getOrDefault(emptyMap())
        } else {
            emptyMap()
        }
        val verifiedCollageIds = smartRecognitionManager.loadVerifiedCollageItemIds()
        val cleanPhotoIdsByPerson = HashMap<String, HashSet<String>>(allPersons.size)
        for (lf in allFaces) {
            val pid = lf.personId ?: continue
            if (lf.itemId in verifiedCollageIds || SmartRecognitionManager.isBodyOnlyFaceId(lf.faceId)) continue
            cleanPhotoIdsByPerson.getOrPut(pid) { HashSet() }.add(lf.itemId)
        }
        val companionsByPerson = SmartRecognitionManager.computeCompanionAdultCountsByPersonId(
            persons = rawPersons,
            faces = allFaces
        )
        val decodedCandidateCache = HashMap<String, FaceClusteringEngine.ClusterCandidate?>(allPersons.size)
        fun toClusterCandidate(summary: PersonSummary): FaceClusteringEngine.ClusterCandidate? =
            decodedCandidateCache.getOrPut(summary.personId) {
                val entity = entityById[summary.personId] ?: return@getOrPut null
                val centroid = FaceClusteringEngine.decodeEmbedding(entity.centroidBlob)
                if (centroid.isEmpty()) return@getOrPut null
                val protos = if (entity.prototypesBlob.isNotEmpty()) {
                    FaceClusteringEngine.decodePrototypes(entity.prototypesBlob)
                } else emptyList()
                val negatives = if (entity.negativePrototypesBlob.isNotEmpty()) {
                    FaceClusteringEngine.decodeNegativePrototypes(entity.negativePrototypesBlob)
                } else emptyList()
                val cleanPhotoIds = cleanPhotoIdsByPerson[summary.personId]?.takeIf { it.isNotEmpty() }
                    ?: if (verifiedCollageIds.isEmpty()) summary.photoIds else summary.photoIds.filterNotTo(HashSet()) { it in verifiedCollageIds }
                val petBank = petHeadBanks[summary.personId]
                FaceClusteringEngine.ClusterCandidate(
                    personId = summary.personId,
                    centroid = centroid,
                    sampleCount = summary.photoCount,
                    isNamed = summary.isNamed,
                    photoIds = cleanPhotoIds,
                    memoryId = entity.memoryId,
                    entityKind = entity.entityKind,
                    ageBand = FaceClusteringEngine.FaceAgeBand.fromStorageKey(entity.ageBand),
                    minPhotoEpochMs = entity.minPhotoEpochMs,
                    maxPhotoEpochMs = entity.maxPhotoEpochMs,
                    prototypes = protos,
                    negativePrototypes = negatives,
                    companionAdultCounts = companionsByPerson[summary.personId].orEmpty(),
                    petHeadCentroid = petBank?.first,
                    petHeadPrototypes = petBank?.second.orEmpty(),
                    embeddingModelVersion = entity.embeddingModelVersion
                )
            }

        val visibleSheetOthers = nonHiddenOthers.filter { other ->
            PeopleViewModel.isPrimaryVisibleGroup(other)
        }

        val folderMergeRaw = if (current != null && !current.isHidden) {
            val poolSummaries = listOf(current) + nonHiddenOthers.filter { it.isPet == current.isPet }
            val summaryMap = poolSummaries.associateBy { it.personId }
            val poolCands = poolSummaries.mapNotNull(::toClusterCandidate)
            if (poolCands.size >= 2) {
                val prefKeys = folderMergeQueueStateRef.get().orderKeys
                val dim = entityById[current.personId]?.centroidBlob?.size?.div(4) ?: 512
                FaceClusteringEngine.findInteractiveMergeSuggestions(
                    clusters = poolCands,
                    rejectedPairs = rejectedPairs,
                    maxSuggestions = 12,
                    preferredPairKeys = prefKeys,
                    focusPersonId = current.personId,
                    pairFilter = filter@{ cA, cB, sim, reason ->
                        if (cA.personId != current.personId && cB.personId != current.personId) return@filter false
                        val otherId = if (cA.personId == current.personId) cB.personId else cA.personId
                        val otherSummary = summaryMap[otherId] ?: return@filter false
                        val pairModelVersion = minOf(
                            entityById[current.personId]?.embeddingModelVersion ?: 0,
                            entityById[otherSummary.personId]?.embeddingModelVersion ?: 0
                        )
                        PeopleViewModel.shouldSurfaceMergeSuggestion(current, otherSummary, sim, dim, reason, pairModelVersion)
                    }
                ).mapNotNull { m ->
                    if (m.targetPersonId != current.personId && m.sourcePersonId != current.personId) {
                        return@mapNotNull null
                    }
                    val otherId = if (m.targetPersonId == current.personId) m.sourcePersonId else m.targetPersonId
                    val otherSummary = summaryMap[otherId] ?: return@mapNotNull null
                    val memA = entityById[current.personId]?.memoryId?.takeIf { it.isNotBlank() }
                    val memB = entityById[otherSummary.personId]?.memoryId?.takeIf { it.isNotBlank() }
                    val memKey = if (memA != null && memB != null && memA != memB) {
                        FaceClusteringEngine.canonicalPairKey(memA, memB)
                    } else null
                    PersonMergeSuggestionUi(
                        target = current,
                        source = otherSummary,
                        similarity = m.similarity,
                        reason = m.reason,
                        memoryPairKey = memKey
                    )
                }
            } else emptyList()
        } else emptyList()

        // Keep `others` focused on established groups
        val others = visibleSheetOthers

        // O(K log K) on just this person's photos instead of sorting the entire 20k-item library!
        val personPhotos = if (current != null) {
            current.photoIds.mapNotNull { mediaById[it] }
                .sortedByDescending { it.createdTimeEpochMs }
        } else {
            emptyList()
        }

        // Compute per-photo best face quality, portrait crop map, solo photo IDs & companion names for search
        val bestQualityByItem = HashMap<String, Float>(safeFaces.size)
        val faceCropByItem = HashMap<String, String>(safeFaces.size)
        for (f in safeFaces.sortedByDescending { it.qualityScore }) {
            if (f.itemId !in bestQualityByItem) {
                bestQualityByItem[f.itemId] = f.qualityScore
                f.cropPath?.takeIf { it.isNotBlank() }?.let { faceCropByItem[f.itemId] = it }
            }
        }
        val personById = rawPersons.associateBy { it.personId }
        val sameKindPersonsByItem = HashMap<String, HashSet<String>>()
        val peopleNamesByItem = HashMap<String, MutableList<String>>()
        val targetIsPet = current?.isPet == true
        val currentPhotoIdSet = current?.photoIds.orEmpty()
        for (f in allFaces) {
            if (f.itemId !in currentPhotoIdSet) continue
            val pid = f.personId ?: continue
            val owner = personById[pid] ?: continue
            if (owner.isHidden) continue
            if (owner.isPet == targetIsPet) {
                sameKindPersonsByItem.getOrPut(f.itemId) { HashSet(4) }.add(pid)
            }
            if (owner.name.isNotBlank()) {
                peopleNamesByItem.getOrPut(f.itemId) { ArrayList(4) }.add(owner.name)
            }
        }
        val soloPhotoIds = HashSet<String>()
        for (p in personPhotos) {
            val count = sameKindPersonsByItem[p.id]?.size ?: 1
            if (count <= 1) soloPhotoIds.add(p.id)
        }
        // Photos where this person appears ONLY as a background cameo (`_bg_` live match or `_bgc_` promoted memory)
        val foregroundFaceItemIds = HashSet<String>()
        val cameoCandidateItemIds = HashSet<String>()
        for (f in faces) {
            if (f.itemId !in mediaById) continue
            val isCameo = f.faceId.contains("_bgc_") || f.faceId.contains("_bg_")
            if (isCameo) cameoCandidateItemIds.add(f.itemId) else foregroundFaceItemIds.add(f.itemId)
        }
        val cameoPhotoIds = cameoCandidateItemIds.filterNotTo(HashSet()) { it in foregroundFaceItemIds }

        val cal = Calendar.getInstance()
        val yearSet = HashSet<Int>()
        for (p in personPhotos) {
            if (p.createdTimeEpochMs > 0L) {
                cal.timeInMillis = p.createdTimeEpochMs
                val y = cal.get(Calendar.YEAR)
                if (y in 1900..2100) yearSet.add(y)
            }
        }
        val availableYears = if (yearSet.size >= 2) yearSet.sortedDescending() else emptyList()

        PersonDetailContent(
            person = current,
            basePhotos = personPhotos,
            faces = safeFaces,
            bestQualityByItem = bestQualityByItem,
            faceCropByItemId = faceCropByItem,
            soloPhotoIds = soloPhotoIds,
            cameoPhotoIds = cameoPhotoIds,
            peopleNamesByItem = peopleNamesByItem,
            availableYears = availableYears,
            otherPersons = others,
            hasAnyCombineCandidate = current != null && nonHiddenOthers.any { it.isPet == current.isPet },
            linkableEarlier = emptyList(),
            combineCandidates = emptyList(),
            folderMergeSuggestions = folderMergeRaw,
            frequentCompanions = companions,
            selectedCompanion = null
        )
    }.flowOn(Dispatchers.Default)

    @OptIn(ExperimentalCoroutinesApi::class)
    private val combineCandidatesFlow: StateFlow<List<CombineCandidateUi>> = isCombineSheetOpenFlow
        .flatMapLatest { open ->
            if (!open) {
                flowOf(emptyList())
            } else {
                combine(
                    allVisiblePersonsFlow,
                    smartRecognitionManager.allPersonsFlow,
                    smartRecognitionManager.allActiveLightFacesFlow,
                    smartRecognitionManager.rejectedMergePairsFlow
                ) { allPersons, rawPersons, allFaces, rejected ->
                    val current = allPersons.firstOrNull { it.personId == personId } ?: return@combine emptyList()
                    val sameKindOthers = allPersons.filter {
                        it.personId != personId && !it.isHidden && it.isPet == current.isPet
                    }
                    if (sameKindOthers.isEmpty()) return@combine emptyList()
                    val verifiedCollageIds = smartRecognitionManager.loadVerifiedCollageItemIds()
                    val cleanPhotoIdsByPerson = HashMap<String, HashSet<String>>(allPersons.size)
                    for (lf in allFaces) {
                        val pid = lf.personId ?: continue
                        if (lf.itemId in verifiedCollageIds || SmartRecognitionManager.isBodyOnlyFaceId(lf.faceId)) continue
                        cleanPhotoIdsByPerson.getOrPut(pid) { HashSet() }.add(lf.itemId)
                    }
                    val petHeadBanks = if (current.isPet) {
                        val petIds = (listOf(current) + sameKindOthers).map { it.personId }
                        runCatching { smartRecognitionManager.loadPetHeadBanksByPersonId(petIds) }.getOrDefault(emptyMap())
                    } else {
                        emptyMap()
                    }
                    val entityById = rawPersons.associateBy { it.personId }
                    val companionsByPerson = SmartRecognitionManager.computeCompanionAdultCountsByPersonId(
                        persons = rawPersons,
                        faces = allFaces
                    )
                    buildRankedCombineCandidates(
                        current = current,
                        sameKindOthers = sameKindOthers,
                        rawPersons = rawPersons,
                        allFaces = allFaces,
                        rejectedPairs = rejected,
                        precomputedCompanionsByPerson = companionsByPerson,
                        precomputedCandidateProvider = { summary ->
                            val entity = entityById[summary.personId] ?: return@buildRankedCombineCandidates null
                            val centroid = FaceClusteringEngine.decodeEmbedding(entity.centroidBlob)
                            if (centroid.isEmpty()) return@buildRankedCombineCandidates null
                            val protos = if (entity.prototypesBlob.isNotEmpty()) {
                                FaceClusteringEngine.decodePrototypes(entity.prototypesBlob)
                            } else emptyList()
                            val negatives = if (entity.negativePrototypesBlob.isNotEmpty()) {
                                FaceClusteringEngine.decodeNegativePrototypes(entity.negativePrototypesBlob)
                            } else emptyList()
                            val cleanPhotoIds = cleanPhotoIdsByPerson[summary.personId]?.takeIf { it.isNotEmpty() }
                                ?: if (verifiedCollageIds.isEmpty()) summary.photoIds else summary.photoIds.filterNotTo(HashSet()) { it in verifiedCollageIds }
                            val petBank = petHeadBanks[summary.personId]
                            FaceClusteringEngine.ClusterCandidate(
                                personId = summary.personId,
                                centroid = centroid,
                                sampleCount = summary.photoCount,
                                isNamed = summary.isNamed,
                                photoIds = cleanPhotoIds,
                                memoryId = entity.memoryId,
                                entityKind = entity.entityKind,
                                ageBand = FaceClusteringEngine.FaceAgeBand.fromStorageKey(entity.ageBand),
                                minPhotoEpochMs = entity.minPhotoEpochMs,
                                maxPhotoEpochMs = entity.maxPhotoEpochMs,
                                prototypes = protos,
                                negativePrototypes = negatives,
                                companionAdultCounts = companionsByPerson[summary.personId].orEmpty(),
                                petHeadCentroid = petBank?.first,
                                petHeadPrototypes = petBank?.second.orEmpty(),
                                embeddingModelVersion = entity.embeddingModelVersion
                            )
                        }
                    )
                }.flowOn(Dispatchers.Default)
            }
        }
        .stateIn(
            scope = viewModelScope,
            started = SharingStarted.WhileSubscribed(5_000L),
            initialValue = emptyList()
        )

    private val photoFilterParamsFlow = combine(
        searchQueryFlow.debounce { q -> if (q.isBlank()) 0L else 60L },
        isSearchActiveFlow,
        activeFilterFlow,
        selectedYearFlow,
        combine(sortModeFlow, showFacePortraitsModeFlow) { sort, facesMode -> sort to facesMode }
    ) { query, searchActive, filter, year, (sort, facesMode) ->
        PersonPhotoViewParams(
            searchQuery = query,
            isSearchActive = searchActive,
            activeFilter = filter,
            selectedYear = year,
            sortMode = sort,
            showFacePortraitsMode = facesMode
        )
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    private val searchEnrichmentFlow = combine(
        extrasRepository.favoriteItemIdsFlow,
        combine(isSearchActiveFlow, searchQueryFlow) { active, q -> active || q.isNotBlank() }
            .distinctUntilChanged()
            .flatMapLatest { needSearch ->
                if (!needSearch) {
                    flowOf(
                        PersonSearchEnrichment(
                            favoriteIds = emptySet(),
                            locationsByItem = emptyMap(),
                            annotationsByItem = emptyMap(),
                            ocrByItem = emptyMap(),
                            smartIndexByItem = emptyMap()
                        )
                    )
                } else {
                    val personSmartIndexFlow = allVisiblePersonsFlow
                        .map { all -> all.firstOrNull { it.personId == personId }?.photoIds.orEmpty() }
                        .distinctUntilChanged()
                        .map { ids -> smartRecognitionManager.getSmartIndexForItems(ids) }
                    combine(
                        extrasRepository.cachedLocationsMapFlow,
                        extrasRepository.mediaAnnotationsFlow,
                        extrasRepository.ocrTextMapFlow,
                        personSmartIndexFlow
                    ) { locs, anns, ocrs, smartMap ->
                        PersonSearchEnrichment(emptySet(), locs, anns, ocrs, smartMap)
                    }
                }
            }
    ) { favs, searchOnly ->
        searchOnly.copy(favoriteIds = favs)
    }.flowOn(Dispatchers.Default)

    private val resolvedPhotosFlow = combine(
        personContentFlow,
        photoFilterParamsFlow,
        selectedCompanionIdFlow,
        searchEnrichmentFlow
    ) { content, params, companionId, enrich ->
        val activeCompanion = companionId?.let { cid ->
            content.frequentCompanions.firstOrNull { it.personId == cid }
        }
        val base = if (activeCompanion != null) {
            content.basePhotos.filter { it.id in activeCompanion.photoIds }
        } else {
            content.basePhotos
        }
        val effectiveContent = if (activeCompanion != null) {
            content.copy(basePhotos = base, selectedCompanion = activeCompanion)
        } else {
            content
        }
        val favIds = enrich.favoriteIds
        val soloCount = base.count { it.id in effectiveContent.soloPhotoIds }
        val favoritesCount = base.count { it.id in favIds }
        val videosCount = base.count { it.isVideo }
        val cameosCount = base.count { it.id in effectiveContent.cameoPhotoIds }
        val effectiveYear = params.selectedYear?.takeIf { it in effectiveContent.availableYears }

        val cal = Calendar.getInstance()
        fun yearOf(item: MediaItem): Int {
            if (item.createdTimeEpochMs <= 0L) return -1
            cal.timeInMillis = item.createdTimeEpochMs
            return cal.get(Calendar.YEAR)
        }

        val structurallyFiltered = base.filter { item ->
            val passFilter = when (params.activeFilter) {
                PersonPhotoFilter.ALL -> true
                PersonPhotoFilter.SOLO -> item.id in content.soloPhotoIds
                PersonPhotoFilter.FAVORITES -> item.id in favIds
                PersonPhotoFilter.VIDEOS -> item.isVideo
                PersonPhotoFilter.CAMEOS -> item.id in content.cameoPhotoIds
            }
            if (!passFilter) return@filter false
            if (effectiveYear != null && yearOf(item) != effectiveYear) return@filter false
            true
        }

        val hasSemanticEmbeddings = smartRecognitionManager.isSemanticSearchAvailable &&
            base.any { SemanticEmbeddingCodec.isValidEmbeddingDim(enrich.smartIndexByItem[it.id]?.semanticEmbeddingBlob?.size ?: 0) }

        val rawQuery = params.searchQuery.trim()
        val searched = if (rawQuery.isEmpty()) {
            structurallyFiltered
        } else {
            val parsed = SemanticEmbeddingCodec.parsePersonAndSceneQuery(rawQuery, emptyList())
            val hasParsedScope = parsed.excludePeople ||
                parsed.yearFilter != null ||
                parsed.negatedSceneTerms.isNotEmpty()
            val negTermVecs: List<Pair<String, FloatArray>> = if (hasSemanticEmbeddings && parsed.negatedSceneTerms.isNotEmpty()) {
                parsed.negatedSceneTerms.mapNotNull { term ->
                    smartRecognitionManager.encodeSemanticQuery(term)?.let { term to it }
                }
            } else {
                emptyList()
            }
            val excludedTerms = parsed.negatedSceneTerms.map { SearchTerm(it) }
            val scopedCandidates = if (hasParsedScope) {
                structurallyFiltered.filter { item ->
                    if (parsed.excludePeople && item.id !in content.soloPhotoIds) return@filter false
                    if (parsed.yearFilter != null && yearOf(item) != parsed.yearFilter) return@filter false
                    val loc = enrich.locationsByItem[item.id]
                    val ann = enrich.annotationsByItem[item.id]
                    val ocr = enrich.ocrByItem[item.id]
                    val smart = enrich.smartIndexByItem[item.id]
                    val names = content.peopleNamesByItem[item.id]
                    for (negTerm in excludedTerms) {
                        if (scorePersonPhotoToken(item, loc, ann, ocr, smart, names, negTerm).first > 0f) {
                            return@filter false
                        }
                    }
                    val blob = smart?.semanticEmbeddingBlob
                    if (blob != null && negTermVecs.isNotEmpty()) {
                        for ((negTerm, nv) in negTermVecs) {
                            if (blob.size == nv.size) {
                                val visThresh = SemanticEmbeddingCodec.minimumMatchScore(negTerm, embeddingDim = nv.size)
                                if (SemanticEmbeddingCodec.scoreQueryAgainstInt8(nv, blob) >= visThresh) {
                                    return@filter false
                                }
                            }
                        }
                    }
                    true
                }
            } else {
                structurallyFiltered
            }

            val sceneQuery = if (hasParsedScope) parsed.remainingSceneQuery else rawQuery
            val effectiveTokens = sceneQuery.split(Regex("\\s+")).map { it.removePrefix("#").trim() }.filter { it.isNotEmpty() }
            if (hasParsedScope && effectiveTokens.isEmpty()) {
                scopedCandidates
            } else {
                val terms = effectiveTokens.map { SearchTerm(it) }
                val lexicalScored = ArrayList<Pair<MediaItem, Float>>(32)
                val exactStructuralIds = HashSet<String>(32)
                val allTokenMatches = ArrayList<MediaItem>(32)
                for (item in scopedCandidates) {
                    val loc = enrich.locationsByItem[item.id]
                    val ann = enrich.annotationsByItem[item.id]
                    val ocr = enrich.ocrByItem[item.id]
                    val smart = enrich.smartIndexByItem[item.id]
                    val names = content.peopleNamesByItem[item.id]
                    var matchedCount = 0
                    var structuralCount = 0
                    var scoreSum = 0f
                    for (tok in terms) {
                        val (w, isStructural) = scorePersonPhotoToken(item, loc, ann, ocr, smart, names, tok)
                        if (w > 0f) {
                            matchedCount++
                            if (isStructural) structuralCount++
                            scoreSum += w
                        }
                    }
                    if (matchedCount == effectiveTokens.size) {
                        allTokenMatches.add(item)
                        lexicalScored.add(item to (scoreSum * 1.5f))
                        if (structuralCount == effectiveTokens.size) exactStructuralIds.add(item.id)
                    } else if (matchedCount > 0 && hasSemanticEmbeddings && effectiveTokens.size >= 2) {
                        lexicalScored.add(item to scoreSum)
                    }
                }
                if (hasSemanticEmbeddings && sceneQuery.length >= 2 && scopedCandidates.isNotEmpty()) {
                    val queryVec = smartRecognitionManager.encodeSemanticQuery(sceneQuery)
                    if (queryVec != null) {
                        val blobsById = HashMap<String, ByteArray>(scopedCandidates.size)
                        for (item in scopedCandidates) {
                            val blob = enrich.smartIndexByItem[item.id]?.semanticEmbeddingBlob
                            if (blob != null && blob.size == queryVec.size) {
                                blobsById[item.id] = blob
                            }
                        }
                        val libraryBlobs = HashMap<String, ByteArray>(enrich.smartIndexByItem.size)
                        for ((id, entry) in enrich.smartIndexByItem) {
                            if (entry.semanticEmbeddingBlob.size == queryVec.size) {
                                libraryBlobs[id] = entry.semanticEmbeddingBlob
                            }
                        }
                        val negVecs = negTermVecs.map { it.second }
                        val conjParts = SemanticEmbeddingCodec.splitConjunctionQuery(sceneQuery)
                        val conjVecs = if (conjParts.size >= 2) {
                            conjParts.mapNotNull { part -> smartRecognitionManager.encodeSemanticQuery(part) }
                        } else {
                            emptyList()
                        }
                        val hubness = smartRecognitionManager.getSemanticHubnessBaselines(libraryBlobs)
                        val semanticRanked = SemanticEmbeddingCodec.rankMatches(
                            queryNorm = queryVec,
                            photoBlobs = blobsById,
                            rawQuery = sceneQuery,
                            hubnessBaselines = hubness,
                            negativeQueryVecs = negVecs,
                            conjunctionQueryVecs = conjVecs
                        )
                        if (semanticRanked.isNotEmpty()) {
                            val visualIds = semanticRanked.keys.toList()
                            val itemById = scopedCandidates.associateBy { it.id }
                            val visualSet = semanticRanked.keys
                            val allTokenSet = allTokenMatches.mapTo(HashSet(allTokenMatches.size * 2)) { it.id }
                            val qualifiedLexicalIds = lexicalScored
                                .filter { (it.first.id in allTokenSet) || (it.first.id in visualSet) }
                                .sortedByDescending { it.second }
                                .map { it.first.id }
                            val fusedIds = SemanticEmbeddingCodec.fuseWeightedRrf(
                                lexicalRankedIds = qualifiedLexicalIds,
                                visualRankedIds = visualIds,
                                exactStructuralIds = exactStructuralIds
                            )
                            fusedIds.mapNotNull { itemById[it] }
                        } else allTokenMatches
                    } else allTokenMatches
                } else allTokenMatches
            }
        }

        val sortedPhotos = when (params.sortMode) {
            PersonPhotoSort.NEWEST -> if (rawQuery.isNotEmpty()) searched else searched.sortedByDescending { it.createdTimeEpochMs }
            PersonPhotoSort.OLDEST -> searched.sortedBy { it.createdTimeEpochMs }
            PersonPhotoSort.BEST_SHOTS -> searched.sortedWith(
                compareByDescending<MediaItem> { item ->
                    (if (item.id in favIds) 0.35f else 0f) + (content.bestQualityByItem[item.id] ?: 0.4f)
                }.thenByDescending { it.createdTimeEpochMs }
            )
        }

        val highlightStory = content.person?.let { p ->
            buildHighlightStory(
                person = p,
                basePhotos = base,
                favoriteIds = favIds,
                soloPhotoIds = content.soloPhotoIds,
                bestQualityByItem = content.bestQualityByItem
            )
        }

        ResolvedPersonPhotos(
            content = effectiveContent,
            params = params.copy(selectedYear = effectiveYear),
            photos = sortedPhotos,
            soloCount = soloCount,
            favoritesCount = favoritesCount,
            videosCount = videosCount,
            cameosCount = cameosCount,
            isSemanticSearchReady = hasSemanticEmbeddings,
            highlightStory = highlightStory
        )
    }.flowOn(Dispatchers.Default)

    private val folderSuggestionsFlow = combine(
        personContentFlow.map { it.person to it.folderMergeSuggestions },
        smartRecognitionManager.handledMergePairKeysFlow,
        smartRecognitionManager.rejectedMergePairsFlow,
        smartRecognitionManager.inFlightMergePersonIdsFlow
    ) { (cur, rawFolder), handled, rejected, inFlight ->
        val blockedKeys = if (rejected.isEmpty()) handled else handled + rejected
        val updated = folderMergeQueueStateRef.updateAndGet { prev ->
            PeopleReviewQueueStabilizer.advanceMergeQueue(
                previous = prev,
                fresh = rawFolder,
                handledKeys = blockedKeys,
                keyOf = { FaceClusteringEngine.canonicalPairKey(it.target.personId, it.source.personId) },
                secondaryKeyOf = { it.memoryPairKey },
                isBlocked = {
                    cur == null || it.target.personId in inFlight || it.source.personId in inFlight
                }
            )
        }
        updated.items
    }.flowOn(Dispatchers.Default).onStart {
        val blockedKeys = smartRecognitionManager.handledMergePairKeysFlow.value +
            smartRecognitionManager.rejectedMergePairsFlow.value
        val inFlightIds = smartRecognitionManager.inFlightMergePersonIdsFlow.value
        val cached = folderMergeQueueStateRef.get().items.filterNot { item ->
            val primaryKey = FaceClusteringEngine.canonicalPairKey(item.target.personId, item.source.personId)
            primaryKey in blockedKeys ||
                (item.memoryPairKey != null && item.memoryPairKey in blockedKeys) ||
                item.target.personId in inFlightIds ||
                item.source.personId in inFlightIds
        }
        emit(cached)
    }

    private val interactionFlow = combine(
        selectedIdsFlow,
        isExportingFlow,
        exportProgressFlow,
        infoSheetFlow,
        combine(
            combine(pendingShareFlow, snackbarFlow, mergedAwayFlow) { share, snack, merged ->
                Triple(share, snack, merged)
            },
            combine(
                possibleMatchesFlow,
                possibleMatchesDismissedFlow,
                folderDeckStateFlow.map { it.activeItems }
            ) { possible, dismissed, folderSuggs ->
                Triple(possible, dismissed, folderSuggs)
            },
            combine(
                uncertainFacesFlow,
                uncertainFacesDismissedFlow,
                isFindingMorePhotosFlow,
                isCheckingFollowUpReviewsFlow,
                combine(reviewSheetHadPositiveMutationFlow, reviewSheetFollowUpRoundFlow) { pos, rnd -> pos to rnd }
            ) { unc, uncDis, finding, checkingFollowUp, (hadPos, round) ->
                UncertainAndFollowUpSlice(unc, uncDis, finding, checkingFollowUp, hadPos, round)
            }
        ) { (share, snack, merged), (possible, dismissed, folderSuggs), uncSlice ->
            PossibleInteractionExtras(
                pendingShareUris = share,
                snackbarMessage = snack,
                mergedAway = merged,
                possibleMatches = possible,
                possibleMatchesDismissed = dismissed,
                folderMergeSuggestions = folderSuggs,
                uncertainFaces = uncSlice.uncertainFaces,
                uncertainFacesDismissed = uncSlice.uncertainFacesDismissed,
                isFindingMorePhotos = uncSlice.isFindingMorePhotos,
                isCheckingFollowUpReviews = uncSlice.isCheckingFollowUpReviews,
                reviewSheetHadPositiveMutation = uncSlice.hadPositiveMutation,
                reviewSheetFollowUpRound = uncSlice.followUpRound
            )
        }
    ) { sel, exp, prog, info, extras ->
        PersonDetailInteraction(
            selectedIds = sel,
            isExporting = exp,
            exportProgressText = prog,
            info = info,
            pendingShareUris = extras.pendingShareUris,
            snackbarMessage = extras.snackbarMessage,
            mergedAway = extras.mergedAway,
            possibleMatches = extras.possibleMatches,
            possibleMatchesDismissed = extras.possibleMatchesDismissed,
            folderMergeSuggestions = extras.folderMergeSuggestions,
            uncertainFaces = extras.uncertainFaces,
            uncertainFacesDismissed = extras.uncertainFacesDismissed,
            isFindingMorePhotos = extras.isFindingMorePhotos,
            isCheckingFollowUpReviews = extras.isCheckingFollowUpReviews,
            reviewSheetHadPositiveMutation = extras.reviewSheetHadPositiveMutation,
            reviewSheetFollowUpRound = extras.reviewSheetFollowUpRound
        )
    }

    init {
        viewModelScope.launch(Dispatchers.Default) {
            var initialPossibleLoaded = false
            combine(
                allVisiblePersonsFlow
                    .map { list ->
                        val p = list.firstOrNull { it.personId == personId }
                        Triple(
                            p != null,
                            p?.photoCount ?: 0,
                            (p?.isNamed ?: false) || (p?.isFavorite ?: false)
                        )
                    }
                    .distinctUntilChanged(),
                visibleMediaIndexFlow,
                smartRecognitionManager.progress.map { it.isIndexing }.distinctUntilChanged(),
                possibleMatchesRefreshTick
            ) { meta, mediaById, isIndexing, tick ->
                Triple(meta, mediaById, isIndexing to tick)
            }
                .debounce { (_, _, scanAndTick) ->
                    when {
                        !initialPossibleLoaded -> if (hadWarmPossibleMatchesCache) 600L else 0L
                        scanAndTick.second > 0 -> 60L
                        else -> 450L
                    }
                }
                .collectLatest { (meta, mediaById, scanAndTick) ->
                    if (isPossibleMatchesSheetOpenFlow.value || isUnifiedReviewSheetOpenFlow.value) {
                        return@collectLatest
                    }
                    val (hasLoadedPerson, photoCount, isNamedOrFav) = meta
                    val (isIndexing, tick) = scanAndTick
                    if (!hasLoadedPerson || mediaById.isEmpty()) {
                        // Do not wipe a warm possible-matches list during transient cold stream loading!
                        if (initialPossibleLoaded && mediaById.isEmpty()) {
                            possibleMatchesFlow.value = emptyList()
                        }
                        return@collectLatest
                    }
                    if (photoCount < 2 && !isNamedOrFav) {
                        possibleMatchesFlow.value = emptyList()
                        initialPossibleLoaded = true
                        return@collectLatest
                    }
                    if (isIndexing && tick == 0 && initialPossibleLoaded && possibleMatchesFlow.value.isNotEmpty()) {
                        return@collectLatest
                    }
                    val raw = runCatching {
                        smartRecognitionManager.getPossibleMatchesForPerson(
                            personId = personId,
                            visibleItemIds = mediaById.keys,
                            maxResults = 20
                        )
                    }.getOrDefault(emptyList())
                    // Re-check AFTER the async DB/LVFace query completes so an in-flight refresh NEVER
                    // wipes or replaces cards right after the user tapped the Possible Matches banner!
                    if (isPossibleMatchesSheetOpenFlow.value || isUnifiedReviewSheetOpenFlow.value) {
                        return@collectLatest
                    }
                    val freshUi = raw.mapNotNull { m ->
                        val item = mediaById[m.itemId] ?: return@mapNotNull null
                        PossibleFaceMatchUi(
                            faceId = m.faceId,
                            item = item,
                            cropPath = m.cropPath,
                            similarity = m.similarity,
                            bboxLeft = m.bboxLeft,
                            bboxTop = m.bboxTop,
                            bboxRight = m.bboxRight,
                            bboxBottom = m.bboxBottom,
                            sourcePersonId = m.sourcePersonId
                        )
                    }
                    possibleMatchesFlow.update { current ->
                        val allHandled = handledPossibleFaceIdsFlow.value +
                            smartRecognitionManager.handledPossiblePromptKeysFlow.value
                        PeopleReviewQueueStabilizer.stabilizeQueue(
                            fresh = freshUi,
                            previousOrderKeys = current.map { it.faceId },
                            pinnedKey = current.firstOrNull()?.faceId,
                            handledKeys = allHandled,
                            keyOf = { it.faceId },
                            isBlocked = { m ->
                                "${personId}_${m.faceId}" in allHandled ||
                                    "face_${m.faceId}" in allHandled ||
                                    "photo_${personId}_${m.item.id}" in allHandled
                            }
                        )
                    }
                    initialPossibleLoaded = true
                }
        }
        viewModelScope.launch(Dispatchers.Default) {
            var initialUncertainLoaded = false
            combine(
                allVisiblePersonsFlow
                    .map { list -> list.firstOrNull { it.personId == personId }?.photoCount ?: 0 }
                    .distinctUntilChanged(),
                visibleMediaIndexFlow,
                smartRecognitionManager.progress.map { it.isIndexing }.distinctUntilChanged(),
                uncertainRefreshTick
            ) { count, mediaById, isIndexing, tick ->
                Triple(count, mediaById, isIndexing to tick)
            }
                .debounce { (_, _, scanAndTick) ->
                    when {
                        !initialUncertainLoaded -> if (hadWarmUncertainFacesCache) 600L else 0L
                        scanAndTick.second > 0 -> 60L
                        else -> 450L
                    }
                }
                .collectLatest { (photoCount, mediaById, scanAndTick) ->
                    if (isUncertainFacesSheetOpenFlow.value || isUnifiedReviewSheetOpenFlow.value) {
                        return@collectLatest
                    }
                    val (isIndexing, tick) = scanAndTick
                    if (photoCount < 4 || mediaById.isEmpty()) {
                        uncertainFacesFlow.value = emptyList()
                        initialUncertainLoaded = true
                        return@collectLatest
                    }
                    if (isIndexing && tick == 0 && initialUncertainLoaded && uncertainFacesFlow.value.isNotEmpty()) {
                        return@collectLatest
                    }
                    val raw = runCatching {
                        smartRecognitionManager.getUncertainFacesForPerson(
                            personId = personId,
                            visibleItemIds = mediaById.keys,
                            maxResults = 20
                        )
                    }.getOrDefault(emptyList())
                    if (isUncertainFacesSheetOpenFlow.value || isUnifiedReviewSheetOpenFlow.value) {
                        return@collectLatest
                    }
                    val freshUncertain = raw.mapNotNull { m ->
                        val item = mediaById[m.itemId] ?: return@mapNotNull null
                        UncertainFaceMatchUi(
                            faceId = m.faceId,
                            item = item,
                            cropPath = m.cropPath,
                            similarity = m.similarity,
                            bboxLeft = m.bboxLeft,
                            bboxTop = m.bboxTop,
                            bboxRight = m.bboxRight,
                            bboxBottom = m.bboxBottom
                        )
                    }
                    uncertainFacesFlow.update { current ->
                        PeopleReviewQueueStabilizer.stabilizeQueue(
                            fresh = freshUncertain,
                            previousOrderKeys = current.map { it.faceId },
                            pinnedKey = current.firstOrNull()?.faceId,
                            handledKeys = handledUncertainFaceIdsFlow.value,
                            keyOf = { it.faceId }
                        )
                    }
                    initialUncertainLoaded = true
                }
        }
        viewModelScope.launch(Dispatchers.Default) {
            combine(
                folderSuggestionsFlow,
                folderDeckEpochFlow,
                smartRecognitionManager.handledMergePairKeysFlow,
                smartRecognitionManager.rejectedMergePairsFlow,
                smartRecognitionManager.inFlightMergePersonIdsFlow
            ) { live, _, handled, rejected, inFlight ->
                Triple(live, handled + rejected, inFlight)
            }.collectLatest { (live, blockedKeys, inFlight) ->
                fun keyOf(item: PersonMergeSuggestionUi): String =
                    FaceClusteringEngine.canonicalPairKey(item.target.personId, item.source.personId)
                fun isInvalid(item: PersonMergeSuggestionUi): Boolean {
                    val pk = keyOf(item)
                    return pk in blockedKeys ||
                        (item.memoryPairKey != null && item.memoryPairKey in blockedKeys) ||
                        item.target.personId in inFlight ||
                        item.source.personId in inFlight
                }
                val validLive = live.filter { item ->
                    (item.target.personId == personId || item.source.personId == personId) && !isInvalid(item)
                }
                latestLiveFolderSuggestionsRef.set(validLive)
                folderDeckStateFlow.update { state ->
                    val updated = PeopleReviewDeckEngine.onLiveCandidatesUpdated(
                        state = state,
                        liveCandidates = live,
                        keyOf = ::keyOf,
                        isInvalidated = ::isInvalid
                    )
                    if (updated.activeItems.isNotEmpty()) {
                        val existingKeys = updated.activeItems.mapTo(HashSet()) { keyOf(it) }
                        val extras = validLive.filter { keyOf(it) !in existingKeys }
                        if (extras.isEmpty()) updated
                        else updated.copy(activeItems = updated.activeItems + extras, batchCompleted = false)
                    } else if (updated.batchCompleted && validLive.isNotEmpty()) {
                        updated.copy(activeItems = validLive, batchCompleted = false)
                    } else {
                        updated
                    }
                }
            }
        }
    }

    private fun flushDetailDeferredSweeps() {
        smartRecognitionManager.flushDeferredReviewSweepsAsync {
            possibleMatchesRefreshTick.update { it + 1 }
        }
    }

    fun setUnifiedReviewSheetOpen(open: Boolean) {
        val wasOpen = isUnifiedReviewSheetOpenFlow.value
        isUnifiedReviewSheetOpenFlow.value = open
        isPossibleMatchesSheetOpenFlow.value = open
        isUncertainFacesSheetOpenFlow.value = open
        if (open && !wasOpen) {
            reviewSheetHadPositiveMutationFlow.value = false
            reviewSheetFollowUpRoundFlow.value = 0
            isCheckingFollowUpReviewsFlow.value = false
        } else if (wasOpen && !open) {
            isCheckingFollowUpReviewsFlow.value = false
            if (smartRecognitionManager.hasPendingDeferredReviewSweeps()) {
                smartRecognitionManager.flushDeferredReviewSweepsAsync {
                    uncertainRefreshTick.update { it + 1 }
                    possibleMatchesRefreshTick.update { it + 1 }
                }
            }
        }
    }

    /**
     * Called automatically inside the open unified review sheet when the user finishes the last
     * card after confirming/merging/keeping at least one item: waits for deferred active-learning
     * sweeps and immediately queries newly unlocked follow-up matches in-sheet so they flow
     * back-to-back instead of popping up after the user closes or navigates back!
     */
    fun checkFollowUpReviewsInSheet() {
        if (isCheckingFollowUpReviewsFlow.value) return
        val hadPositive = reviewSheetHadPositiveMutationFlow.value ||
            smartRecognitionManager.hasPendingDeferredReviewSweeps()
        val round = reviewSheetFollowUpRoundFlow.value
        if (!PersonReviewQueueMath.shouldRunInSheetFollowUp(0, hadPositive, round)) {
            return
        }
        reviewSheetHadPositiveMutationFlow.value = false
        reviewSheetFollowUpRoundFlow.value = round + 1
        isCheckingFollowUpReviewsFlow.value = true
        viewModelScope.launch(Dispatchers.Default) {
            try {
                smartRecognitionManager.awaitPendingReviewFlushAndSweeps()
                val mediaById = visibleMediaIndexFlow.value
                val currentPerson = smartRecognitionManager.computeVisiblePersonsSync(
                    visibleIds = mediaById.keys,
                    includeHidden = true,
                    includeSinglePhotoPets = true
                ).firstOrNull { it.personId == personId }
                if (currentPerson != null && !currentPerson.isHidden && mediaById.isNotEmpty()) {
                    if (currentPerson.photoCount >= 2 || currentPerson.isNamed || currentPerson.isFavorite) {
                        val rawPossible = runCatching {
                            smartRecognitionManager.getPossibleMatchesForPerson(
                                personId = personId,
                                visibleItemIds = mediaById.keys,
                                maxResults = 20
                            )
                        }.getOrDefault(emptyList())
                        val freshUi = rawPossible.mapNotNull { m ->
                            val item = mediaById[m.itemId] ?: return@mapNotNull null
                            PossibleFaceMatchUi(
                                faceId = m.faceId,
                                item = item,
                                cropPath = m.cropPath,
                                similarity = m.similarity,
                                bboxLeft = m.bboxLeft,
                                bboxTop = m.bboxTop,
                                bboxRight = m.bboxRight,
                                bboxBottom = m.bboxBottom,
                                sourcePersonId = m.sourcePersonId
                            )
                        }
                        possibleMatchesFlow.update { current ->
                            val allHandled = handledPossibleFaceIdsFlow.value +
                                smartRecognitionManager.handledPossiblePromptKeysFlow.value
                            PeopleReviewQueueStabilizer.stabilizeQueue(
                                fresh = freshUi,
                                previousOrderKeys = current.map { it.faceId },
                                pinnedKey = current.firstOrNull()?.faceId,
                                handledKeys = allHandled,
                                keyOf = { it.faceId },
                                isBlocked = { m ->
                                    "${personId}_${m.faceId}" in allHandled ||
                                        "face_${m.faceId}" in allHandled ||
                                        "photo_${personId}_${m.item.id}" in allHandled
                                }
                            )
                        }
                        if (possibleMatchesFlow.value.isNotEmpty()) {
                            possibleMatchesDismissedFlow.value = false
                        }
                    }
                    if (currentPerson.photoCount >= 4) {
                        val rawUncertain = runCatching {
                            smartRecognitionManager.getUncertainFacesForPerson(
                                personId = personId,
                                visibleItemIds = mediaById.keys,
                                maxResults = 20
                            )
                        }.getOrDefault(emptyList())
                        val freshUnc = rawUncertain.mapNotNull { m ->
                            val item = mediaById[m.itemId] ?: return@mapNotNull null
                            UncertainFaceMatchUi(
                                faceId = m.faceId,
                                item = item,
                                cropPath = m.cropPath,
                                similarity = m.similarity,
                                bboxLeft = m.bboxLeft,
                                bboxTop = m.bboxTop,
                                bboxRight = m.bboxRight,
                                bboxBottom = m.bboxBottom
                            )
                        }
                        uncertainFacesFlow.update { current ->
                            PeopleReviewQueueStabilizer.stabilizeQueue(
                                fresh = freshUnc,
                                previousOrderKeys = current.map { it.faceId },
                                pinnedKey = current.firstOrNull()?.faceId,
                                handledKeys = handledUncertainFaceIdsFlow.value,
                                keyOf = { it.faceId }
                            )
                        }
                        if (uncertainFacesFlow.value.isNotEmpty()) {
                            uncertainFacesDismissedFlow.value = false
                        }
                    }
                }
                folderDeckEpochFlow.update { it + 1 }
            } finally {
                isCheckingFollowUpReviewsFlow.value = false
            }
        }
    }

    fun dismissAllReviewBanners() {
        possibleMatchesDismissedFlow.value = true
        uncertainFacesDismissedFlow.value = true
    }

    fun setPossibleMatchesSheetOpen(open: Boolean) {
        setUnifiedReviewSheetOpen(open)
    }

    fun setUncertainFacesSheetOpen(open: Boolean) {
        setUnifiedReviewSheetOpen(open)
    }

    fun setCombineSheetOpen(open: Boolean) {
        isCombineSheetOpenFlow.value = open
    }

    fun onLeavePersonDetail() {
        if (smartRecognitionManager.hasPendingDeferredReviewSweeps()) {
            flushDetailDeferredSweeps()
        }
    }

    override fun onCleared() {
        super.onCleared()
        smartRecognitionManager.flushDeferredReviewSweepsAsync()
    }

    val uiState: StateFlow<PersonDetailUiState> = combine(
        resolvedPhotosFlow,
        preferencesManager.preferencesFlow,
        networkMonitor.networkState,
        interactionFlow,
        combineCandidatesFlow
    ) { resolved, prefs, net, inter, combineCandidates ->
        val content = resolved.content
        val params = resolved.params
        // Never let async folderMergeSuggestions strip items out from under an open review sheet
        // (which previously caused tapping "Review" to immediately slam the sheet closed!).
        val activeFolderSourceIds = if (isPossibleMatchesSheetOpenFlow.value && !isUnifiedReviewSheetOpenFlow.value) {
            emptySet()
        } else {
            inter.folderMergeSuggestions.mapTo(HashSet()) { it.source.personId }
        }
        val dedupedPossibleMatches = if (activeFolderSourceIds.isEmpty()) {
            inter.possibleMatches
        } else {
            inter.possibleMatches.filterNot { it.sourcePersonId.isNotBlank() && it.sourcePersonId in activeFolderSourceIds }
        }
        val unifiedReviewQueue = PersonReviewQueueMath.buildUnifiedQueue(
            merges = inter.folderMergeSuggestions,
            possibleMatches = dedupedPossibleMatches,
            uncertainFaces = inter.uncertainFaces,
            includeMerges = true,
            possibleDismissed = if (isUnifiedReviewSheetOpenFlow.value) false else inter.possibleMatchesDismissed,
            uncertainDismissed = if (isUnifiedReviewSheetOpenFlow.value) false else inter.uncertainFacesDismissed
        )
        val canCheckFollowUp = PersonReviewQueueMath.shouldRunInSheetFollowUp(
            remainingCount = 0,
            hadPositiveMutation = inter.reviewSheetHadPositiveMutation ||
                smartRecognitionManager.hasPendingDeferredReviewSweeps(),
            followUpRound = inter.reviewSheetFollowUpRound
        )
        PersonDetailUiState(
            person = content.person,
            photos = resolved.photos,
            allPhotosCount = content.basePhotos.size,
            personFaces = content.faces,
            faceCropByItemId = content.faceCropByItemId,
            otherPersons = content.otherPersons,
            hasAnyCombineCandidate = content.hasAnyCombineCandidate,
            linkableEarlierCandidates = content.linkableEarlier,
            combineCandidates = combineCandidates,
            folderMergeSuggestions = inter.folderMergeSuggestions,
            possibleMatches = dedupedPossibleMatches,
            possibleMatchesDismissed = inter.possibleMatchesDismissed,
            uncertainFaces = inter.uncertainFaces,
            uncertainFacesDismissed = inter.uncertainFacesDismissed,
            unifiedReviewQueue = unifiedReviewQueue,
            isCheckingFollowUpReviews = inter.isCheckingFollowUpReviews,
            canCheckFollowUpReviews = canCheckFollowUp,
            isFindingMorePhotos = inter.isFindingMorePhotos,
            frequentCompanions = content.frequentCompanions,
            selectedCompanion = content.selectedCompanion,
            searchQuery = params.searchQuery,
            isSearchActive = params.isSearchActive,
            isSemanticSearchReady = resolved.isSemanticSearchReady,
            activeFilter = params.activeFilter,
            selectedYear = params.selectedYear,
            availableYears = content.availableYears,
            sortMode = params.sortMode,
            showFacePortraitsMode = params.showFacePortraitsMode,
            soloCount = resolved.soloCount,
            favoritesCount = resolved.favoritesCount,
            videosCount = resolved.videosCount,
            cameosCount = resolved.cameosCount,
            highlightStory = resolved.highlightStory,
            gridColumns = prefs.gridColumns,
            isUnmeteredWifi = net.isUnmeteredWifi || !prefs.wifiOnlyHighRes,
            selectedIds = inter.selectedIds,
            isExporting = inter.isExporting,
            exportProgressText = inter.exportProgressText,
            infoItem = inter.info?.first,
            infoFolderPath = inter.info?.second ?: "Google Drive",
            pendingShareUris = inter.pendingShareUris,
            snackbarMessage = inter.snackbarMessage,
            personRemovedOrMerged = inter.mergedAway
        )
    }.flowOn(Dispatchers.Default).stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5_000L),
        initialValue = initialInstantSnapshot.uiState
    )

    private fun buildInstantInitialSnapshot(networkMonitor: NetworkMonitor): InitialDetailSnapshot {
        val prefs = preferencesManager.latestPreferences
        val net = networkMonitor.networkState.value
        val mediaById = initialVisibleMediaById
        val visibleIds = mediaById.keys
        val allPersons = smartRecognitionManager.computeVisiblePersonsSync(
            visibleIds,
            includeHidden = true,
            includeSinglePhotoPets = true
        )
        val personById = allPersons.associateBy { it.personId }
        val current = personById[personId]
        val others = allPersons.filter { it.personId != personId && !it.isHidden && PeopleViewModel.isPrimaryVisibleGroup(it) }
        // Defer O(C×P) companion intersections & 60k-face scan to personContentFlow on Dispatchers.Default (~3ms)
        // so tapping a person opens on Frame 0 with photos + header + all cached review/audit banners!
        val companions = emptyList<PersonSummary>()
        val photos = if (current != null) {
            current.photoIds.mapNotNull { id -> mediaById[id] }
                .sortedByDescending { it.createdTimeEpochMs }
        } else emptyList()
        val faces = emptyList<LightFaceRow>()
        val faceCropMap = emptyMap<String, String>()

        // Synchronously hydrate cached merge suggestions, possible matches, and uncertain audits
        // so tapping a person with a notification dot reveals every review/audit card at 0ms!
        val blockedMergeKeys = smartRecognitionManager.handledMergePairKeysFlow.value +
            smartRecognitionManager.rejectedMergePairsFlow.value
        val inFlightMergeIds = smartRecognitionManager.inFlightMergePersonIdsFlow.value
        val initialFolderMerges = if (current != null && !current.isHidden) {
            smartRecognitionManager.getCachedMergeHintsForPerson(personId).orEmpty().mapNotNull { h ->
                val otherId = when (personId) {
                    h.targetPersonId -> h.sourcePersonId
                    h.sourcePersonId -> h.targetPersonId
                    else -> return@mapNotNull null
                }
                val pk = FaceClusteringEngine.canonicalPairKey(personId, otherId)
                if (pk in blockedMergeKeys ||
                    (h.memoryPairKey != null && h.memoryPairKey in blockedMergeKeys) ||
                    personId in inFlightMergeIds ||
                    otherId in inFlightMergeIds
                ) {
                    return@mapNotNull null
                }
                val other = personById[otherId] ?: return@mapNotNull null
                if (other.isHidden || other.isPet != current.isPet) return@mapNotNull null
                if (current.isNamed && other.isNamed) return@mapNotNull null
                val detailCollages = smartRecognitionManager.loadVerifiedCollageItemIds()
                if (current.photoIds.any { it !in detailCollages && it in other.photoIds }) return@mapNotNull null
                PersonMergeSuggestionUi(
                    target = current,
                    source = other,
                    similarity = h.similarity,
                    reason = h.reason,
                    memoryPairKey = h.memoryPairKey
                )
            }
        } else {
            emptyList()
        }
        val activeFolderSourceIds = initialFolderMerges.mapTo(HashSet()) { it.source.personId }
        val handledPossible = smartRecognitionManager.handledPossiblePromptKeysFlow.value
        val initialPossible = if (current != null && !current.isHidden &&
            (current.photoCount >= 2 || current.isNamed || current.isFavorite)
        ) {
            smartRecognitionManager.getCachedPossibleMatchesForPerson(personId).orEmpty().mapNotNull { m ->
                val item = mediaById[m.itemId] ?: return@mapNotNull null
                if (m.itemId in current.photoIds) return@mapNotNull null
                if ("${personId}_${m.faceId}" in handledPossible ||
                    "face_${m.faceId}" in handledPossible ||
                    "photo_${personId}_${m.itemId}" in handledPossible
                ) {
                    return@mapNotNull null
                }
                if (m.sourcePersonId.isNotBlank() && m.sourcePersonId in activeFolderSourceIds) {
                    return@mapNotNull null
                }
                PossibleFaceMatchUi(
                    faceId = m.faceId,
                    item = item,
                    cropPath = m.cropPath,
                    similarity = m.similarity,
                    bboxLeft = m.bboxLeft,
                    bboxTop = m.bboxTop,
                    bboxRight = m.bboxRight,
                    bboxBottom = m.bboxBottom,
                    sourcePersonId = m.sourcePersonId
                )
            }
        } else {
            emptyList()
        }
        val initialUncertain = if (current != null && !current.isHidden && current.photoCount >= 4) {
            smartRecognitionManager.getCachedUncertainFacesForPerson(personId).orEmpty().mapNotNull { m ->
                val item = mediaById[m.itemId] ?: return@mapNotNull null
                UncertainFaceMatchUi(
                    faceId = m.faceId,
                    item = item,
                    cropPath = m.cropPath,
                    similarity = m.similarity,
                    bboxLeft = m.bboxLeft,
                    bboxTop = m.bboxTop,
                    bboxRight = m.bboxRight,
                    bboxBottom = m.bboxBottom
                )
            }
        } else {
            emptyList()
        }

        val initialUnifiedQueue = PersonReviewQueueMath.buildUnifiedQueue(
            merges = initialFolderMerges,
            possibleMatches = initialPossible,
            uncertainFaces = initialUncertain
        )
        val initialState = PersonDetailUiState(
            person = current,
            photos = photos,
            allPhotosCount = photos.size,
            personFaces = faces,
            faceCropByItemId = faceCropMap,
            otherPersons = others,
            folderMergeSuggestions = initialFolderMerges,
            possibleMatches = initialPossible,
            uncertainFaces = initialUncertain,
            unifiedReviewQueue = initialUnifiedQueue,
            frequentCompanions = companions,
            gridColumns = prefs.gridColumns,
            isUnmeteredWifi = net.isUnmeteredWifi || !prefs.wifiOnlyHighRes
        )
        return InitialDetailSnapshot(
            uiState = initialState,
            folderMergeSuggestions = initialFolderMerges,
            possibleMatches = initialPossible,
            uncertainFaces = initialUncertain
        )
    }

    fun toggleSearchActive() {
        val next = !isSearchActiveFlow.value
        isSearchActiveFlow.value = next
        if (!next) searchQueryFlow.value = ""
    }

    fun setSearchQuery(query: String) {
        searchQueryFlow.value = query
    }

    fun clearSearch() {
        searchQueryFlow.value = ""
        isSearchActiveFlow.value = false
    }

    fun setActiveFilter(filter: PersonPhotoFilter) {
        activeFilterFlow.value = filter
        selectedIdsFlow.value = emptySet()
    }

    fun toggleYearFilter(year: Int) {
        selectedYearFlow.update { cur -> if (cur == year) null else year }
        selectedIdsFlow.value = emptySet()
    }

    fun cycleSortMode() {
        sortModeFlow.update { cur ->
            when (cur) {
                PersonPhotoSort.NEWEST -> PersonPhotoSort.OLDEST
                PersonPhotoSort.OLDEST -> PersonPhotoSort.BEST_SHOTS
                PersonPhotoSort.BEST_SHOTS -> PersonPhotoSort.NEWEST
            }
        }
    }

    fun toggleFacePortraitsMode() {
        showFacePortraitsModeFlow.update { !it }
    }

    fun resetPhotoFilters() {
        activeFilterFlow.value = PersonPhotoFilter.ALL
        selectedYearFlow.value = null
        searchQueryFlow.value = ""
    }

    fun findMorePhotos(onHasPossibleMatchesToReview: () -> Unit = {}) {
        if (isFindingMorePhotosFlow.value) return
        val label = uiState.value.person?.displayTitle ?: "person"
        viewModelScope.launch {
            isFindingMorePhotosFlow.value = true
            try {
                val added = smartRecognitionManager.findMorePhotosForPerson(personId)
                possibleMatchesDismissedFlow.value = false
                possibleMatchesRefreshTick.update { it + 1 }
                uncertainRefreshTick.update { it + 1 }
                if (added > 0) {
                    snackbarFlow.value = if (added == 1) "Found 1 more photo of $label" else "Found $added more photos of $label"
                } else {
                    // Refresh possible matches synchronously instead of racing the 700ms flow debounce!
                    val mediaById = runCatching { visibleMediaIndexFlow.first() }.getOrDefault(emptyMap())
                    if (mediaById.isNotEmpty()) {
                        val raw = runCatching {
                            smartRecognitionManager.getPossibleMatchesForPerson(
                                personId = personId,
                                visibleItemIds = mediaById.keys,
                                maxResults = 20
                            )
                        }.getOrDefault(emptyList())
                        val freshUi = raw.mapNotNull { m ->
                            val item = mediaById[m.itemId] ?: return@mapNotNull null
                            PossibleFaceMatchUi(
                                faceId = m.faceId,
                                item = item,
                                cropPath = m.cropPath,
                                similarity = m.similarity,
                                bboxLeft = m.bboxLeft,
                                bboxTop = m.bboxTop,
                                bboxRight = m.bboxRight,
                                bboxBottom = m.bboxBottom,
                                sourcePersonId = m.sourcePersonId
                            )
                        }
                        possibleMatchesFlow.update { current ->
                            val allHandled = handledPossibleFaceIdsFlow.value +
                                smartRecognitionManager.handledPossiblePromptKeysFlow.value
                            PeopleReviewQueueStabilizer.stabilizeQueue(
                                fresh = freshUi,
                                previousOrderKeys = current.map { it.faceId },
                                pinnedKey = current.firstOrNull()?.faceId,
                                handledKeys = allHandled,
                                keyOf = { it.faceId },
                                isBlocked = { m ->
                                    "${personId}_${m.faceId}" in allHandled ||
                                        "face_${m.faceId}" in allHandled ||
                                        "photo_${personId}_${m.item.id}" in allHandled
                                }
                            )
                        }
                    }
                    if (possibleMatchesFlow.value.isNotEmpty()) {
                        onHasPossibleMatchesToReview()
                    } else {
                        snackbarFlow.value = "No extra matches found right now"
                    }
                }
            } finally {
                isFindingMorePhotosFlow.value = false
            }
        }
    }

    fun confirmUncertainFace(match: UncertainFaceMatchUi) {
        if (match.faceId in handledUncertainFaceIdsFlow.value) {
            uncertainFacesFlow.update { list -> list.filterNot { it.faceId == match.faceId } }
            return
        }
        handledUncertainFaceIdsFlow.update { it + match.faceId }
        if (isUnifiedReviewSheetOpenFlow.value) {
            reviewSheetHadPositiveMutationFlow.value = true
        }
        val label = uiState.value.person?.displayTitle ?: "person"
        uncertainFacesFlow.update { list -> list.filterNot { it.faceId == match.faceId } }
        smartRecognitionManager.confirmUncertainFaceAsync(personId, match.faceId) { ok ->
            if (ok) {
                if (uncertainFacesFlow.value.isEmpty() && !isUnifiedReviewSheetOpenFlow.value) {
                    uncertainRefreshTick.update { it + 1 }
                }
                snackbarFlow.value = "Confirmed in $label"
            } else {
                handledUncertainFaceIdsFlow.update { it - match.faceId }
                if (!isUnifiedReviewSheetOpenFlow.value) uncertainRefreshTick.update { it + 1 }
                snackbarFlow.value = "Could not save confirmation — please retry"
            }
        }
    }

    fun rejectUncertainFace(match: UncertainFaceMatchUi) {
        if (match.faceId in handledUncertainFaceIdsFlow.value) {
            uncertainFacesFlow.update { list -> list.filterNot { it.faceId == match.faceId } }
            return
        }
        handledUncertainFaceIdsFlow.update { it + match.faceId }
        val label = uiState.value.person?.displayTitle ?: "this person"
        uncertainFacesFlow.update { list -> list.filterNot { it.faceId == match.faceId } }
        smartRecognitionManager.excludeSingleFaceAsync(match.faceId, ownerPersonId = personId) { ok ->
            if (ok) {
                if (uncertainFacesFlow.value.isEmpty() && !isUnifiedReviewSheetOpenFlow.value) {
                    uncertainRefreshTick.update { it + 1 }
                }
                snackbarFlow.value = "Removed from $label"
            } else {
                handledUncertainFaceIdsFlow.update { it - match.faceId }
                if (!isUnifiedReviewSheetOpenFlow.value) uncertainRefreshTick.update { it + 1 }
                snackbarFlow.value = "Could not remove photo — please retry"
            }
        }
    }

    /** Moves a single audited uncertain face directly to another person/pet (or a separate 1-photo group). */
    fun reassignUncertainFace(
        match: UncertainFaceMatchUi,
        targetPersonId: String?,
        newPersonName: String = ""
    ) {
        if (match.faceId in handledUncertainFaceIdsFlow.value) {
            uncertainFacesFlow.update { list -> list.filterNot { it.faceId == match.faceId } }
            return
        }
        handledUncertainFaceIdsFlow.update { it + match.faceId }
        if (isUnifiedReviewSheetOpenFlow.value) {
            reviewSheetHadPositiveMutationFlow.value = true
        }
        uncertainFacesFlow.update { list -> list.filterNot { it.faceId == match.faceId } }
        val ownerLabel = uiState.value.person?.displayTitle ?: "this group"
        val isKeepSeparate = targetPersonId == null && newPersonName.isBlank()
        val targetSummary = targetPersonId?.let { tid -> uiState.value.otherPersons.firstOrNull { it.personId == tid } }
        val destLabel = targetSummary?.displayTitle
            ?: newPersonName.trim().ifBlank { if (uiState.value.person?.isPet == true) "new pet" else "new person" }
        smartRecognitionManager.reassignFaceAsync(
            faceId = match.faceId,
            targetPersonId = targetPersonId,
            newPersonName = newPersonName,
            ownerPersonId = personId
        ) { ok ->
            if (ok) {
                if (uncertainFacesFlow.value.isEmpty() && !isUnifiedReviewSheetOpenFlow.value) {
                    uncertainRefreshTick.update { it + 1 }
                }
                snackbarFlow.value = if (isKeepSeparate) {
                    "Kept separate from $ownerLabel · will group future matches"
                } else {
                    "Moved to $destLabel"
                }
            } else {
                handledUncertainFaceIdsFlow.update { it - match.faceId }
                if (!isUnifiedReviewSheetOpenFlow.value) uncertainRefreshTick.update { it + 1 }
                snackbarFlow.value = "Could not move photo — please retry"
            }
        }
    }

    /**
     * Ranks same-kind people/pets from highest to lowest AI similarity against the face(s) in
     * [photoIds] belonging to the current person (used by "Not [Name]?" reassignment picker).
     */
    suspend fun rankReassignCandidatesForSelectedPhotos(photoIds: Set<String>): List<ReassignCandidateUi> =
        withContext(Dispatchers.Default) {
            val current = uiState.value.person ?: return@withContext emptyList()
            if (photoIds.isEmpty()) return@withContext emptyList()
            val activeFaces = smartRecognitionManager.getActiveFacesForPhotos(photoIds)
            val targetEmbeddings = activeFaces
                .filter { it.personId == personId && it.embeddingBlob.isNotEmpty() }
                .map { FaceClusteringEngine.decodeEmbedding(it.embeddingBlob) }
                .filter { it.isNotEmpty() }
            val alreadyInPhoto = if (photoIds.size == 1) {
                activeFaces.mapNotNullTo(HashSet()) { f -> f.personId?.takeIf { it != personId } }
            } else {
                emptySet()
            }
            rankReassignCandidatesForEmbeddings(
                current = current,
                embeddings = targetEmbeddings,
                alreadyInPhotoIds = alreadyInPhoto
            )
        }

    /** Ranks same-kind people/pets from highest to lowest AI similarity for a single audited face. */
    suspend fun rankReassignCandidatesForFace(faceId: String, itemId: String): List<ReassignCandidateUi> =
        withContext(Dispatchers.Default) {
            val current = uiState.value.person ?: return@withContext emptyList()
            val activeFaces = smartRecognitionManager.getActiveFacesForPhotos(listOf(itemId))
            val targetFace = activeFaces.firstOrNull { it.faceId == faceId }
            val emb = targetFace?.embeddingBlob?.takeIf { it.isNotEmpty() }
                ?.let { FaceClusteringEngine.decodeEmbedding(it) }
                ?.takeIf { it.isNotEmpty() }
            val alreadyInPhoto = activeFaces.mapNotNullTo(HashSet()) { f -> f.personId?.takeIf { it != personId } }
            rankReassignCandidatesForEmbeddings(
                current = current,
                embeddings = listOfNotNull(emb),
                alreadyInPhotoIds = alreadyInPhoto
            )
        }

    private fun rankReassignCandidatesForEmbeddings(
        current: PersonSummary,
        embeddings: List<FloatArray>,
        alreadyInPhotoIds: Set<String>
    ): List<ReassignCandidateUi> = rankReassignCandidatesShared(
        current = current,
        otherPersons = uiState.value.otherPersons,
        allEntities = smartRecognitionManager.allPersonsFlow.value,
        embeddings = embeddings,
        alreadyInPhotoIds = alreadyInPhotoIds
    )

    fun dismissUncertainFacesBanner() {
        uncertainFacesDismissedFlow.value = true
    }

    fun setGridColumns(columns: Int) {
        viewModelScope.launch { preferencesManager.setGridColumns(columns) }
    }

    fun toggleCompanionFilter(companionId: String) {
        selectedCompanionIdFlow.update { cur -> if (cur == companionId) null else companionId }
        selectedIdsFlow.value = emptySet()
    }

    fun clearCompanionFilter() {
        selectedCompanionIdFlow.value = null
    }

    suspend fun findDuplicateNameTarget(name: String): String? =
        smartRecognitionManager.findExistingPersonByName(name, excludePersonId = personId)?.name

    fun renamePerson(newName: String, mergeIfDuplicate: Boolean = false) {
        viewModelScope.launch {
            val clean = newName.trim()
            if (mergeIfDuplicate && clean.isNotEmpty()) {
                val existing = smartRecognitionManager.findExistingPersonByName(
                    name = clean,
                    excludePersonId = personId,
                    isPet = uiState.value.person?.isPet
                )
                if (existing != null) {
                    val res = smartRecognitionManager.mergePersonsWithResult(
                        targetPersonId = existing.personId,
                        sourcePersonIds = listOf(personId),
                        overrideName = existing.name
                    )
                    if (res.mergedSourceCount > 0) {
                        snackbarFlow.value = "Combined with ${existing.name}"
                        mergedAwayFlow.value = true
                    } else {
                        snackbarFlow.value = "People and pets can't be combined together"
                    }
                    return@launch
                }
            }
            val cameosFound = smartRecognitionManager.renamePerson(personId, clean)
            if (clean.isNotEmpty()) {
                possibleMatchesDismissedFlow.value = false
                possibleMatchesRefreshTick.update { it + 1 }
            }
            snackbarFlow.value = when {
                clean.isEmpty() -> "Name cleared"
                cameosFound > 0 -> "Named \"$clean\" · found $cameosFound background ${if (cameosFound == 1) "cameo" else "cameos"}!"
                else -> "Named \"$clean\""
            }
        }
    }

    fun updatePetSpecies(newSpecies: PetRecognitionEngine.PetSpecies) {
        viewModelScope.launch {
            val changed = smartRecognitionManager.updatePetSpecies(personId, newSpecies)
            if (changed) {
                snackbarFlow.value = "Updated pet type to ${newSpecies.displayLabel}"
            }
        }
    }

    /**
     * Atomically applies an optional pet species update BEFORE renaming or combining clusters inside
     * a single sequential coroutine, eliminating any race between `updatePetSpecies` and `mergePersons`!
     */
    fun renamePersonAndOptionalSpecies(
        newName: String,
        newSpecies: PetRecognitionEngine.PetSpecies? = null,
        mergeIfDuplicate: Boolean = false
    ) {
        viewModelScope.launch {
            val speciesChanged = if (newSpecies != null) {
                smartRecognitionManager.updatePetSpecies(personId, newSpecies)
            } else {
                false
            }
            val clean = newName.trim()
            if (mergeIfDuplicate && clean.isNotEmpty()) {
                val existing = smartRecognitionManager.findExistingPersonByName(
                    name = clean,
                    excludePersonId = personId,
                    isPet = uiState.value.person?.isPet
                )
                if (existing != null) {
                    val res = smartRecognitionManager.mergePersonsWithResult(
                        targetPersonId = existing.personId,
                        sourcePersonIds = listOf(personId),
                        overrideName = existing.name
                    )
                    if (res.mergedSourceCount > 0) {
                        snackbarFlow.value = "Combined with ${existing.name}"
                        mergedAwayFlow.value = true
                    } else {
                        snackbarFlow.value = "People and pets can't be combined together"
                    }
                    return@launch
                }
            }
            val cameosFound = smartRecognitionManager.renamePerson(personId, clean)
            if (clean.isNotEmpty()) {
                possibleMatchesDismissedFlow.value = false
                possibleMatchesRefreshTick.update { it + 1 }
            }
            snackbarFlow.value = when {
                clean.isEmpty() && speciesChanged && newSpecies != null -> "Updated pet type to ${newSpecies.displayLabel}"
                clean.isEmpty() -> "Name cleared"
                cameosFound > 0 -> "Named \"$clean\" · found $cameosFound background ${if (cameosFound == 1) "cameo" else "cameos"}!"
                speciesChanged && newSpecies != null -> "Named \"$clean\" (${newSpecies.displayLabel})"
                else -> "Named \"$clean\""
            }
        }
    }

    fun toggleFavorite() {
        viewModelScope.launch { smartRecognitionManager.togglePersonFavorite(personId) }
    }

    fun setHidden(hidden: Boolean) {
        viewModelScope.launch {
            smartRecognitionManager.setPersonHidden(personId, hidden)
            snackbarFlow.value = if (hidden) "Person hidden from People" else "Person restored"
        }
    }

    fun setCoverFace(faceId: String) {
        viewModelScope.launch {
            smartRecognitionManager.setPersonCoverFace(personId, faceId)
            snackbarFlow.value = "Updated profile photo"
        }
    }

    fun confirmPossibleMatch(match: PossibleFaceMatchUi) {
        val faceKey = match.faceId
        val appPromptKey = "${personId}_${match.faceId}"
        val appFaceKey = "face_${match.faceId}"
        val photoKey = "photo_${personId}_${match.item.id}"
        val handled = handledPossibleFaceIdsFlow.value + smartRecognitionManager.handledPossiblePromptKeysFlow.value
        if (faceKey in handled || appPromptKey in handled || appFaceKey in handled || photoKey in handled) {
            possibleMatchesFlow.update { list ->
                list.filterNot {
                    it.faceId == match.faceId ||
                        it.item.id == match.item.id ||
                        (match.sourcePersonId.isNotBlank() && it.sourcePersonId == match.sourcePersonId)
                }
            }
            return
        }
        val label = uiState.value.person?.displayTitle ?: "person"
        val started = smartRecognitionManager.confirmPossibleMatchAsync(
            targetPersonId = personId,
            faceId = match.faceId,
            itemId = match.item.id,
            sourcePersonId = match.sourcePersonId,
            deferActiveLearning = true
        ) { ok ->
            if (ok) {
                snackbarFlow.value = "Added to $label"
            } else {
                handledPossibleFaceIdsFlow.update { it - faceKey - photoKey }
                snackbarFlow.value = "Could not save match — please retry"
                if (!isPossibleMatchesSheetOpenFlow.value) {
                    possibleMatchesRefreshTick.update { it + 1 }
                }
            }
        }
        if (!started) {
            possibleMatchesFlow.update { list ->
                list.filterNot {
                    it.faceId == match.faceId ||
                        it.item.id == match.item.id ||
                        (match.sourcePersonId.isNotBlank() && it.sourcePersonId == match.sourcePersonId)
                }
            }
            return
        }
        handledPossibleFaceIdsFlow.update { it + faceKey + photoKey }
        if (isUnifiedReviewSheetOpenFlow.value) {
            reviewSheetHadPositiveMutationFlow.value = true
        }
        val remaining = possibleMatchesFlow.updateAndGet { list ->
            list.filterNot {
                it.faceId == match.faceId ||
                    it.item.id == match.item.id ||
                    (match.sourcePersonId.isNotBlank() && it.sourcePersonId == match.sourcePersonId)
            }
        }
        if (remaining.isEmpty() && !isPossibleMatchesSheetOpenFlow.value && !isUnifiedReviewSheetOpenFlow.value) {
            flushDetailDeferredSweeps()
        }
    }

    fun rejectPossibleMatch(match: PossibleFaceMatchUi) {
        val appPromptKey = "${personId}_${match.faceId}"
        val handled = handledPossibleFaceIdsFlow.value + smartRecognitionManager.handledPossiblePromptKeysFlow.value
        if (match.faceId in handled || appPromptKey in handled) {
            possibleMatchesFlow.update { list -> list.filterNot { it.faceId == match.faceId } }
            return
        }
        val label = uiState.value.person?.displayTitle ?: "this person"
        val started = smartRecognitionManager.rejectPossibleMatchAsync(
            targetPersonId = personId,
            faceId = match.faceId,
            serializeInReviewQueue = true
        ) { ok ->
            if (ok) {
                snackbarFlow.value = "Marked not $label"
            } else {
                handledPossibleFaceIdsFlow.update { it - match.faceId }
                snackbarFlow.value = "Could not save feedback — please retry"
                if (!isPossibleMatchesSheetOpenFlow.value) {
                    possibleMatchesRefreshTick.update { it + 1 }
                }
            }
        }
        if (!started) {
            possibleMatchesFlow.update { list -> list.filterNot { it.faceId == match.faceId } }
            return
        }
        handledPossibleFaceIdsFlow.update { it + match.faceId }
        val remaining = possibleMatchesFlow.updateAndGet { list -> list.filterNot { it.faceId == match.faceId } }
        if (remaining.isEmpty() && !isPossibleMatchesSheetOpenFlow.value) {
            flushDetailDeferredSweeps()
        }
    }

    fun dismissPossibleMatchesBanner() {
        possibleMatchesDismissedFlow.value = true
    }

    fun acceptFolderMergeSuggestion(suggestion: PersonMergeSuggestionUi) {
        val targetId = suggestion.target.personId
        val sourceId = suggestion.source.personId
        val pairKey = FaceClusteringEngine.canonicalPairKey(targetId, sourceId)
        val extraKeys = listOfNotNull(suggestion.memoryPairKey)
        val label = suggestion.target.displayTitle
        val accepted = smartRecognitionManager.acceptMergeSuggestionAsync(
            targetPersonId = targetId,
            sourcePersonId = sourceId,
            extraPairKeys = extraKeys,
            deferActiveLearning = true
        ) { ok ->
            if (ok) {
                snackbarFlow.value = "Combined into $label"
            } else {
                folderDeckStateFlow.value = PeopleReviewDeckEngine.onResetSession()
                folderDeckEpochFlow.update { it + 1 }
                possibleMatchesRefreshTick.update { it + 1 }
                snackbarFlow.value = "Could not combine — please retry"
            }
        }
        if (!accepted) {
            folderDeckStateFlow.update { state ->
                PeopleReviewDeckEngine.onTapAdvance(
                    state = state,
                    actedKey = pairKey,
                    keyOf = { FaceClusteringEngine.canonicalPairKey(it.target.personId, it.source.personId) }
                )
            }
            return
        }
        if (isUnifiedReviewSheetOpenFlow.value) {
            reviewSheetHadPositiveMutationFlow.value = true
        }
        val combinedPhotoIds = suggestion.target.photoIds + suggestion.source.photoIds
        val updatedTarget = suggestion.target.copy(
            photoIds = combinedPhotoIds,
            photoCount = combinedPhotoIds.size,
            name = suggestion.target.name.ifBlank { suggestion.source.name },
            isFavorite = suggestion.target.isFavorite || suggestion.source.isFavorite
        )
        val detailCollageIds = smartRecognitionManager.loadVerifiedCollageItemIds()
        val nextFolderDeck = folderDeckStateFlow.updateAndGet { state ->
            val advanced = PeopleReviewDeckEngine.onTapAdvance(
                state = state,
                actedKey = pairKey,
                keyOf = { FaceClusteringEngine.canonicalPairKey(it.target.personId, it.source.personId) },
                transformRemaining = { rem ->
                    rem.mapNotNull { item ->
                        val pk = FaceClusteringEngine.canonicalPairKey(item.target.personId, item.source.personId)
                        if (pk == pairKey || (suggestion.memoryPairKey != null && item.memoryPairKey == suggestion.memoryPairKey)) {
                            null
                        } else if (item.source.personId == targetId ||
                            item.source.personId == sourceId ||
                            item.source.photoIds.any { it !in detailCollageIds && it in combinedPhotoIds }
                        ) {
                            null
                        } else {
                            item.copy(target = updatedTarget)
                        }
                    }
                }
            )
            if (advanced.activeItems.isEmpty()) {
                val blocked = smartRecognitionManager.handledMergePairKeysFlow.value +
                    smartRecognitionManager.rejectedMergePairsFlow.value
                val inFlight = smartRecognitionManager.inFlightMergePersonIdsFlow.value
                val remainingLive = latestLiveFolderSuggestionsRef.get().mapNotNull { item ->
                    val pk = FaceClusteringEngine.canonicalPairKey(item.target.personId, item.source.personId)
                    if (pk == pairKey ||
                        pk in blocked ||
                        (suggestion.memoryPairKey != null && item.memoryPairKey == suggestion.memoryPairKey) ||
                        (item.memoryPairKey != null && item.memoryPairKey in blocked) ||
                        item.source.personId == targetId ||
                        item.source.personId == sourceId ||
                        item.source.personId in inFlight ||
                        item.target.personId in inFlight ||
                        item.source.photoIds.any { it !in detailCollageIds && it in combinedPhotoIds }
                    ) null else item.copy(target = updatedTarget)
                }
                if (remainingLive.isNotEmpty()) {
                    advanced.copy(activeItems = remainingLive, batchCompleted = false)
                } else {
                    advanced
                }
            } else {
                advanced
            }
        }
        if (nextFolderDeck.activeItems.isEmpty() && nextFolderDeck.batchCompleted && !isUnifiedReviewSheetOpenFlow.value) {
            flushDetailDeferredSweeps()
        }
    }

    fun dismissFolderMergeSuggestion(suggestion: PersonMergeSuggestionUi) {
        val targetId = suggestion.target.personId
        val sourceId = suggestion.source.personId
        val pairKey = FaceClusteringEngine.canonicalPairKey(targetId, sourceId)
        val handled = smartRecognitionManager.handledMergePairKeysFlow.value
        if (pairKey in handled || (suggestion.memoryPairKey != null && suggestion.memoryPairKey in handled)) {
            folderDeckStateFlow.update { state ->
                PeopleReviewDeckEngine.onTapAdvance(
                    state = state,
                    actedKey = pairKey,
                    keyOf = { FaceClusteringEngine.canonicalPairKey(it.target.personId, it.source.personId) }
                )
            }
            return
        }
        smartRecognitionManager.dismissMergeSuggestion(
            personIdA = targetId,
            personIdB = sourceId,
            extraPairKeys = listOfNotNull(suggestion.memoryPairKey)
        )
        val nextFolderDeck = folderDeckStateFlow.updateAndGet { state ->
            val advanced = PeopleReviewDeckEngine.onTapAdvance(
                state = state,
                actedKey = pairKey,
                keyOf = { FaceClusteringEngine.canonicalPairKey(it.target.personId, it.source.personId) },
                transformRemaining = { rem ->
                    rem.filterNot { item ->
                        val pk = FaceClusteringEngine.canonicalPairKey(item.target.personId, item.source.personId)
                        pk == pairKey || (suggestion.memoryPairKey != null && item.memoryPairKey == suggestion.memoryPairKey)
                    }
                }
            )
            if (advanced.activeItems.isEmpty()) {
                val blocked = smartRecognitionManager.handledMergePairKeysFlow.value +
                    smartRecognitionManager.rejectedMergePairsFlow.value
                val inFlight = smartRecognitionManager.inFlightMergePersonIdsFlow.value
                val remainingLive = latestLiveFolderSuggestionsRef.get().filterNot { item ->
                    val pk = FaceClusteringEngine.canonicalPairKey(item.target.personId, item.source.personId)
                    pk == pairKey ||
                        pk in blocked ||
                        (suggestion.memoryPairKey != null && item.memoryPairKey == suggestion.memoryPairKey) ||
                        (item.memoryPairKey != null && item.memoryPairKey in blocked) ||
                        item.source.personId in inFlight ||
                        item.target.personId in inFlight
                }
                if (remainingLive.isNotEmpty()) {
                    advanced.copy(activeItems = remainingLive, batchCompleted = false)
                } else {
                    advanced
                }
            } else {
                advanced
            }
        }
        if (nextFolderDeck.activeItems.isEmpty() && nextFolderDeck.batchCompleted && !isUnifiedReviewSheetOpenFlow.value) {
            flushDetailDeferredSweeps()
        }
    }

    fun combineWithPersons(otherPersonIds: List<String>) {
        if (otherPersonIds.isEmpty()) return
        val current = uiState.value.person
        val knownOthersById = LinkedHashMap<String, PersonSummary>()
        for (c in uiState.value.combineCandidates) knownOthersById[c.person.personId] = c.person
        for (o in uiState.value.otherPersons) knownOthersById.putIfAbsent(o.personId, o)
        val selectedSummaries = otherPersonIds.mapNotNull { knownOthersById[it] }
        val isCrossAgeMerge = current != null && selectedSummaries.any { it.ageBand != current.ageBand }
        viewModelScope.launch {
            // If viewing an unnamed baby/child (or unnamed misclassified pet) and combining with a
            // single named adult/pet (or a larger named/distinct-species pet), merge INTO that
            // target so it preserves the real name, species, and cover cleanly!
            val singleNamedAdultTarget = if (current != null && current.isYouth && !current.isNamed && selectedSummaries.size == 1) {
                selectedSummaries.first().takeIf { !it.isYouth && it.isNamed }
            } else null
            val singleBetterPetTarget = if (current != null && current.isPet && !current.isNamed && selectedSummaries.size == 1) {
                selectedSummaries.first().takeIf { other ->
                    other.isPet && (other.isNamed || (other.entityKind != current.entityKind && other.photoCount > current.photoCount))
                }
            } else null

            if (singleNamedAdultTarget != null) {
                val res = smartRecognitionManager.mergePersonsWithResult(
                    targetPersonId = singleNamedAdultTarget.personId,
                    sourcePersonIds = listOf(personId),
                    isUserInitiated = true
                )
                if (res.mergedSourceCount > 0) {
                    snackbarFlow.value = "Combined into ${singleNamedAdultTarget.displayTitle} · age templates kept"
                    mergedAwayFlow.value = true
                }
            } else if (singleBetterPetTarget != null) {
                val res = smartRecognitionManager.mergePersonsWithResult(
                    targetPersonId = singleBetterPetTarget.personId,
                    sourcePersonIds = listOf(personId),
                    isUserInitiated = true
                )
                if (res.mergedSourceCount > 0) {
                    snackbarFlow.value = "Combined into ${singleBetterPetTarget.displayTitle}"
                    mergedAwayFlow.value = true
                }
            } else {
                val res = smartRecognitionManager.mergePersonsWithResult(
                    targetPersonId = personId,
                    sourcePersonIds = otherPersonIds,
                    isUserInitiated = true
                )
                if (res.mergedSourceCount > 0) {
                    val kindLabel = if (current?.isPet == true) "pet" else "person"
                    val suffix = if (isCrossAgeMerge) " · age templates kept" else ""
                    snackbarFlow.value = if (res.mergedSourceCount == 1) {
                        "Combined 1 group into this $kindLabel$suffix"
                    } else {
                        "Combined ${res.mergedSourceCount} groups into this $kindLabel$suffix"
                    }
                } else {
                    snackbarFlow.value = "People and pets can't be combined together"
                }
            }
            folderDeckStateFlow.value = PeopleReviewDeckEngine.onResetSession()
            folderDeckEpochFlow.update { it + 1 }
        }
    }

    fun removeSelectedFromPerson() {
        val ids = selectedIdsFlow.value
        if (ids.isEmpty()) return
        val totalBefore = uiState.value.person?.photoIds?.size ?: 0
        viewModelScope.launch {
            smartRecognitionManager.removePhotosFromPerson(personId, ids)
            selectedIdsFlow.value = emptySet()
            val label = if (uiState.value.person?.isPet == true) "pet" else "person"
            snackbarFlow.value = if (ids.size == 1) {
                "Removed 1 photo from this $label"
            } else {
                "Removed ${ids.size} photos from this $label"
            }
            if (totalBefore > 0 && ids.size >= totalBefore) {
                mergedAwayFlow.value = true
            }
        }
    }

    fun reassignSelectedToPerson(
        targetPersonId: String?,
        newPersonName: String = "",
        newEntityKind: String? = null
    ) {
        val ids = selectedIdsFlow.value
        if (ids.isEmpty()) return
        viewModelScope.launch {
            val result = smartRecognitionManager.reassignPhotosFromPerson(
                sourcePersonId = personId,
                photoIds = ids,
                targetPersonId = targetPersonId,
                newPersonName = newPersonName,
                newEntityKind = newEntityKind
            )
            selectedIdsFlow.value = emptySet()
            if (result.movedFaceCount > 0) {
                val countLabel = if (ids.size == 1) "1 photo" else "${ids.size} photos"
                snackbarFlow.value = "Moved $countLabel to ${result.destinationDisplayName}"
                if (result.sourceClusterDeleted) {
                    mergedAwayFlow.value = true
                }
            }
        }
    }

    fun toggleSelection(itemId: String) {
        selectedIdsFlow.update { cur -> if (itemId in cur) cur - itemId else cur + itemId }
    }

    fun setItemSelected(itemId: String, selected: Boolean) {
        selectedIdsFlow.update { cur -> if (selected) cur + itemId else cur - itemId }
    }

    fun setItemsSelectedRange(ids: Set<String>, selected: Boolean) {
        if (ids.isEmpty()) return
        selectedIdsFlow.update { cur -> if (selected) cur + ids else cur - ids }
    }

    fun clearSelection() {
        selectedIdsFlow.value = emptySet()
    }

    /**
     * Loads exact normalized face bounding boxes + crops for the currently selected photos so the
     * "Not this person?" sheet clearly highlights WHICH face in a group photo was detected as
     * this person and shows who else is already tagged in the same photo.
     */
    suspend fun loadSelectedPhotoFaceDetails(photoIds: Set<String>): List<SelectedWrongPersonPhotoInfo> {
        if (photoIds.isEmpty()) return emptyList()
        val state = uiState.value
        val selectedPhotos = state.photos.filter { it.id in photoIds }
        if (selectedPhotos.isEmpty()) return emptyList()

        val allPeopleById = HashMap<String, PersonSummary>().apply {
            state.person?.let { put(it.personId, it) }
            state.otherPersons.forEach { put(it.personId, it) }
        }
        val activeFaces = smartRecognitionManager.getActiveFacesForPhotos(selectedPhotos.map { it.id })
        val facesByItem = activeFaces.groupBy { it.itemId }

        return selectedPhotos.map { photo ->
            val rawFaces = facesByItem[photo.id].orEmpty()
            val annotations = rawFaces.map { face ->
                val pid = face.personId
                val summary = pid?.let { allPeopleById[it] }
                val label = when {
                    summary != null && summary.isNamed -> summary.name
                    pid == personId -> state.person?.displayTitle ?: "This person"
                    summary != null -> summary.displayTitle
                    else -> "Unnamed"
                }
                PhotoFaceAnnotation(
                    faceId = face.faceId,
                    personId = pid,
                    personName = label,
                    isCurrentPerson = pid == personId,
                    bboxLeft = face.bboxLeft,
                    bboxTop = face.bboxTop,
                    bboxRight = face.bboxRight,
                    bboxBottom = face.bboxBottom,
                    cropPath = face.cropPath
                )
            }
            SelectedWrongPersonPhotoInfo(
                photo = photo,
                detectedFacesForCurrentPerson = annotations.filter { it.isCurrentPerson },
                otherFacesInPhoto = annotations.filterNot { it.isCurrentPerson }
            )
        }
    }

    fun shareSelected() {
        val selected = uiState.value.photos.filter { it.id in selectedIdsFlow.value }
        if (selected.isEmpty() || isExportingFlow.value) return
        viewModelScope.launch {
            isExportingFlow.value = true
            exportProgressFlow.value = "Preparing ${selected.size} file(s)…"
            exportMediaUseCase.prepareShareUris(selected) { done, total ->
                exportProgressFlow.value = "Downloading $done / $total"
            }.onSuccess { uris ->
                pendingShareFlow.value = uris
                selectedIdsFlow.value = emptySet()
            }.onFailure { err ->
                snackbarFlow.value = err.message ?: "Failed to prepare share files"
            }
            isExportingFlow.value = false
            exportProgressFlow.value = null
        }
    }

    fun saveSelectedToDevice() {
        val selected = uiState.value.photos.filter { it.id in selectedIdsFlow.value }
        if (selected.isEmpty() || isExportingFlow.value) return
        viewModelScope.launch {
            isExportingFlow.value = true
            exportProgressFlow.value = "Saving ${selected.size} file(s)…"
            exportMediaUseCase.saveToDevice(selected) { done, total ->
                exportProgressFlow.value = "Saving $done / $total"
            }.onSuccess { count ->
                snackbarFlow.value = "Saved $count file(s) to Gallery"
                selectedIdsFlow.value = emptySet()
            }.onFailure { err ->
                snackbarFlow.value = err.message ?: "Save failed"
            }
            isExportingFlow.value = false
            exportProgressFlow.value = null
        }
    }

    fun openSelectedInfo() {
        val firstId = selectedIdsFlow.value.firstOrNull() ?: return
        val item = uiState.value.photos.firstOrNull { it.id == firstId } ?: return
        viewModelScope.launch {
            val path = if (item.isLocal) {
                item.storagePath ?: item.relativePath ?: "On device"
            } else {
                repository.getFolderPathString(item.parentId)
            }
            infoSheetFlow.value = item to path
        }
    }

    fun closeInfoSheet() {
        infoSheetFlow.value = null
    }

    fun consumePendingShare() {
        pendingShareFlow.value = null
    }

    fun showMessage(msg: String) {
        snackbarFlow.value = msg
    }

    fun clearSnackbar() {
        snackbarFlow.value = null
    }

    /**
     * Links one or more childhood / baby / earlier-age clusters with the current person while
     * preserving distinct multi-age facial prototypes so BOTH old baby photos and modern adult
     * photos continue to recognize automatically without smearing each other.
     */
    fun linkEarlierAgeClusters(selectedIds: List<String>) {
        if (selectedIds.isEmpty()) return
        val current = uiState.value.person ?: return
        val selectedSummaries = uiState.value.otherPersons.filter { it.personId in selectedIds }
        viewModelScope.launch {
            // If we're currently viewing an unnamed baby/child and linking to a single named adult,
            // merge this child cluster INTO the named adult so the adult keeps their cover & name!
            val singleNamedAdultTarget = if (current.isYouth && !current.isNamed && selectedSummaries.size == 1) {
                selectedSummaries.first().takeIf { !it.isYouth && it.isNamed }
            } else null

            if (singleNamedAdultTarget != null) {
                smartRecognitionManager.mergePersons(
                    targetPersonId = singleNamedAdultTarget.personId,
                    sourcePersonIds = listOf(personId),
                    isUserInitiated = true
                )
                snackbarFlow.value = "Linked to ${singleNamedAdultTarget.displayTitle} · multi-age templates saved"
                mergedAwayFlow.value = true
            } else {
                smartRecognitionManager.mergePersons(
                    targetPersonId = personId,
                    sourcePersonIds = selectedIds,
                    isUserInitiated = true
                )
                val targetName = current.displayTitle
                snackbarFlow.value = if (selectedIds.size == 1) {
                    "Linked earlier photos to $targetName · multi-age templates saved"
                } else {
                    "Linked ${selectedIds.size} earlier groups to $targetName · multi-age templates saved"
                }
            }
        }
    }

    /** Synchronously resolves visible full photos for inspecting a candidate before linking. */
    fun getPhotosForPerson(target: PersonSummary): List<MediaItem> {
        val blocked = repository.expandBlockedFolderIds(
            extrasRepository.latestLockedAlbumIds + extrasRepository.latestHiddenAlbumIds
        )
        val localById = localMediaRepository.getCachedMediaById()
        val driveById = repository.getCachedMediaById()
        val items = target.photoIds.mapNotNull { id ->
            val item = localById[id] ?: driveById[id]
            if (item != null && item.parentId !in blocked) item else null
        }.sortedByDescending { it.createdTimeEpochMs }
        val coverId = target.coverPhotoId ?: return items
        val coverIdx = items.indexOfFirst { it.id == coverId }
        if (coverIdx <= 0) return items
        return buildList(items.size) {
            add(items[coverIdx])
            for (i in items.indices) if (i != coverIdx) add(items[i])
        }
    }

    private fun scorePersonPhotoToken(
        item: MediaItem,
        loc: PhotoLocationEntity?,
        ann: MediaAnnotationEntity?,
        ocr: PhotoOcrEntity?,
        smart: PhotoSmartIndexEntity?,
        peopleNames: List<String>?,
        term: SearchTerm
    ): Pair<Float, Boolean> {
        var best = 0f
        var isStructural = false
        if (peopleNames != null && peopleNames.any { term.matchesText(it) }) {
            best = maxOf(best, 3.0f); isStructural = true
        }
        if (loc != null && loc.hasLocation &&
            (term.matchesText(loc.city) || term.matchesText(loc.country))
        ) {
            best = maxOf(best, 2.8f); isStructural = true
        }
        if (ann != null && (term.matchesText(ann.tagsCsv) || term.matchesText(ann.note))) {
            best = maxOf(best, 2.6f); isStructural = true
        }
        if (term.matchesText(item.monthYearLabel)) {
            best = maxOf(best, 2.2f); isStructural = true
        }
        if (ocr != null && ocr.hasText && term.matchesText(ocr.extractedText)) {
            best = maxOf(best, 2.0f)
        }
        if (smart != null &&
            term.matchesLabels(smart.labelsCsv, smart.labelSearchTokens)
        ) {
            best = maxOf(best, 1.5f)
        }
        if (term.matchesText(item.name)) {
            best = maxOf(best, 1.0f)
        }
        return best to isStructural
    }

    private fun buildHighlightStory(
        person: PersonSummary,
        basePhotos: List<MediaItem>,
        favoriteIds: Set<String>,
        soloPhotoIds: Set<String>,
        bestQualityByItem: Map<String, Float>
    ): GalleryStory? {
        if (basePhotos.size < 3) return null
        val stills = basePhotos.filterNot { it.isVideo }
        val pool = if (stills.size >= 3) stills else basePhotos
        val picked = pool
            .sortedWith(
                compareByDescending<MediaItem> { item ->
                    val favBonus = if (item.id in favoriteIds) 0.45f else 0f
                    val soloBonus = if (item.id in soloPhotoIds) 0.12f else 0f
                    val q = bestQualityByItem[item.id] ?: 0.45f
                    favBonus + soloBonus + q
                }.thenByDescending { it.createdTimeEpochMs }
            )
            .take(20)
            .sortedBy { it.createdTimeEpochMs }
        if (picked.size < 3) return null
        return GalleryStory(
            id = "person_highlights_${person.personId}",
            title = "${person.displayTitle} Highlights",
            subtitle = "${picked.size} best moments",
            dateRangeLabel = person.yearSpanLabel ?: "",
            daySpanLabel = null,
            category = StoryCategory.FEATURED,
            coverItem = picked.last(),
            items = picked,
            kind = StoryKind.FAVORITES,
            defaultLook = StoryLook.NATURAL,
            badgeLabel = "Highlights"
        )
    }

    private data class PersonDetailContent(
        val person: PersonSummary?,
        val basePhotos: List<MediaItem>,
        val faces: List<LightFaceRow>,
        val bestQualityByItem: Map<String, Float>,
        val faceCropByItemId: Map<String, String>,
        val soloPhotoIds: Set<String>,
        val cameoPhotoIds: Set<String>,
        val peopleNamesByItem: Map<String, List<String>>,
        val availableYears: List<Int>,
        val otherPersons: List<PersonSummary>,
        val hasAnyCombineCandidate: Boolean = false,
        val linkableEarlier: List<LinkableAgeCandidateUi>,
        val combineCandidates: List<CombineCandidateUi>,
        val folderMergeSuggestions: List<PersonMergeSuggestionUi> = emptyList(),
        val frequentCompanions: List<PersonSummary>,
        val selectedCompanion: PersonSummary?
    )

    private data class PersonPhotoViewParams(
        val searchQuery: String,
        val isSearchActive: Boolean,
        val activeFilter: PersonPhotoFilter,
        val selectedYear: Int?,
        val sortMode: PersonPhotoSort,
        val showFacePortraitsMode: Boolean
    )

    private data class PersonSearchEnrichment(
        val favoriteIds: Set<String>,
        val locationsByItem: Map<String, PhotoLocationEntity>,
        val annotationsByItem: Map<String, MediaAnnotationEntity>,
        val ocrByItem: Map<String, PhotoOcrEntity>,
        val smartIndexByItem: Map<String, PhotoSmartIndexEntity>
    )

    private data class ResolvedPersonPhotos(
        val content: PersonDetailContent,
        val params: PersonPhotoViewParams,
        val photos: List<MediaItem>,
        val soloCount: Int,
        val favoritesCount: Int,
        val videosCount: Int,
        val cameosCount: Int,
        val isSemanticSearchReady: Boolean,
        val highlightStory: GalleryStory?
    )

    private data class UncertainAndFollowUpSlice(
        val uncertainFaces: List<UncertainFaceMatchUi>,
        val uncertainFacesDismissed: Boolean,
        val isFindingMorePhotos: Boolean,
        val isCheckingFollowUpReviews: Boolean,
        val hadPositiveMutation: Boolean,
        val followUpRound: Int
    )

    private data class PossibleInteractionExtras(
        val pendingShareUris: List<Uri>?,
        val snackbarMessage: String?,
        val mergedAway: Boolean,
        val possibleMatches: List<PossibleFaceMatchUi>,
        val possibleMatchesDismissed: Boolean,
        val folderMergeSuggestions: List<PersonMergeSuggestionUi>,
        val uncertainFaces: List<UncertainFaceMatchUi>,
        val uncertainFacesDismissed: Boolean,
        val isFindingMorePhotos: Boolean,
        val isCheckingFollowUpReviews: Boolean,
        val reviewSheetHadPositiveMutation: Boolean,
        val reviewSheetFollowUpRound: Int
    )

    private data class PersonDetailInteraction(
        val selectedIds: Set<String>,
        val isExporting: Boolean,
        val exportProgressText: String?,
        val info: Pair<MediaItem, String>?,
        val pendingShareUris: List<Uri>?,
        val snackbarMessage: String?,
        val mergedAway: Boolean,
        val possibleMatches: List<PossibleFaceMatchUi>,
        val possibleMatchesDismissed: Boolean,
        val folderMergeSuggestions: List<PersonMergeSuggestionUi>,
        val uncertainFaces: List<UncertainFaceMatchUi>,
        val uncertainFacesDismissed: Boolean,
        val isFindingMorePhotos: Boolean,
        val isCheckingFollowUpReviews: Boolean,
        val reviewSheetHadPositiveMutation: Boolean,
        val reviewSheetFollowUpRound: Int
    )

    class Factory(
        private val personId: String,
        private val container: AppContainer
    ) : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T = PersonDetailViewModel(
            personId = personId,
            repository = container.galleryRepository,
            localMediaRepository = container.localMediaRepository,
            extrasRepository = container.galleryExtrasRepository,
            smartRecognitionManager = container.smartRecognitionManager,
            preferencesManager = container.preferencesManager,
            exportMediaUseCase = container.exportMediaUseCase,
            networkMonitor = container.networkMonitor
        ) as T
    }
}

/**
 * Shared high-to-low AI combine ranking builder used by both [PersonDetailViewModel] ("Combine with…")
 * and [PeopleViewModel] (single-person Combine dialog), so every combine picker consistently puts
 * the strongest visual AI matches first with clear `% match` badges and never hides any same-kind group.
 */
internal fun buildRankedCombineCandidates(
    current: PersonSummary,
    sameKindOthers: List<PersonSummary>,
    rawPersons: List<PersonClusterEntity>,
    allFaces: List<LightFaceRow>,
    rejectedPairs: Set<String>,
    precomputedCompanionsByPerson: Map<String, Map<String, Int>>? = null,
    precomputedCandidateProvider: ((PersonSummary) -> FaceClusteringEngine.ClusterCandidate?)? = null
): List<CombineCandidateUi> {
    if (sameKindOthers.isEmpty()) return emptyList()
    val entityById = if (precomputedCandidateProvider == null) rawPersons.associateBy { it.personId } else emptyMap()
    val companionsByPerson = precomputedCompanionsByPerson ?: SmartRecognitionManager.computeCompanionAdultCountsByPersonId(
        persons = rawPersons,
        faces = allFaces
    )
    fun toClusterCandidate(summary: PersonSummary): FaceClusteringEngine.ClusterCandidate? {
        precomputedCandidateProvider?.let { return it(summary) }
        val entity = entityById[summary.personId] ?: return null
        val centroid = FaceClusteringEngine.decodeEmbedding(entity.centroidBlob)
        if (centroid.isEmpty()) return null
        val protos = if (entity.prototypesBlob.isNotEmpty()) {
            FaceClusteringEngine.decodePrototypes(entity.prototypesBlob)
        } else emptyList()
        val negatives = if (entity.negativePrototypesBlob.isNotEmpty()) {
            FaceClusteringEngine.decodeNegativePrototypes(entity.negativePrototypesBlob)
        } else emptyList()
        return FaceClusteringEngine.ClusterCandidate(
            personId = summary.personId,
            centroid = centroid,
            sampleCount = summary.photoCount,
            isNamed = summary.isNamed,
            photoIds = summary.photoIds,
            memoryId = entity.memoryId,
            entityKind = entity.entityKind,
            ageBand = FaceClusteringEngine.FaceAgeBand.fromStorageKey(entity.ageBand),
            minPhotoEpochMs = entity.minPhotoEpochMs,
            maxPhotoEpochMs = entity.maxPhotoEpochMs,
            prototypes = protos,
            negativePrototypes = negatives,
            companionAdultCounts = companionsByPerson[summary.personId].orEmpty(),
            embeddingModelVersion = entity.embeddingModelVersion
        )
    }

    val currentCand = toClusterCandidate(current)
    val sameKindById = sameKindOthers.associateBy { it.personId }
    val otherCands = sameKindOthers.mapNotNull(::toClusterCandidate)
    val out = ArrayList<CombineCandidateUi>(sameKindOthers.size)
    val seenIds = HashSet<String>(sameKindOthers.size * 2)

    if (currentCand != null && otherCands.isNotEmpty()) {
        val ranked = FaceClusteringEngine.rankCombineCandidates(
            target = currentCand,
            otherClusters = otherCands,
            rejectedPairs = rejectedPairs
        )
        for (rec in ranked) {
            val summary = sameKindById[rec.personId] ?: continue
            seenIds.add(rec.personId)
            val pct = (rec.visualSimilarity * 100f).toInt().coerceIn(0, 99)
            val ageTag = when {
                summary.isPet -> summary.petSpeciesLabel
                summary.isInfantOrToddler -> "Baby / Toddler"
                summary.isYoungChild -> "Child"
                else -> null
            }
            val parts = buildList {
                if (rec.sharesPhoto) add("Together in photo")
                if (ageTag != null) add(ageTag)
                summary.yearSpanLabel?.let { add(it) }
                if (rec.sharedFamilyCount > 0 && !rec.sharesPhoto) {
                    add(if (current.isPet) "Same owner" else "Same family")
                }
                add(if (summary.photoCount == 1) "1 photo" else "${summary.photoCount} photos")
            }
            out.add(
                CombineCandidateUi(
                    person = summary,
                    visualSimilarity = rec.visualSimilarity,
                    similarityPercent = pct,
                    sharedFamilyCount = rec.sharedFamilyCount,
                    isEarlierEra = rec.isEarlierEra,
                    isYouthCluster = rec.isYouthCluster,
                    sharesPhoto = rec.sharesPhoto,
                    tier = rec.tier,
                    subtitleHint = parts.joinToString(" · ")
                )
            )
        }
    }

    for (extra in sameKindOthers) {
        if (extra.personId in seenIds) continue
        val parts = buildList {
            when {
                extra.isPet -> extra.petSpeciesLabel?.let { add(it) }
                extra.isInfantOrToddler -> add("Baby / Toddler")
                extra.isYoungChild -> add("Child")
            }
            extra.yearSpanLabel?.let { add(it) }
            add(if (extra.photoCount == 1) "1 photo" else "${extra.photoCount} photos")
        }
        out.add(
            CombineCandidateUi(
                person = extra,
                visualSimilarity = 0f,
                similarityPercent = 0,
                sharedFamilyCount = 0,
                isEarlierEra = false,
                isYouthCluster = extra.isYouth,
                sharesPhoto = current.photoIds.isNotEmpty() && extra.photoIds.any { it in current.photoIds },
                tier = FaceClusteringEngine.CombineMatchTier.OTHER,
                subtitleHint = parts.joinToString(" · ")
            )
        )
    }
    return out
}

/**
 * Multi-source AI combine ranker: scores every non-selected existing same-kind person/pet from
 * highest to lowest match against a group of [sources] by evaluating BOTH a sample-weighted
 * virtual combined prototype profile AND each individual selected source (so mixed angles or
 * mixed embedding dims still surface the exact best matching existing person/pet first!).
 */
internal fun buildRankedCombineCandidatesForMultiple(
    sources: List<PersonSummary>,
    sameKindOthers: List<PersonSummary>,
    rawPersons: List<PersonClusterEntity>,
    allFaces: List<LightFaceRow>,
    rejectedPairs: Set<String>
): List<CombineCandidateUi> {
    if (sources.isEmpty() || sameKindOthers.isEmpty()) return emptyList()
    if (sources.size == 1) {
        return buildRankedCombineCandidates(
            current = sources.first(),
            sameKindOthers = sameKindOthers,
            rawPersons = rawPersons,
            allFaces = allFaces,
            rejectedPairs = rejectedPairs
        )
    }
    val entityById = rawPersons.associateBy { it.personId }
    val companionsByPerson = SmartRecognitionManager.computeCompanionAdultCountsByPersonId(
        persons = rawPersons,
        faces = allFaces
    )
    fun toClusterCandidate(summary: PersonSummary): FaceClusteringEngine.ClusterCandidate? {
        val entity = entityById[summary.personId] ?: return null
        val centroid = FaceClusteringEngine.decodeEmbedding(entity.centroidBlob)
        if (centroid.isEmpty()) return null
        val protos = if (entity.prototypesBlob.isNotEmpty()) {
            FaceClusteringEngine.decodePrototypes(entity.prototypesBlob)
        } else emptyList()
        val negatives = if (entity.negativePrototypesBlob.isNotEmpty()) {
            FaceClusteringEngine.decodeNegativePrototypes(entity.negativePrototypesBlob)
        } else emptyList()
        return FaceClusteringEngine.ClusterCandidate(
            personId = summary.personId,
            centroid = centroid,
            sampleCount = summary.photoCount,
            isNamed = summary.isNamed,
            photoIds = summary.photoIds,
            memoryId = entity.memoryId,
            entityKind = entity.entityKind,
            ageBand = FaceClusteringEngine.FaceAgeBand.fromStorageKey(entity.ageBand),
            minPhotoEpochMs = entity.minPhotoEpochMs,
            maxPhotoEpochMs = entity.maxPhotoEpochMs,
            prototypes = protos,
            negativePrototypes = negatives,
            companionAdultCounts = companionsByPerson[summary.personId].orEmpty(),
            embeddingModelVersion = entity.embeddingModelVersion
        )
    }

    val sourceCands = sources.mapNotNull(::toClusterCandidate)
    val sameKindById = sameKindOthers.associateBy { it.personId }
    val otherCands = sameKindOthers.mapNotNull(::toClusterCandidate)
    val unionSourcePhotoIds = sources.flatMapTo(HashSet()) { it.photoIds }
    val isPetGroup = sources.first().isPet

    // Build a virtual combined candidate from the dominant embedding dimension across all selected sources
    val dominantDim = sourceCands.groupingBy { it.centroid.size }.eachCount().maxByOrNull { it.value }?.key
    val compatSources = if (dominantDim != null) sourceCands.filter { it.centroid.size == dominantDim } else emptyList()
    val virtualCombined = if (compatSources.isNotEmpty() && dominantDim != null) {
        val weightedSum = FloatArray(dominantDim)
        for (sc in compatSources) {
            val w = sc.sampleCount.coerceAtLeast(1).toFloat()
            for (d in 0 until dominantDim) weightedSum[d] += sc.centroid[d] * w
        }
        val mergedCentroid = FaceClusteringEngine.l2Normalize(weightedSum)
        val mergedProtos = buildList {
            for (sc in compatSources) {
                if (sc.prototypes.isNotEmpty()) addAll(sc.prototypes)
                else add(FaceClusteringEngine.FacePrototype(sc.centroid, sc.ageBand, sc.minPhotoEpochMs, sc.maxPhotoEpochMs, sc.sampleCount))
            }
        }.take(24)
        val mergedCompanions = HashMap<String, Int>()
        for (sc in compatSources) {
            for ((k, v) in sc.companionAdultCounts) {
                mergedCompanions[k] = (mergedCompanions[k] ?: 0) + v
            }
        }
        val minEpoch = compatSources.mapNotNull { it.minPhotoEpochMs.takeIf { e -> e > 0L } }.minOrNull() ?: 0L
        val maxEpoch = compatSources.mapNotNull { it.maxPhotoEpochMs.takeIf { e -> e > 0L } }.maxOrNull() ?: 0L
        val rep = compatSources.maxBy { it.sampleCount }
        FaceClusteringEngine.ClusterCandidate(
            personId = "__multi_combine__",
            centroid = mergedCentroid,
            sampleCount = compatSources.sumOf { it.sampleCount },
            isNamed = compatSources.any { it.isNamed },
            photoIds = unionSourcePhotoIds,
            memoryId = null,
            entityKind = rep.entityKind,
            ageBand = rep.ageBand,
            minPhotoEpochMs = minEpoch,
            maxPhotoEpochMs = maxEpoch,
            prototypes = mergedProtos,
            negativePrototypes = emptyList(),
            companionAdultCounts = mergedCompanions,
            embeddingModelVersion = compatSources.maxOf { it.embeddingModelVersion }
        )
    } else null

    data class AggRec(
        var bestSim: Float,
        var bestRankScore: Float,
        var bestTier: FaceClusteringEngine.CombineMatchTier,
        var maxSharedFamily: Int,
        var isEarlierEra: Boolean,
        var isYouthCluster: Boolean,
        var sharesPhoto: Boolean,
        var rejectedCount: Int,
        var evalCount: Int
    )

    val byCandidateId = HashMap<String, AggRec>(otherCands.size * 2)
    val queryProfiles = buildList {
        if (virtualCombined != null) add(virtualCombined)
        addAll(sourceCands)
    }
    if (queryProfiles.isNotEmpty() && otherCands.isNotEmpty()) {
        for (query in queryProfiles) {
            val ranked = FaceClusteringEngine.rankCombineCandidates(
                target = query,
                otherClusters = otherCands,
                rejectedPairs = rejectedPairs
            )
            for (rec in ranked) {
                val cur = byCandidateId[rec.personId]
                if (cur == null) {
                    byCandidateId[rec.personId] = AggRec(
                        bestSim = rec.visualSimilarity,
                        bestRankScore = rec.score,
                        bestTier = rec.tier,
                        maxSharedFamily = rec.sharedFamilyCount,
                        isEarlierEra = rec.isEarlierEra,
                        isYouthCluster = rec.isYouthCluster,
                        sharesPhoto = rec.sharesPhoto,
                        rejectedCount = if (rec.isRejected) 1 else 0,
                        evalCount = 1
                    )
                } else {
                    if (rec.visualSimilarity > cur.bestSim) cur.bestSim = rec.visualSimilarity
                    if (rec.score > cur.bestRankScore) cur.bestRankScore = rec.score
                    if (rec.tier.ordinal < cur.bestTier.ordinal) cur.bestTier = rec.tier
                    if (rec.sharedFamilyCount > cur.maxSharedFamily) cur.maxSharedFamily = rec.sharedFamilyCount
                    if (rec.isEarlierEra) cur.isEarlierEra = true
                    if (rec.isYouthCluster) cur.isYouthCluster = true
                    if (rec.sharesPhoto) cur.sharesPhoto = true
                    if (rec.isRejected) cur.rejectedCount++
                    cur.evalCount++
                }
            }
        }
    }

    val out = ArrayList<CombineCandidateUi>(sameKindOthers.size)
    val seenIds = HashSet<String>(sameKindOthers.size * 2)

    val sortedEntries = byCandidateId.entries.sortedWith(
        compareBy<Map.Entry<String, AggRec>> { it.value.rejectedCount >= it.value.evalCount && it.value.evalCount > 0 }
            .thenBy { it.value.bestTier.ordinal }
            .thenByDescending { it.value.bestSim }
            .thenByDescending { it.value.bestRankScore }
            .thenBy { it.value.sharesPhoto }
            .thenByDescending { sameKindById[it.key]?.isNamed == true }
            .thenByDescending { sameKindById[it.key]?.photoCount ?: 0 }
    )
    for ((pid, agg) in sortedEntries) {
        val summary = sameKindById[pid] ?: continue
        seenIds.add(pid)
        val pct = (agg.bestSim * 100f).toInt().coerceIn(0, 99)
        val ageTag = when {
            summary.isPet -> summary.petSpeciesLabel
            summary.isInfantOrToddler -> "Baby / Toddler"
            summary.isYoungChild -> "Child"
            else -> null
        }
        val parts = buildList {
            if (agg.sharesPhoto) add("Together in photo")
            if (ageTag != null) add(ageTag)
            summary.yearSpanLabel?.let { add(it) }
            if (agg.maxSharedFamily > 0 && !agg.sharesPhoto) {
                add(if (isPetGroup) "Same owner" else "Same family")
            }
            add(if (summary.photoCount == 1) "1 photo" else "${summary.photoCount} photos")
        }
        out.add(
            CombineCandidateUi(
                person = summary,
                visualSimilarity = agg.bestSim,
                similarityPercent = pct,
                sharedFamilyCount = agg.maxSharedFamily,
                isEarlierEra = agg.isEarlierEra,
                isYouthCluster = agg.isYouthCluster,
                sharesPhoto = agg.sharesPhoto,
                tier = agg.bestTier,
                subtitleHint = parts.joinToString(" · ")
            )
        )
    }

    for (extra in sameKindOthers) {
        if (extra.personId in seenIds) continue
        val parts = buildList {
            when {
                extra.isPet -> extra.petSpeciesLabel?.let { add(it) }
                extra.isInfantOrToddler -> add("Baby / Toddler")
                extra.isYoungChild -> add("Child")
            }
            extra.yearSpanLabel?.let { add(it) }
            add(if (extra.photoCount == 1) "1 photo" else "${extra.photoCount} photos")
        }
        out.add(
            CombineCandidateUi(
                person = extra,
                visualSimilarity = 0f,
                similarityPercent = 0,
                sharedFamilyCount = 0,
                isEarlierEra = false,
                isYouthCluster = extra.isYouth,
                sharesPhoto = unionSourcePhotoIds.isNotEmpty() && extra.photoIds.any { it in unionSourcePhotoIds },
                tier = FaceClusteringEngine.CombineMatchTier.OTHER,
                subtitleHint = parts.joinToString(" · ")
            )
        )
    }
    return out
}

/**
 * Fast set intersection that always iterates the smaller set and allocates nothing when disjoint
 * (eliminates copying 1,000-element photo sets hundreds of times during PersonDetail companion checks).
 */
internal fun intersectSmallSet(a: Set<String>, b: Set<String>): Set<String> {
    if (a.isEmpty() || b.isEmpty()) return emptySet()
    val small = if (a.size <= b.size) a else b
    val large = if (a.size <= b.size) b else a
    var out: HashSet<String>? = null
    for (id in small) {
        if (id in large) {
            if (out == null) out = HashSet(minOf(small.size, 8))
            out.add(id)
        }
    }
    return out ?: emptySet()
}
