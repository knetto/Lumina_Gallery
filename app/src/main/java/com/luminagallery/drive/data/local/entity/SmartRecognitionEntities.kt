package com.luminagallery.drive.data.local.entity

import androidx.room.ColumnInfo
import androidx.room.Entity
import androidx.room.Index
import androidx.room.PrimaryKey

internal const val UNLINKED_BACKGROUND_FACE_SUFFIX = "_bg_unlinked"
internal const val BODY_ONLY_PERSON_FACE_SUFFIX = "_body_reid"

/**
 * Represents a recognized person cluster (named or unnamed) computed 100% locally on-device.
 */
@Entity(
    tableName = "person_clusters",
    indices = [
        Index(value = ["isHidden"]),
        Index(value = ["isFavorite"]),
        Index(value = ["memoryId"]),
        Index(value = ["coverCropPath"]),
        Index(value = ["isHidden", "entityKind"])
    ]
)
data class PersonClusterEntity(
    @PrimaryKey
    val personId: String,
    val name: String = "",
    val isHidden: Boolean = false,
    val isFavorite: Boolean = false,
    val coverFaceId: String? = null,
    val coverPhotoId: String? = null,
    val coverCropPath: String? = null,
    val centroidBlob: ByteArray,
    val sampleCount: Int = 1,
    val updatedAtEpochMs: Long,
    val memoryId: String? = null,
    val entityKind: String = KIND_HUMAN,
    val ageBand: String = AGE_STANDARD,
    val minPhotoEpochMs: Long = 0L,
    val maxPhotoEpochMs: Long = 0L,
    val prototypesBlob: ByteArray = ByteArray(0),
    val negativePrototypesBlob: ByteArray = ByteArray(0),
    @ColumnInfo(defaultValue = "0")
    val embeddingModelVersion: Int = 0
) {
    val isPet: Boolean get() = entityKind != KIND_HUMAN
    val isInfantOrToddler: Boolean get() = ageBand == AGE_INFANT_OR_TODDLER
    val isYoungChild: Boolean get() = ageBand == AGE_YOUNG_CHILD

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PersonClusterEntity) return false
        return personId == other.personId &&
            name == other.name &&
            isHidden == other.isHidden &&
            isFavorite == other.isFavorite &&
            coverFaceId == other.coverFaceId &&
            coverPhotoId == other.coverPhotoId &&
            coverCropPath == other.coverCropPath &&
            centroidBlob.contentEquals(other.centroidBlob) &&
            sampleCount == other.sampleCount &&
            updatedAtEpochMs == other.updatedAtEpochMs &&
            memoryId == other.memoryId &&
            entityKind == other.entityKind &&
            ageBand == other.ageBand &&
            minPhotoEpochMs == other.minPhotoEpochMs &&
            maxPhotoEpochMs == other.maxPhotoEpochMs &&
            prototypesBlob.contentEquals(other.prototypesBlob) &&
            negativePrototypesBlob.contentEquals(other.negativePrototypesBlob) &&
            embeddingModelVersion == other.embeddingModelVersion
    }

    override fun hashCode(): Int {
        var result = personId.hashCode()
        result = 31 * result + name.hashCode()
        result = 31 * result + isHidden.hashCode()
        result = 31 * result + isFavorite.hashCode()
        result = 31 * result + (coverFaceId?.hashCode() ?: 0)
        result = 31 * result + (coverPhotoId?.hashCode() ?: 0)
        result = 31 * result + (coverCropPath?.hashCode() ?: 0)
        result = 31 * result + centroidBlob.contentHashCode()
        result = 31 * result + sampleCount
        result = 31 * result + updatedAtEpochMs.hashCode()
        result = 31 * result + (memoryId?.hashCode() ?: 0)
        result = 31 * result + entityKind.hashCode()
        result = 31 * result + ageBand.hashCode()
        result = 31 * result + minPhotoEpochMs.hashCode()
        result = 31 * result + maxPhotoEpochMs.hashCode()
        result = 31 * result + prototypesBlob.contentHashCode()
        result = 31 * result + negativePrototypesBlob.contentHashCode()
        result = 31 * result + embeddingModelVersion
        return result
    }

    companion object {
        const val KIND_HUMAN = "HUMAN"
        const val KIND_PET_DOG = "PET_DOG"
        const val KIND_PET_CAT = "PET_CAT"
        const val KIND_PET_RABBIT = "PET_RABBIT"
        const val KIND_PET_GUINEA_PIG = "PET_GUINEA_PIG"
        const val KIND_PET_SMALL = "PET_SMALL"
        const val KIND_PET_BIRD = "PET_BIRD"
        const val KIND_PET_HORSE = "PET_HORSE"
        const val KIND_PET_REPTILE = "PET_REPTILE"

        val DEFAULT_ENABLED_PET_KINDS: Set<String> = linkedSetOf(
            KIND_PET_DOG,
            KIND_PET_CAT,
            KIND_PET_RABBIT,
            KIND_PET_GUINEA_PIG,
            KIND_PET_SMALL
        )

        val ALL_PET_KINDS: Set<String> = linkedSetOf(
            KIND_PET_DOG,
            KIND_PET_CAT,
            KIND_PET_RABBIT,
            KIND_PET_GUINEA_PIG,
            KIND_PET_SMALL,
            KIND_PET_BIRD,
            KIND_PET_HORSE,
            KIND_PET_REPTILE
        )

        const val AGE_STANDARD = "STANDARD"
        const val AGE_YOUNG_CHILD = "YOUNG_CHILD"
        const val AGE_INFANT_OR_TODDLER = "INFANT_OR_TODDLER"
    }
}

/**
 * Individual face detection inside a local or Google Drive photo with its L2-normalized
 * MobileFaceNet embedding and cropped circular avatar file.
 */
@Entity(
    tableName = "detected_faces",
    indices = [
        Index(value = ["itemId"]),
        Index(value = ["personId"]),
        Index(value = ["personId", "isExcludedByUser"]),
        Index(value = ["itemId", "isExcludedByUser"]),
        Index(value = ["cropPath"]),
        Index(value = ["isExcludedByUser", "personId", "itemId", "qualityScore", "cropPath", "faceId"]),
        Index(value = ["personId", "isExcludedByUser", "qualityScore"]),
        Index(value = ["isExcludedByUser", "photoEpochMs"]),
        Index(value = ["isExcludedByUser", "detectedAtEpochMs"])
    ]
)
data class DetectedFaceEntity(
    @PrimaryKey
    val faceId: String,
    val itemId: String,
    val personId: String?,
    val embeddingBlob: ByteArray,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val qualityScore: Float,
    val cropPath: String?,
    val isExcludedByUser: Boolean = false,
    val detectedAtEpochMs: Long,
    val ageBand: String = PersonClusterEntity.AGE_STANDARD,
    val photoEpochMs: Long = 0L,
    val isUserConfirmed: Boolean = false,
    val isNoDrift: Boolean = false,
    @ColumnInfo(defaultValue = "X''")
    val torsoBlob: ByteArray = ByteArray(0),
    @ColumnInfo(defaultValue = "0")
    val embeddingModelVersion: Int = 0,
    @ColumnInfo(defaultValue = "-1.0")
    val roleProb: Float = -1f
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is DetectedFaceEntity) return false
        return faceId == other.faceId &&
            itemId == other.itemId &&
            personId == other.personId &&
            embeddingBlob.contentEquals(other.embeddingBlob) &&
            bboxLeft == other.bboxLeft &&
            bboxTop == other.bboxTop &&
            bboxRight == other.bboxRight &&
            bboxBottom == other.bboxBottom &&
            qualityScore == other.qualityScore &&
            cropPath == other.cropPath &&
            isExcludedByUser == other.isExcludedByUser &&
            detectedAtEpochMs == other.detectedAtEpochMs &&
            ageBand == other.ageBand &&
            photoEpochMs == other.photoEpochMs &&
            isUserConfirmed == other.isUserConfirmed &&
            isNoDrift == other.isNoDrift &&
            torsoBlob.contentEquals(other.torsoBlob) &&
            embeddingModelVersion == other.embeddingModelVersion &&
            roleProb == other.roleProb
    }

    override fun hashCode(): Int {
        var result = faceId.hashCode()
        result = 31 * result + itemId.hashCode()
        result = 31 * result + (personId?.hashCode() ?: 0)
        result = 31 * result + embeddingBlob.contentHashCode()
        result = 31 * result + bboxLeft.hashCode()
        result = 31 * result + bboxTop.hashCode()
        result = 31 * result + bboxRight.hashCode()
        result = 31 * result + bboxBottom.hashCode()
        result = 31 * result + qualityScore.hashCode()
        result = 31 * result + (cropPath?.hashCode() ?: 0)
        result = 31 * result + isExcludedByUser.hashCode()
        result = 31 * result + detectedAtEpochMs.hashCode()
        result = 31 * result + ageBand.hashCode()
        result = 31 * result + photoEpochMs.hashCode()
        result = 31 * result + isUserConfirmed.hashCode()
        result = 31 * result + isNoDrift.hashCode()
        result = 31 * result + torsoBlob.contentHashCode()
        result = 31 * result + embeddingModelVersion
        result = 31 * result + roleProb.hashCode()
        return result
    }
}

/**
 * Per-photo cache tracking scanned object/scene tags (with bilingual EN+NL search tokens)
 * and face scan completion so each photo is only analyzed once.
 */
@Entity(
    tableName = "photo_smart_index",
    indices = [
        Index(value = ["faceCount"]),
        Index(value = ["isDriveItem"]),
        Index(value = ["faceScanRevision"])
    ]
)
data class PhotoSmartIndexEntity(
    @PrimaryKey
    val itemId: String,
    val dateModifiedMs: Long,
    val faceCount: Int,
    val labelsCsv: String,
    val labelSearchTokens: String,
    val isDriveItem: Boolean,
    val indexedAtEpochMs: Long,
    val semanticEmbeddingBlob: ByteArray = ByteArray(0),
    @ColumnInfo(defaultValue = "0")
    val faceScanRevision: Int = 0
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PhotoSmartIndexEntity) return false
        return itemId == other.itemId &&
            dateModifiedMs == other.dateModifiedMs &&
            faceCount == other.faceCount &&
            labelsCsv == other.labelsCsv &&
            labelSearchTokens == other.labelSearchTokens &&
            isDriveItem == other.isDriveItem &&
            indexedAtEpochMs == other.indexedAtEpochMs &&
            faceScanRevision == other.faceScanRevision &&
            semanticEmbeddingBlob.contentEquals(other.semanticEmbeddingBlob)
    }

    override fun hashCode(): Int {
        var result = itemId.hashCode()
        result = 31 * result + dateModifiedMs.hashCode()
        result = 31 * result + faceCount
        result = 31 * result + labelsCsv.hashCode()
        result = 31 * result + labelSearchTokens.hashCode()
        result = 31 * result + isDriveItem.hashCode()
        result = 31 * result + indexedAtEpochMs.hashCode()
        result = 31 * result + semanticEmbeddingBlob.contentHashCode()
        result = 31 * result + faceScanRevision
        return result
    }
}

/**
 * Durable user-curated person identity (name, favorite, hidden state, custom cover, user-combined
 * flag). Stored separately from the rebuildable AI cluster cache so changing face detectors,
 * embeddings, or thresholds NEVER forgets names or combined people.
 */
@Entity(
    tableName = "saved_person_memory",
    indices = [
        Index(value = ["name"])
    ]
)
data class SavedPersonMemoryEntity(
    @PrimaryKey
    val memoryId: String,
    val name: String = "",
    val isFavorite: Boolean = false,
    val isHidden: Boolean = false,
    val isUserMerged: Boolean = false,
    val coverItemId: String? = null,
    val coverBboxLeft: Float? = null,
    val coverBboxTop: Float? = null,
    val coverBboxRight: Float? = null,
    val coverBboxBottom: Float? = null,
    val updatedAtEpochMs: Long,
    val entityKind: String = PersonClusterEntity.KIND_HUMAN,
    val negativePrototypesBlob: ByteArray = ByteArray(0)
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is SavedPersonMemoryEntity) return false
        return memoryId == other.memoryId &&
            name == other.name &&
            isFavorite == other.isFavorite &&
            isHidden == other.isHidden &&
            isUserMerged == other.isUserMerged &&
            coverItemId == other.coverItemId &&
            coverBboxLeft == other.coverBboxLeft &&
            coverBboxTop == other.coverBboxTop &&
            coverBboxRight == other.coverBboxRight &&
            coverBboxBottom == other.coverBboxBottom &&
            updatedAtEpochMs == other.updatedAtEpochMs &&
            entityKind == other.entityKind &&
            negativePrototypesBlob.contentEquals(other.negativePrototypesBlob)
    }

    override fun hashCode(): Int {
        var result = memoryId.hashCode()
        result = 31 * result + name.hashCode()
        result = 31 * result + isFavorite.hashCode()
        result = 31 * result + isHidden.hashCode()
        result = 31 * result + isUserMerged.hashCode()
        result = 31 * result + (coverItemId?.hashCode() ?: 0)
        result = 31 * result + (coverBboxLeft?.hashCode() ?: 0)
        result = 31 * result + (coverBboxTop?.hashCode() ?: 0)
        result = 31 * result + (coverBboxRight?.hashCode() ?: 0)
        result = 31 * result + (coverBboxBottom?.hashCode() ?: 0)
        result = 31 * result + updatedAtEpochMs.hashCode()
        result = 31 * result + entityKind.hashCode()
        result = 31 * result + negativePrototypesBlob.contentHashCode()
        return result
    }
}

/**
 * Durable face-location anchor linking a specific face box inside a photo (`itemId` + normalized
 * bounding box) to a [SavedPersonMemoryEntity]. Supports both positive anchors (so named and
 * user-combined groups automatically re-attach & re-merge after any AI rebuild) and negative
 * exclusion anchors (so removed wrong faces stay excluded forever).
 */
@Entity(
    tableName = "saved_person_anchors",
    indices = [
        Index(value = ["memoryId"]),
        Index(value = ["itemId"]),
        Index(value = ["memoryId", "isExcluded"])
    ]
)
data class SavedPersonAnchorEntity(
    @PrimaryKey
    val anchorId: String,
    val memoryId: String,
    val itemId: String,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val originGroupId: String,
    val isUserAssigned: Boolean = false,
    val isExcluded: Boolean = false,
    val qualityScore: Float = 0.5f,
    val updatedAtEpochMs: Long
)

/**
 * Durable record of two remembered people the user explicitly marked as "Not the same person",
 * surviving AI rebuilds so they are never auto-merged or suggested together again.
 */
@Entity(
    tableName = "saved_rejected_merges",
    indices = [
        Index(value = ["memoryIdA"]),
        Index(value = ["memoryIdB"])
    ]
)
data class SavedRejectedMergeEntity(
    @PrimaryKey
    val pairKey: String,
    val memoryIdA: String,
    val memoryIdB: String,
    val createdAtEpochMs: Long
)

/**
 * Durable on-device Global "Not a Face" Teaching Bank entry: stores the exact visual signature
 * of a poster, figurine, statue, mannequin, or hair-blob hallucination the user explicitly marked
 * as "Not a real person · Ignore similar", suppressing recurring false detections across the
 * library while staying 100% transparent and reversible from Settings.
 */
@Entity(
    tableName = "ignored_face_signatures",
    indices = [
        Index(value = ["entityKind"]),
        Index(value = ["createdAtEpochMs"])
    ]
)
data class IgnoredFaceSignatureEntity(
    @PrimaryKey
    val signatureId: String,
    val embeddingBlob: ByteArray,
    val semanticBlob: ByteArray = ByteArray(0),
    val entityKind: String = PersonClusterEntity.KIND_HUMAN,
    val label: String = "",
    val cropPath: String? = null,
    val matchCount: Int = 1,
    val createdAtEpochMs: Long
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is IgnoredFaceSignatureEntity) return false
        return signatureId == other.signatureId &&
            embeddingBlob.contentEquals(other.embeddingBlob) &&
            semanticBlob.contentEquals(other.semanticBlob) &&
            entityKind == other.entityKind &&
            label == other.label &&
            cropPath == other.cropPath &&
            matchCount == other.matchCount &&
            createdAtEpochMs == other.createdAtEpochMs
    }

    override fun hashCode(): Int {
        var result = signatureId.hashCode()
        result = 31 * result + embeddingBlob.contentHashCode()
        result = 31 * result + semanticBlob.contentHashCode()
        result = 31 * result + entityKind.hashCode()
        result = 31 * result + label.hashCode()
        result = 31 * result + (cropPath?.hashCode() ?: 0)
        result = 31 * result + matchCount
        result = 31 * result + createdAtEpochMs.hashCode()
        return result
    }
}

/**
 * Silent on-device sighting memory for readable, sharp background faces (`BACKGROUND_PASSERBY`)
 * that did not match any Named person during scan. Never spawns unnamed clusters or clutters the
 * Viewer; the instant the user gives a person a name, matching background sightings are promoted
 * automatically into `detected_faces` so named friends & family show up in background cameos too!
 */
@Entity(
    tableName = "background_face_memory",
    indices = [
        Index(value = ["itemId"]),
        Index(value = ["photoEpochMs"]),
        Index(value = ["detectedAtEpochMs"]),
        Index(value = ["qualityScore"]),
        Index(value = ["qualityScore", "bgFaceId"])
    ]
)
data class BackgroundFaceMemoryEntity(
    @PrimaryKey
    val bgFaceId: String,
    val itemId: String,
    val embeddingBlob: ByteArray,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val qualityScore: Float,
    val ageBand: String = PersonClusterEntity.AGE_STANDARD,
    val photoEpochMs: Long = 0L,
    val detectedAtEpochMs: Long,
    @ColumnInfo(defaultValue = "X''")
    val torsoBlob: ByteArray = ByteArray(0),
    @ColumnInfo(defaultValue = "0")
    val embeddingModelVersion: Int = 0
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BackgroundFaceMemoryEntity) return false
        return bgFaceId == other.bgFaceId &&
            itemId == other.itemId &&
            embeddingBlob.contentEquals(other.embeddingBlob) &&
            bboxLeft == other.bboxLeft &&
            bboxTop == other.bboxTop &&
            bboxRight == other.bboxRight &&
            bboxBottom == other.bboxBottom &&
            qualityScore == other.qualityScore &&
            ageBand == other.ageBand &&
            photoEpochMs == other.photoEpochMs &&
            detectedAtEpochMs == other.detectedAtEpochMs &&
            torsoBlob.contentEquals(other.torsoBlob) &&
            embeddingModelVersion == other.embeddingModelVersion
    }

    override fun hashCode(): Int {
        var result = bgFaceId.hashCode()
        result = 31 * result + itemId.hashCode()
        result = 31 * result + embeddingBlob.contentHashCode()
        result = 31 * result + bboxLeft.hashCode()
        result = 31 * result + bboxTop.hashCode()
        result = 31 * result + bboxRight.hashCode()
        result = 31 * result + bboxBottom.hashCode()
        result = 31 * result + qualityScore.hashCode()
        result = 31 * result + ageBand.hashCode()
        result = 31 * result + photoEpochMs.hashCode()
        result = 31 * result + detectedAtEpochMs.hashCode()
        result = 31 * result + torsoBlob.contentHashCode()
        result = 31 * result + embeddingModelVersion
        return result
    }
}

/**
 * Deferred Pass-2 review queue for multi-person / ambiguous photos awaiting optional on-device
 * `Qwen3.5-2B` Set-of-Mark role reasoning while the device is cool and (by default) charging.
 */
@Entity(
    tableName = "pending_vlm_role_reviews",
    indices = [
        Index(value = ["status", "photoEpochMs"]),
        Index(value = ["albumId", "photoEpochMs"]),
        Index(value = ["status", "updatedAtEpochMs"])
    ]
)
data class PendingVlmRoleReviewEntity(
    @PrimaryKey
    val itemId: String,
    val photoEpochMs: Long = 0L,
    val albumId: String = "",
    val dHash64: Long = 0L,
    val isDriveItem: Boolean = false,
    val payloadJson: String,
    /** See `QwenRoleReasonerCore.STATUS_*`: 0 pending, 1 reviewed, 2 skipped, 3/4 failed once/twice, 5 needs Wi-Fi */
    val status: Int = 0,
    val updatedAtEpochMs: Long
)
