package com.luminagallery.drive.data.local.dao

import androidx.room.Dao
import androidx.room.Query
import androidx.room.Upsert
import com.luminagallery.drive.data.local.entity.BackgroundFaceMemoryEntity
import com.luminagallery.drive.data.local.entity.DetectedFaceEntity
import com.luminagallery.drive.data.local.entity.IgnoredFaceSignatureEntity
import com.luminagallery.drive.data.local.entity.PendingVlmRoleReviewEntity
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.PhotoSmartIndexEntity
import com.luminagallery.drive.data.local.entity.SavedPersonAnchorEntity
import com.luminagallery.drive.data.local.entity.SavedPersonMemoryEntity
import com.luminagallery.drive.data.local.entity.SavedRejectedMergeEntity
import com.luminagallery.drive.data.local.entity.UNLINKED_BACKGROUND_FACE_SUFFIX
import kotlinx.coroutines.flow.Flow

data class IndexedItemStampRow(
    val itemId: String,
    val dateModifiedMs: Long,
    val isDriveItem: Boolean
)

data class ClusterFaceRow(
    val faceId: String,
    val itemId: String,
    val personId: String,
    val qualityScore: Float,
    val photoEpochMs: Long,
    val ageBand: String,
    val embeddingSize: Int,
    val isNoDrift: Boolean = false,
    val torsoBlob: ByteArray = ByteArray(0),
    val isUserConfirmed: Boolean = false
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is ClusterFaceRow) return false
        return faceId == other.faceId &&
            itemId == other.itemId &&
            personId == other.personId &&
            qualityScore == other.qualityScore &&
            photoEpochMs == other.photoEpochMs &&
            ageBand == other.ageBand &&
            embeddingSize == other.embeddingSize &&
            isNoDrift == other.isNoDrift &&
            isUserConfirmed == other.isUserConfirmed &&
            torsoBlob.contentEquals(other.torsoBlob)
    }

    override fun hashCode(): Int {
        var result = faceId.hashCode()
        result = 31 * result + itemId.hashCode()
        result = 31 * result + personId.hashCode()
        result = 31 * result + qualityScore.hashCode()
        result = 31 * result + photoEpochMs.hashCode()
        result = 31 * result + ageBand.hashCode()
        result = 31 * result + embeddingSize
        result = 31 * result + isNoDrift.hashCode()
        result = 31 * result + isUserConfirmed.hashCode()
        result = 31 * result + torsoBlob.contentHashCode()
        return result
    }
}

data class FaceEmbeddingRow(val faceId: String, val embeddingBlob: ByteArray)

// Queue preparation only needs geometry and flags. Avoid materializing identity and search vectors.
data class ReviewFaceRow(
    val itemId: String, val faceId: String, val personId: String?, val photoEpochMs: Long,
    val isExcludedByUser: Boolean, val isUserConfirmed: Boolean, val qualityScore: Float,
    val bboxLeft: Float, val bboxTop: Float, val bboxRight: Float, val bboxBottom: Float,
    val roleProb: Float = -1f
)

data class ReviewBackgroundRow(
    val itemId: String, val bgFaceId: String, val photoEpochMs: Long, val qualityScore: Float,
    val bboxLeft: Float, val bboxTop: Float, val bboxRight: Float, val bboxBottom: Float
)

data class UncertainAuditFaceRow(
    val faceId: String,
    val itemId: String,
    val personId: String?,
    val embeddingBlob: ByteArray,
    val qualityScore: Float,
    val isUserConfirmed: Boolean,
    val cropPath: String?,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val ageBand: String
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is UncertainAuditFaceRow) return false
        return faceId == other.faceId &&
            itemId == other.itemId &&
            personId == other.personId &&
            embeddingBlob.contentEquals(other.embeddingBlob) &&
            qualityScore == other.qualityScore &&
            isUserConfirmed == other.isUserConfirmed &&
            cropPath == other.cropPath &&
            bboxLeft == other.bboxLeft &&
            bboxTop == other.bboxTop &&
            bboxRight == other.bboxRight &&
            bboxBottom == other.bboxBottom &&
            ageBand == other.ageBand
    }

    override fun hashCode(): Int {
        var result = faceId.hashCode()
        result = 31 * result + itemId.hashCode()
        result = 31 * result + (personId?.hashCode() ?: 0)
        result = 31 * result + embeddingBlob.contentHashCode()
        result = 31 * result + qualityScore.hashCode()
        result = 31 * result + isUserConfirmed.hashCode()
        result = 31 * result + (cropPath?.hashCode() ?: 0)
        result = 31 * result + bboxLeft.hashCode()
        result = 31 * result + bboxTop.hashCode()
        result = 31 * result + bboxRight.hashCode()
        result = 31 * result + bboxBottom.hashCode()
        result = 31 * result + ageBand.hashCode()
        return result
    }
}

data class ReviewIndexRow(val itemId: String, val isDriveItem: Boolean, val labelsCsv: String)

data class FaceBoxRow(
    val itemId: String,
    val faceId: String,
    val personId: String?,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val isExcludedByUser: Boolean
)

data class EventParticipant(val itemId: String, val personId: String, val photoEpochMs: Long)

data class RecoveryFrameRow(
    val itemId: String, val dateModifiedMs: Long, val faceCount: Int, val petCount: Int,
    val faceScanRevision: Int, val labelsCsv: String
)

data class ChildFaceLocation(
    val itemId: String,
    val photoEpochMs: Long,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float
)

/**
 * Lightweight face projection omitting the 768-byte `embeddingBlob` so People, PersonDetail,
 * Search, and Viewer load 10–20× faster with near-zero SQLite / GC overhead.
 */
data class LightFaceRow(
    val faceId: String,
    val itemId: String,
    val personId: String?,
    val qualityScore: Float,
    val cropPath: String?
)

data class FaceBoxPruneRow(
    val faceId: String,
    val itemId: String,
    val personId: String?,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val cropPath: String?
)

/** Lightweight face row for memory reconciliation & avatar migration (omits 2 KB `embeddingBlob`). */
data class FaceReconcileRow(
    val faceId: String,
    val itemId: String,
    val personId: String?,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val qualityScore: Float,
    val cropPath: String?
)

data class SemanticEmbeddingRow(
    val itemId: String,
    val semanticEmbeddingBlob: ByteArray
)

data class SmartIndexMetaRow(
    val itemId: String,
    val dateModifiedMs: Long,
    val faceCount: Int,
    val labelsCsv: String,
    val labelSearchTokens: String,
    val isDriveItem: Boolean,
    val indexedAtEpochMs: Long
)

data class ExcludedFaceBoxRow(
    val faceId: String,
    val itemId: String,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float
)

data class AuditFaceRow(
    val faceId: String,
    val itemId: String,
    val personId: String?,
    val bboxLeft: Float,
    val bboxTop: Float,
    val bboxRight: Float,
    val bboxBottom: Float,
    val qualityScore: Float,
    val ageBand: String,
    val photoEpochMs: Long,
    val isNoDrift: Boolean,
    val hasBodyEmb: Boolean,
    val embeddingModelVersion: Int
)

data class ItemCountRow(
    val itemId: String,
    val count: Int
)

@Dao
interface SmartRecognitionDao {

    // Person clusters
    @Query("SELECT * FROM person_clusters ORDER BY isFavorite DESC, CASE WHEN name != '' THEN 0 ELSE 1 END ASC, sampleCount DESC, name COLLATE NOCASE ASC")
    fun observeAllPersons(): Flow<List<PersonClusterEntity>>

    @Query("SELECT COUNT(*) FROM person_clusters")
    fun observePersonTableTicks(): Flow<Int>

    @Query("SELECT * FROM person_clusters ORDER BY isFavorite DESC, CASE WHEN name != '' THEN 0 ELSE 1 END ASC, sampleCount DESC, name COLLATE NOCASE ASC")
    suspend fun getAllPersonsSorted(): List<PersonClusterEntity>

    @Query("SELECT * FROM person_clusters")
    suspend fun getAllPersons(): List<PersonClusterEntity>

    @Query("SELECT * FROM person_clusters WHERE personId = :personId LIMIT 1")
    suspend fun getPersonById(personId: String): PersonClusterEntity?

    @Query("SELECT * FROM person_clusters WHERE personId = :personId LIMIT 1")
    fun observePersonById(personId: String): Flow<PersonClusterEntity?>

    @Upsert
    suspend fun upsertPerson(person: PersonClusterEntity)

    @Upsert
    suspend fun upsertPersons(persons: List<PersonClusterEntity>)

    @Query("UPDATE person_clusters SET name = :name, updatedAtEpochMs = :updatedAt WHERE personId = :personId")
    suspend fun renamePerson(personId: String, name: String, updatedAt: Long)

    @Query("UPDATE person_clusters SET isHidden = :hidden, updatedAtEpochMs = :updatedAt WHERE personId = :personId")
    suspend fun setPersonHidden(personId: String, hidden: Boolean, updatedAt: Long)

    @Query("UPDATE person_clusters SET isFavorite = :favorite, updatedAtEpochMs = :updatedAt WHERE personId = :personId")
    suspend fun setPersonFavorite(personId: String, favorite: Boolean, updatedAt: Long)

    @Query("UPDATE person_clusters SET memoryId = :memoryId, updatedAtEpochMs = :updatedAt WHERE personId = :personId")
    suspend fun updatePersonMemoryId(personId: String, memoryId: String?, updatedAt: Long)

    @Query("UPDATE person_clusters SET negativePrototypesBlob = :blob, updatedAtEpochMs = :updatedAt WHERE personId = :personId")
    suspend fun updatePersonNegativePrototypes(personId: String, blob: ByteArray, updatedAt: Long)

    @Query("DELETE FROM person_clusters WHERE personId IN (:personIds)")
    suspend fun deletePersons(personIds: List<String>)

    @Query("DELETE FROM person_clusters")
    suspend fun clearAllPersons()

    // Detected faces
    @Query("SELECT * FROM detected_faces WHERE isExcludedByUser = 0")
    fun observeAllActiveFaces(): Flow<List<DetectedFaceEntity>>

    @Query("SELECT faceId, itemId, personId, qualityScore, cropPath FROM detected_faces WHERE isExcludedByUser = 0")
    fun observeAllActiveLightFaces(): Flow<List<LightFaceRow>>

    @Query("SELECT COUNT(*) FROM detected_faces WHERE isExcludedByUser = 0")
    fun observeActiveFaceTableTicks(): Flow<Int>

    @Query("SELECT faceId, itemId, personId, qualityScore, cropPath FROM detected_faces WHERE isExcludedByUser = 0")
    suspend fun getAllActiveLightFacesSync(): List<LightFaceRow>

    @Query("""
        SELECT face.faceId, face.itemId, face.personId, face.bboxLeft, face.bboxTop,
               face.bboxRight, face.bboxBottom, face.cropPath
        FROM detected_faces AS face
        LEFT JOIN photo_smart_index AS photo ON photo.itemId = face.itemId
        WHERE face.isExcludedByUser = 0 AND COALESCE(photo.faceScanRevision, 0) < :verifiedRevision
    """)
    suspend fun getLegacyActiveFaceBoxesForPrune(verifiedRevision: Int): List<FaceBoxPruneRow>

    @Query("SELECT faceScanRevision FROM photo_smart_index WHERE itemId = :itemId")
    suspend fun getPhotoFaceScanRevision(itemId: String): Int?

    @Query("SELECT faceId, itemId, personId, bboxLeft, bboxTop, bboxRight, bboxBottom, qualityScore, cropPath FROM detected_faces WHERE isExcludedByUser = 0")
    suspend fun getAllActiveFacesForReconcileSync(): List<FaceReconcileRow>

    @Query("""
        SELECT faceId, itemId, personId, bboxLeft, bboxTop, bboxRight, bboxBottom,
               qualityScore, ageBand, photoEpochMs, isNoDrift,
               (length(torsoBlob) > 0) AS hasBodyEmb, embeddingModelVersion
        FROM detected_faces
        WHERE isExcludedByUser = 0
    """)
    suspend fun getAllActiveAuditFaceRowsSync(): List<AuditFaceRow>

    @Query("""
        SELECT f.itemId, f.photoEpochMs, f.bboxLeft, f.bboxTop, f.bboxRight, f.bboxBottom
        FROM detected_faces f JOIN person_clusters p ON p.personId = f.personId
        WHERE f.isExcludedByUser = 0 AND p.isHidden = 0 AND p.entityKind = 'HUMAN'
          AND f.ageBand IN ('INFANT_OR_TODDLER', 'YOUNG_CHILD') AND f.photoEpochMs BETWEEN :start AND :end
        ORDER BY f.itemId, f.qualityScore DESC, f.faceId
    """)
    suspend fun getChildFaceLocations(start: Long = 1L, end: Long = Long.MAX_VALUE): List<ChildFaceLocation>

    @Query("UPDATE detected_faces SET ageBand = :ageBand WHERE personId = :personId AND isExcludedByUser = 0")
    suspend fun updateFacesAgeBandForPerson(personId: String, ageBand: String)

    @Query("SELECT * FROM detected_faces WHERE isExcludedByUser = 0")
    suspend fun getAllActiveFacesSync(): List<DetectedFaceEntity>

    @Query("UPDATE detected_faces SET cropPath = :cropPath WHERE faceId = :faceId")
    suspend fun updateFaceCropPath(faceId: String, cropPath: String)

    @Query("UPDATE person_clusters SET coverCropPath = :cropPath, updatedAtEpochMs = :updatedAt WHERE personId = :personId")
    suspend fun updatePersonCoverCropPath(personId: String, cropPath: String, updatedAt: Long)

    @Query("SELECT * FROM detected_faces WHERE personId = :personId AND isExcludedByUser = 0 ORDER BY qualityScore DESC")
    fun observeFacesForPerson(personId: String): Flow<List<DetectedFaceEntity>>

    @Query("SELECT faceId, itemId, personId, qualityScore, cropPath FROM detected_faces WHERE personId = :personId AND isExcludedByUser = 0 ORDER BY qualityScore DESC")
    fun observeLightFacesForPerson(personId: String): Flow<List<LightFaceRow>>

    @Query("SELECT * FROM detected_faces WHERE personId = :personId AND isExcludedByUser = 0")
    suspend fun getFacesForPerson(personId: String): List<DetectedFaceEntity>

    @Query("SELECT * FROM detected_faces WHERE personId IN (:personIds) AND isExcludedByUser = 0")
    suspend fun getFacesForPersons(personIds: List<String>): List<DetectedFaceEntity>

    @Query("""
        SELECT faceId, itemId, personId, qualityScore, photoEpochMs, ageBand, length(embeddingBlob) AS embeddingSize, isNoDrift, torsoBlob, isUserConfirmed
        FROM detected_faces WHERE personId IN (:personIds) AND isExcludedByUser = 0
    """)
    suspend fun getClusterFaceRows(personIds: List<String>): List<ClusterFaceRow>

    @Query("""
        SELECT faceId, itemId, personId, qualityScore, photoEpochMs, ageBand, length(embeddingBlob) AS embeddingSize, isNoDrift, torsoBlob, isUserConfirmed
        FROM detected_faces
        WHERE personId IS NOT NULL AND isExcludedByUser = 0 AND isNoDrift = 0 AND photoEpochMs > 0 AND length(torsoBlob) >= 32
        ORDER BY photoEpochMs DESC LIMIT :limit
    """)
    suspend fun getRecentTorsoMomentsByPhotoEpoch(limit: Int = 256): List<ClusterFaceRow>

    @Query("""
        SELECT faceId, itemId, personId, qualityScore, photoEpochMs, ageBand, length(embeddingBlob) AS embeddingSize, isNoDrift, torsoBlob, isUserConfirmed
        FROM detected_faces
        WHERE personId IS NOT NULL AND isExcludedByUser = 0 AND isNoDrift = 0 AND photoEpochMs > 0 AND length(torsoBlob) >= 32
        ORDER BY detectedAtEpochMs DESC LIMIT :limit
    """)
    suspend fun getRecentTorsoMomentsByDetectedAt(limit: Int = 256): List<ClusterFaceRow>

    @Query("SELECT faceId, embeddingBlob FROM detected_faces WHERE faceId IN (:faceIds) AND isExcludedByUser = 0")
    suspend fun getFaceEmbeddings(faceIds: List<String>): List<FaceEmbeddingRow>

    @Query("""
        SELECT cropPath FROM detected_faces WHERE cropPath IN (:paths)
        UNION SELECT coverCropPath FROM person_clusters WHERE coverCropPath IN (:paths)
    """)
    suspend fun getReferencedCropPaths(paths: List<String>): List<String>

    @Query("SELECT * FROM detected_faces WHERE itemId = :itemId AND isExcludedByUser = 0")
    fun observeFacesForPhoto(itemId: String): Flow<List<DetectedFaceEntity>>

    @Query(
        "SELECT itemId, faceId, personId, bboxLeft, bboxTop, bboxRight, bboxBottom, isExcludedByUser " +
            "FROM detected_faces WHERE itemId = :itemId AND isExcludedByUser = 0"
    )
    fun observeFaceBoxesForPhoto(itemId: String): Flow<List<FaceBoxRow>>

    @Query(
        "SELECT itemId, faceId, personId, bboxLeft, bboxTop, bboxRight, bboxBottom, isExcludedByUser " +
            "FROM detected_faces WHERE itemId IN (:itemIds)"
    )
    suspend fun getFaceBoxesForPhotos(itemIds: List<String>): List<FaceBoxRow>

    @Query(
        "SELECT cropPath FROM detected_faces " +
            "WHERE personId = :personId AND isExcludedByUser = 0 AND cropPath IS NOT NULL AND cropPath != '' " +
            "ORDER BY qualityScore DESC LIMIT :limit"
    )
    suspend fun getTopCropPathsForPerson(personId: String, limit: Int = 4): List<String>

    @Query("SELECT DISTINCT itemId FROM detected_faces WHERE personId = :personId AND isExcludedByUser = 0")
    suspend fun getItemIdsForPerson(personId: String): List<String>

    @Query("SELECT * FROM detected_faces WHERE itemId IN (:itemIds)")
    suspend fun getFacesForPhotos(itemIds: List<String>): List<DetectedFaceEntity>

    @Query("SELECT * FROM detected_faces WHERE faceId = :faceId LIMIT 1")
    suspend fun getFaceById(faceId: String): DetectedFaceEntity?

    @Query("SELECT * FROM detected_faces WHERE isExcludedByUser = 1 AND personId IS NULL")
    suspend fun getExcludedOrphanFacesSync(): List<DetectedFaceEntity>

    @Query("SELECT * FROM detected_faces WHERE personId IS NULL AND isExcludedByUser = 0 AND faceId GLOB '*$UNLINKED_BACKGROUND_FACE_SUFFIX'")
    suspend fun getUnlinkedActiveFacesSync(): List<DetectedFaceEntity>

    // Only independent, trusted sightings can corroborate an earlier uncertain face.
    @Query("""
        SELECT f.itemId, f.personId, f.photoEpochMs FROM detected_faces f
        JOIN person_clusters p ON p.personId = f.personId
        WHERE p.entityKind = 'HUMAN' AND p.isHidden = 0 AND f.isExcludedByUser = 0
          AND (f.isUserConfirmed = 1 OR (f.isNoDrift = 0 AND f.qualityScore >= 0.45))
          AND f.photoEpochMs > 0
        ORDER BY f.photoEpochMs, f.itemId
    """)
    suspend fun trustedEventParticipants(): List<EventParticipant>

    @Upsert
    suspend fun upsertFaces(faces: List<DetectedFaceEntity>)

    @Query("UPDATE detected_faces SET personId = :targetPersonId WHERE personId IN (:sourcePersonIds) AND isExcludedByUser = 0")
    suspend fun reassignPersonFaces(sourcePersonIds: List<String>, targetPersonId: String)

    @Query("UPDATE detected_faces SET personId = :newPersonId, isExcludedByUser = 0 WHERE faceId = :faceId")
    suspend fun reassignSingleFace(faceId: String, newPersonId: String)

    @Query("UPDATE detected_faces SET isUserConfirmed = 1 WHERE faceId IN (:faceIds)")
    suspend fun markFacesUserConfirmed(faceIds: List<String>)

    @Query("UPDATE detected_faces SET personId = NULL, isExcludedByUser = 1 WHERE faceId = :faceId")
    suspend fun excludeFaceFromPerson(faceId: String)

    @Query("UPDATE detected_faces SET personId = NULL, isExcludedByUser = 1 WHERE itemId IN (:itemIds) AND personId = :personId")
    suspend fun excludePhotosFromPerson(itemIds: List<String>, personId: String)

    @Query("SELECT faceId, itemId, bboxLeft, bboxTop, bboxRight, bboxBottom FROM detected_faces WHERE itemId IN (:itemIds) AND isExcludedByUser = 1")
    suspend fun getExcludedFaceBoxesForPhotos(itemIds: List<String>): List<ExcludedFaceBoxRow>

    @Query("UPDATE detected_faces SET personId = :targetPersonId, isUserConfirmed = :confirmed, isExcludedByUser = 0 WHERE faceId IN (:faceIds)")
    suspend fun reassignFacesToPerson(faceIds: List<String>, targetPersonId: String, confirmed: Boolean = true)

    @Query("UPDATE detected_faces SET personId = NULL, isExcludedByUser = 1 WHERE faceId IN (:faceIds)")
    suspend fun excludeFacesByIds(faceIds: List<String>)

    @Query("DELETE FROM detected_faces WHERE faceId IN (:faceIds)")
    suspend fun deleteFacesByIds(faceIds: List<String>)

    @Query("DELETE FROM detected_faces WHERE itemId IN (:itemIds)")
    suspend fun deleteFacesForPhotos(itemIds: List<String>)

    @Query("DELETE FROM detected_faces")
    suspend fun clearAllFaces()

    // Smart photo index (object/scene tags + scan markers)
    @Query("SELECT * FROM photo_smart_index")
    fun observeAllSmartIndex(): Flow<List<PhotoSmartIndexEntity>>

    @Query("SELECT COUNT(*) FROM photo_smart_index")
    fun observeSmartIndexTableTicks(): Flow<Int>

    @Query("SELECT itemId FROM photo_smart_index WHERE isDriveItem = 1")
    suspend fun getDriveSmartIndexItemIds(): List<String>

    @Query("SELECT DISTINCT personId FROM detected_faces WHERE itemId IN (:itemIds) AND personId IS NOT NULL")
    suspend fun getPersonIdsForItems(itemIds: List<String>): List<String>

    @Query("SELECT * FROM photo_smart_index")
    suspend fun getAllSmartIndex(): List<PhotoSmartIndexEntity>

    @Query("SELECT itemId, dateModifiedMs, faceCount, labelsCsv, labelSearchTokens, isDriveItem, indexedAtEpochMs FROM photo_smart_index")
    fun observeAllSmartIndexMeta(): Flow<List<SmartIndexMetaRow>>

    @Query("SELECT itemId, dateModifiedMs, faceCount, labelsCsv, labelSearchTokens, isDriveItem, indexedAtEpochMs FROM photo_smart_index")
    suspend fun getAllSmartIndexMeta(): List<SmartIndexMetaRow>

    @Query("""
        SELECT i.itemId, i.dateModifiedMs, i.faceCount, i.faceScanRevision, i.labelsCsv,
               (SELECT COUNT(*) FROM detected_faces f JOIN person_clusters p ON p.personId = f.personId
                WHERE f.itemId = i.itemId AND f.isExcludedByUser = 0 AND p.isHidden = 0
                  AND p.entityKind != 'HUMAN') AS petCount
        FROM photo_smart_index i WHERE i.isDriveItem = 0
    """)
    suspend fun localRecoveryFrames(): List<RecoveryFrameRow>

    @Query("SELECT itemId, dateModifiedMs, isDriveItem FROM photo_smart_index")
    suspend fun getIndexedItemStamps(): List<IndexedItemStampRow>

    @Query("SELECT COUNT(*) FROM photo_smart_index")
    suspend fun countSmartIndex(): Int

    @Query("SELECT COUNT(*) FROM photo_smart_index WHERE length(semanticEmbeddingBlob) IN (512, 768)")
    suspend fun countSemanticIndexed(): Int

    @Query("SELECT itemId, semanticEmbeddingBlob FROM photo_smart_index WHERE itemId IN (:itemIds) AND length(semanticEmbeddingBlob) IN (512, 768)")
    suspend fun getSemanticEmbeddingsForItems(itemIds: List<String>): List<SemanticEmbeddingRow>

    @Query("SELECT * FROM photo_smart_index WHERE itemId = :itemId LIMIT 1")
    fun observeSmartIndexForPhoto(itemId: String): Flow<PhotoSmartIndexEntity?>

    @Query("""
        UPDATE photo_smart_index SET semanticEmbeddingBlob = :embedding
        WHERE itemId = :itemId AND indexedAtEpochMs = :indexedAtEpochMs
          AND length(semanticEmbeddingBlob) != length(:embedding)
    """)
    suspend fun cacheSemanticEmbeddingForScan(itemId: String, indexedAtEpochMs: Long, embedding: ByteArray): Int

    @Query("SELECT * FROM photo_smart_index WHERE itemId = :itemId LIMIT 1")
    suspend fun getSmartIndexForPhoto(itemId: String): PhotoSmartIndexEntity?

    @Query("SELECT * FROM photo_smart_index WHERE itemId IN (:itemIds)")
    suspend fun getSmartIndexForItems(itemIds: List<String>): List<PhotoSmartIndexEntity>

    @Query("""UPDATE photo_smart_index SET faceCount = (
        SELECT COUNT(*) FROM detected_faces f LEFT JOIN person_clusters p ON p.personId = f.personId
        WHERE f.itemId = photo_smart_index.itemId AND f.isExcludedByUser = 0
          AND (p.entityKind = 'HUMAN' OR (f.personId IS NULL AND f.faceId GLOB '*$UNLINKED_BACKGROUND_FACE_SUFFIX'))
    ) WHERE itemId IN (:itemIds)""")
    suspend fun refreshHumanFaceCounts(itemIds: List<String>)

    @Upsert
    suspend fun upsertSmartIndex(entries: List<PhotoSmartIndexEntity>)

    @Query("UPDATE photo_smart_index SET semanticEmbeddingBlob = :blob WHERE itemId = :itemId")
    suspend fun updateSemanticEmbedding(itemId: String, blob: ByteArray)

    @Query("UPDATE photo_smart_index SET labelsCsv = :labelsCsv, labelSearchTokens = :labelSearchTokens WHERE itemId = :itemId")
    suspend fun updateSmartIndexLabels(itemId: String, labelsCsv: String, labelSearchTokens: String)

    @Query("SELECT itemId FROM photo_smart_index WHERE length(semanticEmbeddingBlob) < 512")
    suspend fun getItemIdsMissingSemanticEmbedding(): List<String>

    @Query("SELECT itemId FROM photo_smart_index WHERE length(semanticEmbeddingBlob) != :expectedBytes")
    suspend fun getItemIdsNeedingSemanticEmbedding(expectedBytes: Int): List<String>

    @Query("DELETE FROM photo_smart_index WHERE itemId IN (:itemIds)")
    suspend fun deleteSmartIndexForPhotos(itemIds: List<String>)

    @Query("DELETE FROM photo_smart_index")
    suspend fun clearAllSmartIndex()

    // Durable Saved Person Memory (survives AI detector/embedding/threshold rebuilds)
    @Query("SELECT * FROM saved_person_memory ORDER BY updatedAtEpochMs DESC")
    fun observeAllSavedPersonMemories(): Flow<List<SavedPersonMemoryEntity>>

    @Query("SELECT * FROM saved_person_memory")
    suspend fun getAllSavedPersonMemories(): List<SavedPersonMemoryEntity>

    @Query("SELECT * FROM saved_person_memory WHERE memoryId = :memoryId LIMIT 1")
    suspend fun getSavedPersonMemoryById(memoryId: String): SavedPersonMemoryEntity?

    @Upsert
    suspend fun upsertSavedPersonMemory(memory: SavedPersonMemoryEntity)

    @Upsert
    suspend fun upsertSavedPersonMemories(memories: List<SavedPersonMemoryEntity>)

    @Query("DELETE FROM saved_person_memory WHERE memoryId IN (:memoryIds)")
    suspend fun deleteSavedPersonMemories(memoryIds: List<String>)

    @Query("DELETE FROM saved_person_memory")
    suspend fun clearAllSavedPersonMemories()

    @Query("UPDATE saved_person_memory SET coverItemId = NULL, coverBboxLeft = NULL, coverBboxTop = NULL, coverBboxRight = NULL, coverBboxBottom = NULL, updatedAtEpochMs = :updatedAt WHERE coverItemId IN (:itemIds)")
    suspend fun clearSavedCoverForItems(itemIds: List<String>, updatedAt: Long)

    @Query("UPDATE saved_person_memory SET negativePrototypesBlob = :blob, updatedAtEpochMs = :updatedAt WHERE memoryId = :memoryId")
    suspend fun updateSavedMemoryNegativePrototypes(memoryId: String, blob: ByteArray, updatedAt: Long)

    // Durable face-location anchors
    @Query("SELECT * FROM saved_person_anchors")
    fun observeAllSavedPersonAnchors(): Flow<List<SavedPersonAnchorEntity>>

    @Query("SELECT * FROM saved_person_anchors")
    suspend fun getAllSavedPersonAnchors(): List<SavedPersonAnchorEntity>

    @Query("SELECT * FROM saved_person_anchors WHERE memoryId = :memoryId")
    suspend fun getAnchorsForMemory(memoryId: String): List<SavedPersonAnchorEntity>

    @Query("SELECT * FROM saved_person_anchors WHERE memoryId IN (:memoryIds)")
    suspend fun getAnchorsForMemories(memoryIds: List<String>): List<SavedPersonAnchorEntity>

    @Upsert
    suspend fun upsertSavedPersonAnchors(anchors: List<SavedPersonAnchorEntity>)

    @Query("DELETE FROM saved_person_anchors WHERE anchorId IN (:anchorIds)")
    suspend fun deleteAnchorsByIds(anchorIds: List<String>)

    @Query("DELETE FROM saved_person_anchors WHERE memoryId = :memoryId")
    suspend fun deleteAnchorsForMemory(memoryId: String)

    @Query("DELETE FROM saved_person_anchors WHERE memoryId IN (:memoryIds)")
    suspend fun deleteAnchorsForMemories(memoryIds: List<String>)

    @Query("DELETE FROM saved_person_anchors WHERE itemId IN (:itemIds)")
    suspend fun deleteAnchorsForItems(itemIds: List<String>)

    @Query("DELETE FROM saved_person_anchors")
    suspend fun clearAllSavedPersonAnchors()

    // Durable "Not the same person" rejections
    @Query("SELECT * FROM saved_rejected_merges")
    fun observeAllRejectedMerges(): Flow<List<SavedRejectedMergeEntity>>

    @Query("SELECT * FROM saved_rejected_merges")
    suspend fun getAllRejectedMerges(): List<SavedRejectedMergeEntity>

    @Upsert
    suspend fun upsertRejectedMerge(entry: SavedRejectedMergeEntity)

    @Upsert
    suspend fun upsertRejectedMerges(entries: List<SavedRejectedMergeEntity>)

    @Query("DELETE FROM saved_rejected_merges WHERE pairKey = :pairKey")
    suspend fun deleteRejectedMergeByPairKey(pairKey: String)

    @Query("DELETE FROM saved_rejected_merges WHERE memoryIdA = :memoryId OR memoryIdB = :memoryId")
    suspend fun deleteRejectedMergesForMemory(memoryId: String)

    @Query("DELETE FROM saved_rejected_merges")
    suspend fun clearAllRejectedMerges()

    // Global "Not a Face" Teaching Bank (reversible ignored non-face / poster / figurine signatures)
    @Query("SELECT * FROM ignored_face_signatures ORDER BY createdAtEpochMs DESC")
    fun observeAllIgnoredSignatures(): Flow<List<IgnoredFaceSignatureEntity>>

    @Query("SELECT * FROM ignored_face_signatures ORDER BY createdAtEpochMs DESC")
    suspend fun getAllIgnoredSignatures(): List<IgnoredFaceSignatureEntity>

    @Upsert
    suspend fun upsertIgnoredSignature(entry: IgnoredFaceSignatureEntity)

    @Query("UPDATE ignored_face_signatures SET matchCount = matchCount + :delta WHERE signatureId = :signatureId")
    suspend fun incrementIgnoredSignatureMatches(signatureId: String, delta: Int)

    @Query("DELETE FROM ignored_face_signatures WHERE signatureId = :signatureId")
    suspend fun deleteIgnoredSignature(signatureId: String)

    @Query("DELETE FROM ignored_face_signatures")
    suspend fun clearAllIgnoredSignatures()

    // Silent Background Face Sighting Memory (retroactive named-person cameo discovery)
    @Query("SELECT * FROM background_face_memory ORDER BY qualityScore DESC")
    suspend fun getAllBackgroundFaceMemories(): List<BackgroundFaceMemoryEntity>

    @Query("SELECT * FROM background_face_memory ORDER BY qualityScore DESC, bgFaceId LIMIT :limit OFFSET :offset")
    suspend fun getBackgroundFaceMemoriesPage(limit: Int, offset: Int): List<BackgroundFaceMemoryEntity>

    @Query("SELECT * FROM background_face_memory ORDER BY photoEpochMs DESC, detectedAtEpochMs DESC, bgFaceId LIMIT :limit OFFSET :offset")
    suspend fun getRecentBackgroundFaceMemoriesPage(limit: Int, offset: Int): List<BackgroundFaceMemoryEntity>

    @Query("SELECT COUNT(*) FROM background_face_memory")
    suspend fun countBackgroundFaceMemories(): Int

    @Query("SELECT itemId, COUNT(*) AS count FROM background_face_memory GROUP BY itemId")
    suspend fun getBackgroundFaceCountsByItemSync(): List<ItemCountRow>

    @Query("SELECT COUNT(*) FROM ignored_face_signatures")
    suspend fun countIgnoredSignatures(): Int

    @Upsert
    suspend fun upsertBackgroundFaceMemories(entries: List<BackgroundFaceMemoryEntity>)

    @Query("DELETE FROM background_face_memory WHERE bgFaceId IN (:bgFaceIds)")
    suspend fun deleteBackgroundFaceMemoriesByIds(bgFaceIds: List<String>)

    @Query("DELETE FROM background_face_memory WHERE itemId IN (:itemIds)")
    suspend fun deleteBackgroundFaceMemoriesForPhotos(itemIds: List<String>)

    @Query(
        "DELETE FROM background_face_memory WHERE bgFaceId IN (" +
            "SELECT bgFaceId FROM background_face_memory " +
            "ORDER BY CASE WHEN bgFaceId LIKE '%_bg_crowd_%' THEN 0 ELSE 1 END ASC, " +
            "CASE WHEN photoEpochMs <= 0 THEN 0 ELSE 1 END ASC, " +
            "CAST(qualityScore * 10 AS INTEGER) ASC, " +
            "photoEpochMs ASC, detectedAtEpochMs ASC " +
            "LIMIT :trimCount)"
    )
    suspend fun trimOldestBackgroundFaceMemories(trimCount: Int)

    @Query("DELETE FROM background_face_memory")
    suspend fun clearAllBackgroundFaceMemories()

    @Query("SELECT * FROM background_face_memory WHERE itemId = :itemId")
    suspend fun getBackgroundFaceMemoriesForItem(itemId: String): List<BackgroundFaceMemoryEntity>

    @Query("SELECT * FROM background_face_memory WHERE bgFaceId = :bgFaceId LIMIT 1")
    suspend fun getBackgroundFaceMemoryById(bgFaceId: String): BackgroundFaceMemoryEntity?

    // Deferred Qwen3.5-2B Set-of-Mark Role Reviews
    @Upsert
    suspend fun upsertPendingVlmReview(row: PendingVlmRoleReviewEntity)

    @Upsert
    suspend fun upsertPendingVlmReviews(rows: List<PendingVlmRoleReviewEntity>)

    // A partial backfill must not replace a full review, previous decision or scheduled retry.
    @androidx.room.Insert(onConflict = androidx.room.OnConflictStrategy.IGNORE)
    suspend fun insertNewBackfillReviews(rows: List<PendingVlmRoleReviewEntity>)

    /** Photos that can run now: new ones, retries whose delay passed, and Wi-Fi-only ones while on Wi-Fi. */
    @Query("SELECT * FROM pending_vlm_role_reviews WHERE (status = 0 OR (status IN (3, 4) AND updatedAtEpochMs <= :retryBefore) OR (status = 5 AND :hasWifi)) ORDER BY photoEpochMs DESC LIMIT :limit")
    suspend fun getReadyVlmReviews(limit: Int, retryBefore: Long, hasWifi: Boolean): List<PendingVlmRoleReviewEntity>

    @Query("SELECT COUNT(*) FROM pending_vlm_role_reviews WHERE (status = 0 OR (status IN (3, 4) AND updatedAtEpochMs <= :retryBefore) OR (status = 5 AND :hasWifi))")
    suspend fun countReadyVlmReviews(retryBefore: Long, hasWifi: Boolean): Int

    @Query("SELECT COUNT(*) FROM pending_vlm_role_reviews WHERE status IN (3, 4) AND updatedAtEpochMs > :retryBefore")
    suspend fun countDelayedVlmRetries(retryBefore: Long): Int

    @Query("SELECT COUNT(*) FROM pending_vlm_role_reviews WHERE status = 5")
    suspend fun countVlmReviewsWaitingForWifi(): Int

    @Query("SELECT COUNT(*) FROM pending_vlm_role_reviews WHERE status IN (0, 3, 4, 5)")
    suspend fun countPendingVlmReviews(): Int

    @Query("SELECT COUNT(*) FROM pending_vlm_role_reviews WHERE status IN (0, 3, 4, 5)")
    fun observePendingVlmReviewCount(): Flow<Int>

    // A Drive-only wait must not mask a newly queued local photo.
    @Query("SELECT EXISTS(SELECT 1 FROM pending_vlm_role_reviews WHERE status IN (0, 3, 4))")
    fun observeOfflineReviewWork(): Flow<Boolean>

    @Query("SELECT EXISTS(SELECT 1 FROM pending_vlm_role_reviews WHERE status = 5)")
    fun observeDriveOnlyReviewWork(): Flow<Boolean>

    @Query("UPDATE pending_vlm_role_reviews SET status = 0, updatedAtEpochMs = :updatedAt WHERE status IN (3, 4)")
    suspend fun resetDelayedVlmReviewsToPending(updatedAt: Long)

    @Query("UPDATE pending_vlm_role_reviews SET status = 1, payloadJson = :payloadJson, updatedAtEpochMs = :updatedAt WHERE itemId = :itemId")
    suspend fun completeVlmReview(itemId: String, payloadJson: String, updatedAt: Long)

    @Query("SELECT * FROM pending_vlm_role_reviews WHERE status = 1 AND payloadJson LIKE '%\"appliedDecision\":\"%' ORDER BY updatedAtEpochMs DESC LIMIT :limit")
    suspend fun getVlmReviewsWithChanges(limit: Int): List<PendingVlmRoleReviewEntity>

    @Query("SELECT * FROM pending_vlm_role_reviews WHERE status = 1 ORDER BY updatedAtEpochMs DESC LIMIT :limit")
    suspend fun getReviewedVlmRowsForAudit(limit: Int): List<PendingVlmRoleReviewEntity>

    @Query("SELECT COUNT(*) FROM pending_vlm_role_reviews WHERE status = :status")
    suspend fun countVlmReviewsByStatus(status: Int): Int

    /** Indexed photos with a skipped background face that Qwen has never looked at, newest first.
     *  Includes `faceCount == 0` photos so cases where ALL true subjects were demoted still get reviewed! */
    @Query(
        "SELECT b.itemId FROM background_face_memory b " +
            "INNER JOIN photo_smart_index p ON p.itemId = b.itemId " +
            "WHERE (b.bboxRight - b.bboxLeft) >= :minRelWidth " +
            "AND NOT EXISTS (SELECT 1 FROM pending_vlm_role_reviews r WHERE r.itemId = b.itemId) " +
            "GROUP BY b.itemId ORDER BY MAX(b.photoEpochMs) DESC LIMIT :limit"
    )
    suspend fun getUnreviewedBackgroundFacePhotoIds(minRelWidth: Float, limit: Int): List<String>

    @Query("SELECT itemId, faceId, personId, photoEpochMs, isExcludedByUser, isUserConfirmed, " +
        "qualityScore, bboxLeft, bboxTop, bboxRight, bboxBottom, roleProb FROM detected_faces WHERE itemId IN (:ids)")
    suspend fun getReviewFaces(ids: List<String>): List<ReviewFaceRow>

    @Query("SELECT itemId, bgFaceId, photoEpochMs, qualityScore, bboxLeft, bboxTop, bboxRight, bboxBottom " +
        "FROM background_face_memory WHERE itemId IN (:ids)")
    suspend fun getReviewBackgrounds(ids: List<String>): List<ReviewBackgroundRow>

    @Query("SELECT DISTINCT itemId FROM background_face_memory")
    suspend fun getBackgroundFaceMemoryItemIds(): List<String>

    @Query(
        "SELECT faceId, itemId, personId, embeddingBlob, qualityScore, isUserConfirmed, cropPath, " +
            "bboxLeft, bboxTop, bboxRight, bboxBottom, ageBand " +
            "FROM detected_faces WHERE personId IN (:personIds) AND isExcludedByUser = 0"
    )
    suspend fun getUncertainAuditFacesForPersons(personIds: List<String>): List<UncertainAuditFaceRow>

    @Query("SELECT itemId, isDriveItem, labelsCsv FROM photo_smart_index WHERE itemId IN (:ids)")
    suspend fun getReviewIndexes(ids: List<String>): List<ReviewIndexRow>

    // Charging-only catch-up for wide photos with no rejected face to seed the usual queue.
    @Query("""
        SELECT p.itemId FROM person_clusters c
        JOIN detected_faces f ON f.personId = c.personId
        JOIN photo_smart_index p ON p.itemId = f.itemId
        WHERE c.isHidden = 0 AND c.entityKind = 'HUMAN' AND c.memoryId IS NULL
          AND c.isFavorite = 0 AND TRIM(c.name) = ''
          AND (c.sampleCount = 1 OR (c.sampleCount <= 3 AND c.maxPhotoEpochMs > 0 AND (c.maxPhotoEpochMs - c.minPhotoEpochMs) < 30000))
          AND f.isExcludedByUser = 0 AND f.isUserConfirmed = 0
          AND f.bboxRight - f.bboxLeft >= :minWidth AND f.bboxRight - f.bboxLeft < :maxWidth
          AND p.faceCount >= 2
          AND NOT EXISTS (SELECT 1 FROM pending_vlm_role_reviews r WHERE r.itemId = p.itemId)
        GROUP BY p.itemId
        HAVING COUNT(*) >= 2
        LIMIT :limit
    """)
    suspend fun getUnreviewedSmallFacePhotos(minWidth: Float, maxWidth: Float, limit: Int): List<String>

    @Query("""
        SELECT f.faceId FROM detected_faces f JOIN person_clusters c ON c.personId = f.personId
        WHERE f.itemId IN (:itemIds) AND f.isExcludedByUser = 0 AND f.isUserConfirmed = 0
          AND c.entityKind = 'HUMAN' AND c.memoryId IS NULL
          AND (c.sampleCount = 1 OR (c.sampleCount <= 3 AND c.maxPhotoEpochMs > 0 AND (c.maxPhotoEpochMs - c.minPhotoEpochMs) < 30000))
          AND c.isHidden = 0 AND c.isFavorite = 0 AND TRIM(c.name) = ''
    """)
    suspend fun getSmallFaceReviewCandidates(itemIds: List<String>): List<String>

    @Query(
        "SELECT COUNT(DISTINCT photoEpochMs / 86400000) FROM detected_faces " +
            "WHERE personId = :personId AND isExcludedByUser = 0 AND photoEpochMs > 0"
    )
    suspend fun countDistinctPhotoDaysForPerson(personId: String): Int

    @Query("SELECT * FROM pending_vlm_role_reviews WHERE status IN (0, 3, 4, 5) ORDER BY photoEpochMs DESC, itemId DESC LIMIT :limit")
    suspend fun getPendingVlmReviewsFirstPage(limit: Int): List<PendingVlmRoleReviewEntity>

    @Query(
        "SELECT * FROM pending_vlm_role_reviews WHERE status IN (0, 3, 4, 5) " +
            "AND (photoEpochMs < :afterEpochMs OR (photoEpochMs = :afterEpochMs AND itemId < :afterItemId)) " +
            "ORDER BY photoEpochMs DESC, itemId DESC LIMIT :limit"
    )
    suspend fun getPendingVlmReviewsPageAfter(
        afterEpochMs: Long,
        afterItemId: String,
        limit: Int
    ): List<PendingVlmRoleReviewEntity>

    @Query("UPDATE pending_vlm_role_reviews SET status = :status, updatedAtEpochMs = :updatedAt WHERE itemId IN (:itemIds) AND status IN (0, 3, 4, 5)")
    suspend fun updatePendingVlmReviewStatusBatch(itemIds: List<String>, status: Int, updatedAt: Long)

    @Query("UPDATE pending_vlm_role_reviews SET status = :status, updatedAtEpochMs = :updatedAt WHERE itemId = :itemId")
    suspend fun updatePendingVlmReviewStatus(itemId: String, status: Int, updatedAt: Long)

    @Query("DELETE FROM pending_vlm_role_reviews WHERE itemId IN (:itemIds)")
    suspend fun deletePendingVlmReviewsForItems(itemIds: List<String>)

    @Query("DELETE FROM pending_vlm_role_reviews")
    suspend fun clearPendingVlmReviews()
}
