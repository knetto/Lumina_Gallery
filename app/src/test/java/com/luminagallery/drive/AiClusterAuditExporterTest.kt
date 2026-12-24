package com.luminagallery.drive

import com.luminagallery.drive.data.local.dao.AuditFaceRow
import com.luminagallery.drive.data.local.dao.SmartIndexMetaRow
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.AiClusterAuditExporter
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class AiClusterAuditExporterTest {

    private fun blob(vararg weights: Pair<Int, Float>, dim: Int = 512): ByteArray {
        val v = FloatArray(dim)
        for ((idx, w) in weights) if (idx in v.indices) v[idx] = w
        val bb = ByteBuffer.allocate(dim * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (f in v) bb.putFloat(f)
        return bb.array()
    }

    private fun vec(vararg weights: Pair<Int, Float>, dim: Int = 512): FloatArray =
        FloatArray(dim).apply { for ((idx, w) in weights) if (idx in indices) this[idx] = w }

    @Test
    fun labelHeuristicsMatchPaintingsCrowdsAndHumanCues() {
        assertTrue(AiClusterAuditExporter.isSuspiciousPaintingLabel("Portrait, Painting, Museum"))
        assertTrue(AiClusterAuditExporter.isSuspiciousPaintingLabel("Poster, Advertising"))
        assertFalse(AiClusterAuditExporter.isSuspiciousPaintingLabel("Smile, Portrait, Beach"))

        assertTrue(AiClusterAuditExporter.isSuspiciousCrowdLabel("Jacket, Crowd, Event"))
        assertTrue(AiClusterAuditExporter.isSuspiciousCrowdLabel("Musician, Concert, Stage"))
        assertFalse(AiClusterAuditExporter.isSuspiciousCrowdLabel("Cat, Couch, Home"))

        assertTrue(AiClusterAuditExporter.isPotentialHumanCueLabel("Person, Smile, Park"))
        assertFalse(AiClusterAuditExporter.isPotentialHumanCueLabel("Food, Sushi, Tableware"))
    }

    @Test
    fun buildAuditJsonProducesAllSectionsWithoutRawEmbeddings() {
        val p1 = PersonClusterEntity(
            personId = "h1",
            name = "Alice",
            centroidBlob = blob(0 to 1f),
            sampleCount = 3,
            updatedAtEpochMs = 1_000L,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            embeddingModelVersion = 4
        )
        val p2 = PersonClusterEntity(
            personId = "h2",
            name = "",
            centroidBlob = blob(0 to 0.9f, 1 to 0.4359f),
            sampleCount = 1,
            updatedAtEpochMs = 1_000L,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            embeddingModelVersion = 4
        )
        val cat = PersonClusterEntity(
            personId = "c1",
            name = "",
            centroidBlob = blob(0 to 1f, dim = 608),
            sampleCount = 2,
            updatedAtEpochMs = 1_000L,
            entityKind = PersonClusterEntity.KIND_PET_CAT
        )
        val dog = PersonClusterEntity(
            personId = "d1",
            name = "",
            centroidBlob = blob(0 to 0.85f, 1 to 0.52f, dim = 608),
            sampleCount = 1,
            updatedAtEpochMs = 1_000L,
            entityKind = PersonClusterEntity.KIND_PET_DOG
        )
        val faces = listOf(
            AuditFaceRow("f1", "i1", "h1", 0.2f, 0.2f, 0.4f, 0.4f, 0.9f, "STANDARD", 1_700_000_000_000L, false, true, 4),
            AuditFaceRow("f2", "i2", "h2", 0.3f, 0.2f, 0.5f, 0.4f, 0.8f, "STANDARD", 1_700_000_120_000L, false, false, 4),
            AuditFaceRow("f3", "i3", "c1", 0.1f, 0.1f, 0.6f, 0.6f, 0.8f, "STANDARD", 1_700_000_200_000L, false, false, 0),
            AuditFaceRow("f4", "i4", "d1", 0.1f, 0.1f, 0.6f, 0.6f, 0.7f, "STANDARD", 1_700_000_250_000L, false, false, 0)
        )
        val meta = listOf(
            SmartIndexMetaRow("i1", 10L, 1, "Portrait,Painting,Museum", "portrait painting museum", false, 100L),
            SmartIndexMetaRow("i2", 10L, 4, "Crowd,Event,Jacket", "crowd event jacket", false, 100L),
            SmartIndexMetaRow("i3", 10L, 0, "Cat", "cat", false, 100L),
            SmartIndexMetaRow("i4", 10L, 0, "Dog", "dog", false, 100L),
            SmartIndexMetaRow("i5", 10L, 0, "Person,Selfie", "person selfie", false, 100L)
        )
        val candidates = listOf(
            FaceClusteringEngine.ClusterCandidate("h1", vec(0 to 1f), 3, true, setOf("i1"), embeddingModelVersion = 4),
            FaceClusteringEngine.ClusterCandidate("h2", vec(0 to 0.9f, 1 to 0.4359f), 1, false, setOf("i2"), embeddingModelVersion = 4),
            FaceClusteringEngine.ClusterCandidate("c1", vec(0 to 1f, dim = 608), 2, false, setOf("i3"), entityKind = PersonClusterEntity.KIND_PET_CAT),
            FaceClusteringEngine.ClusterCandidate("d1", vec(0 to 0.85f, 1 to 0.52f, dim = 608), 1, false, setOf("i4"), entityKind = PersonClusterEntity.KIND_PET_DOG)
        )
        val media = mapOf(
            "i1" to AiClusterAuditExporter.AuditMediaInfo("museum_1.jpg", "DCIM/Camera", "cam"),
            "i2" to AiClusterAuditExporter.AuditMediaInfo("parade_2.jpg", "DCIM/Camera", "cam"),
            "i5" to AiClusterAuditExporter.AuditMediaInfo("missed_selfie.jpg", "DCIM/Camera", "cam")
        )
        val built = AiClusterAuditExporter.buildAuditJson(
            AiClusterAuditExporter.AuditExportInput(
                exportedAtEpochMs = 1_700_000_999_000L,
                appVersionName = "2.3.51",
                appVersionCode = 70,
                deviceModel = "TestPhone",
                sdkInt = 36,
                activeModelsSummary = "AdaFace IR101",
                isFlagshipStack = true,
                isSigLip2Active = true,
                isAdaFace101Active = true,
                isWebGpuAdaFaceActive = true,
                totalIndexedPhotos = 5,
                semanticIndexedCount = 5,
                totalBackgroundFaceMemories = 2,
                totalRejectedMergePairs = 1,
                totalIgnoredSignatures = 0,
                persons = listOf(p1, p2, cat, dog),
                faces = faces,
                indexMeta = meta,
                bgFaceCountsByItem = mapOf("i5" to 2),
                mediaByItemId = media,
                clusterCandidates = candidates,
                rejectedPairs = emptySet(),
                qwenReviewedRows = listOf(
                    AiClusterAuditExporter.QwenReviewAuditEntry(
                        itemId = "i5",
                        updatedAtEpochMs = 1_700_000_500_000L,
                        inferenceMs = 1280L,
                        seededFromLibrary = true,
                        posterCue = false,
                        faces = listOf(
                            AiClusterAuditExporter.QwenReviewFaceAudit(
                                faceIndex = 0,
                                somNumber = 1,
                                gate = "UNCERTAIN",
                                beforePrimary = false,
                                relW = 0.14f,
                                pSubject = 0.94f,
                                appliedDecision = "RESCUE_TO_PRIMARY"
                            )
                        )
                    )
                ),
                qwenPendingCount = 2,
                qwenSkippedCount = 7
            )
        )

        assertEquals(2, built.humanClusters)
        assertEquals(2, built.petClusters)
        assertTrue(built.mergePrompts >= 1)
        val json = built.json
        for (key in listOf(
            "\"meta\"", "\"clusterSummary\"", "\"clusters\"", "\"mergePromptsAudit\"",
            "\"unclusteredSameOutingPairs\"", "\"petsAudit\"", "\"suspiciousPaintings\"",
            "\"suspiciousCrowdBystanders\"", "\"potentialIgnoredFaces\"", "\"qwenReviewsAudit\""
        )) {
            assertTrue("Missing JSON section $key", json.contains(key))
        }
        assertTrue(json.contains("\"museum_1.jpg\""))
        assertTrue(json.contains("\"parade_2.jpg\""))
        assertTrue(json.contains("\"missed_selfie.jpg\""))
        assertTrue(json.contains("\"totalRescued\":1"))
        assertTrue(json.contains("\"medianInferenceMs\":1280"))
        assertTrue(json.contains("\"RESCUE_TO_PRIMARY\""))
        assertFalse("Must never dump raw embedding blobs", json.contains("embeddingBlob"))
    }
}
