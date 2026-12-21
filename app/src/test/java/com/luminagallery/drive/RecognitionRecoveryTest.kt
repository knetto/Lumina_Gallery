package com.luminagallery.drive

import com.luminagallery.drive.data.local.dao.EventParticipant
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.EventEvidence
import com.luminagallery.drive.data.repository.ai.DogProfileMetric
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceDecision
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetVisualEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.RecognitionRecovery
import com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.*
import org.junit.Test

class RecognitionRecoveryTest {
    private val t = 10_000_000L

    @Test fun smallFaceInTheMiddleCanBeABystanderWithoutSuppressingASecondRow() {
        fun person(i: Int, x: Float, width: Float) = FaceSalienceInput(
            i, FaceBox(x, .4f, x + width, .4f + width), aiSubjectSaliency = .18f,
            aiDepthScore = .52f, yoloPersonScore = .85f, matchedPersonHeight = .12f
        )
        val back = person(0, .47f, .03f)
        val front = (1..3).map { person(it, .2f * it, .08f).copy(
            matchedPersonHeight = .65f, aiDepthScore = .78f
        ) }
        fun background(f: FaceSalienceInput) = RecognitionRecovery.isolatedBackgroundFace(f, front + f)
        assertTrue(background(back))
        assertFalse(background(back.copy(aiDepthScore = .76f)))
        assertFalse(background(back.copy(aiDepthScore = -1f)))
        assertFalse(background(back.copy(matchedPersonHeight = .44f)))
        assertFalse(background(back.copy(inCameraSubjectArea = true)))
        assertFalse(background(back.copy(ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD)))
        assertFalse(RecognitionRecovery.isolatedBackgroundFace(
            back, front + back + person(4, .38f, .03f) + person(5, .55f, .03f)
        ))
    }

    @Test fun smallFacesAroundTableNeedConsistentBodiesAndSpacing() {
        val row = List(8) { i ->
            val x = .10f + i * .10f
            val y = .37f + .015f * kotlin.math.abs(4 - i)
            FaceSalienceInput(i, FaceBox(x, y, x + .028f, y + .045f),
                sharpnessScore = 24f, edgeAcuityScore = 43f, rawFeatureNorm = 24f,
                aiDepthScore = .08f + .08f * kotlin.math.abs(4 - i),
                aiSubjectSaliency = if (i % 3 == 0) .35f else .65f,
                matchedPersonHeight = .16f, yoloPersonScore = .84f, scenePersonCount = 12)
        }
        val outside = row[0].copy(index = 10, box = FaceBox(.02f, .05f, .039f, .08f),
            matchedPersonHeight = 0f, aiSubjectSaliency = 0f)
        assertEquals(row.indices.toSet(), RecognitionRecovery.wideRowMembers((row + outside).reversed()))
        val partial = row.map { if (it.index == 4) it.copy(matchedPersonHeight = 0f) else it }
        assertEquals(row.indices.toSet() - 4, RecognitionRecovery.wideRowMembers(partial))
        assertTrue(FaceClusteringEngine.classifyFaceSalienceDetailed(row).values.all {
            it.tier == FaceSalienceTier.PRIMARY_SUBJECT
        })
        assertTrue(RecognitionRecovery.wideRowMembers(row.map { it.copy(isAnonymousCrowdSceneCue = true) }).isEmpty())
        assertTrue(RecognitionRecovery.wideRowMembers(row.map { it.copy(aiSubjectSaliency = .09f) }).isEmpty())
        assertTrue(RecognitionRecovery.wideRowMembers(row.map { it.copy(matchedPersonHeight = 0f) }).isEmpty())
        assertTrue(RecognitionRecovery.wideRowMembers(row.filter { it.index != 4 }).isEmpty())
    }

    @Test fun scatteredCrowdWithAFrontRowNeedsActualDepthAndAttentionEvidence() {
        val faces = List(12) { i ->
            val x = .08f + (i % 4) * .23f
            val y = .14f + (i / 4) * .26f
            FaceSalienceInput(i, FaceBox(x, y, x + .08f, y + .11f),
                sharpnessScore = 32f, edgeAcuityScore = 61f, rawFeatureNorm = 27f, scenePersonCount = 6,
                matchedPersonHeight = if (i < 8) 0f else .42f,
                aiSubjectSaliency = if (i < 8) .05f else .85f,
                aiDepthScore = if (i < 8) .62f else .91f)
        }
        val result = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        assertTrue(result.getValue(1).isDistantBystander)
        assertFalse(result.getValue(9).isDistantBystander)
        for (f in listOf(faces[1].copy(inCameraSubjectArea = true), faces[1].copy(aiDepthScore = -1f),
            faces[1].copy(aiSubjectSaliency = -1f))) {
            val decision = FaceClusteringEngine.classifyFaceSalienceDetailed(faces.filter { it.index != 1 } + f)
            assertFalse(decision.getValue(1).isDistantBystander)
        }
    }

    @Test fun dogMetricLoadsAndOnlyChangesCompatibleVisualComparisons() {
        fun vector(index: Int) = FloatArray(608).also { it[index] = 1f }
        val query = vector(224)
        val other = vector(225).also { it[224] = .8f; it[225] = .6f }
        val value = DogProfileMetric.adjustment(query, other, other, .8f, .8f)
        assertTrue(kotlin.math.abs(value) in 1e-7f..0.04f)
        assertEquals(0f, DogProfileMetric.adjustment(query, other, other, .45f, .8f), 0f)
        assertEquals(0f, DogProfileMetric.adjustment(query, other, FloatArray(992), .8f, .8f), 0f)
        assertEquals(0f, DogProfileMetric.adjustment(vector(0), vector(1), vector(1), .8f, .8f), 0f)
    }

    @Test fun detailRequiresTwoNearbyPeersOfComparableSize() {
        val group = listOf(FaceBox(.4f,.3f,.44f,.36f), FaceBox(.5f,.32f,.54f,.38f))
        val extra = FaceBox(.3f,.31f,.34f,.37f)
        assertTrue(RecognitionRecovery.nearGroup(extra, group))
        assertFalse(RecognitionRecovery.nearGroup(extra, group, requireBothSides = true))
        assertTrue(RecognitionRecovery.nearGroup(FaceBox(.45f,.31f,.49f,.37f), group, requireBothSides = true))
        assertFalse(RecognitionRecovery.nearGroup(extra, group.take(1)))
        assertFalse(RecognitionRecovery.nearGroup(FaceBox(.3f,.31f,.31f,.33f), group))
        assertFalse(RecognitionRecovery.nearGroup(FaceBox(.3f,.6f,.34f,.66f), group))
    }

    @Test fun dogProfileSupportIsBoundedAndCannotRescueWeakEvidence() {
        assertEquals(0f, PetRecognitionEngine.dogProfileAdjustment(.60f, .90f), 1e-6f)
        assertEquals(0f, PetRecognitionEngine.dogProfileAdjustment(.70f, Float.NaN), 1e-6f)
        assertEquals(.04f, PetRecognitionEngine.dogProfileAdjustment(.65f, .80f), 1e-6f)
        assertEquals(-.04f, PetRecognitionEngine.dogProfileAdjustment(.75f, .65f), 1e-6f)
    }

    @Test fun highResolutionGroupPassIsLimitedToDeepScansWithHeadroom() {
        val heap = 384L * 1024 * 1024
        assertTrue(RecognitionRecovery.needsGroupDetail(true, false, 960f, heap, 3))
        assertFalse(RecognitionRecovery.needsGroupDetail(false, false, 960f, heap, 3))
        assertFalse(RecognitionRecovery.needsGroupDetail(true, true, 960f, heap, 3))
        assertFalse(RecognitionRecovery.needsGroupDetail(true, false, 959f, heap, 3))
        assertFalse(RecognitionRecovery.needsGroupDetail(true, false, 960f, heap - 1, 3))
        assertFalse(RecognitionRecovery.needsGroupDetail(true, false, 960f, heap, 2))
    }

    @Test fun groupCannotResolveAnExactTieByProfileOrder() {
        fun vector(axis: Int) = FloatArray(512).also { it[axis] = 1f }
        fun cluster(id: String, axis: Int) =
            FaceClusteringEngine.ClusterCandidate(id, vector(axis), 5, isNamed = true)
        val faces = (0..1).map { FaceClusteringEngine.PhotoFaceForAssignment(it, vector(it), .9f) }
        val profiles = listOf(cluster("a", 0), cluster("twin", 0), cluster("b", 1))
        for (order in listOf(profiles, profiles.reversed())) {
            val matches = FaceClusteringEngine.assignPhotoFacesToClusters(faces, order)
            assertEquals(mapOf(1 to "b"), matches.mapValues { it.value.personId })
        }
    }

    @Test fun regionCropMovesLandmarksAndBoxTogether() {
        fun point(x: Int, y: Int) = FaceClusteringEngine.Point2D(x.toFloat(), y.toFloat())
        val face = FaceEmbeddingEngine.DetectedFaceCandidate(
            12f, 20f, 42f, 60f, 0f, 20f, 10f,
            point(20, 32), point(32, 32), point(26, 40), point(22, 48), point(30, 48),
            point(26, 52), null, null, null
        ).scaledTo(2f, 3f, -20f, -50f)
        assertEquals(listOf(4f, 10f, 64f, 130f), listOf(face.left, face.top, face.right, face.bottom))
        assertEquals(listOf(point(20,46), point(44,46), point(32,70), point(24,94), point(40,94), point(32,106)),
            listOf(face.leftEye, face.rightEye, face.nose, face.mouthLeft, face.mouthRight, face.mouthBottom))
    }

    @Test fun companionCanRecoverBorderlineAdultButNeverWeakOrYouthMatches() {
        val vector = FloatArray(512).also { it[0] = 1f }
        val person = FaceClusteringEngine.ClusterCandidate("B", vector, 6)
        fun matches(sim: Float, support: Boolean, youth: Boolean = false): Int {
            val query = FloatArray(512).also { it[0] = sim; it[1] = kotlin.math.sqrt(1f - sim * sim) }
            val face = FaceClusteringEngine.BackgroundMemorySighting(
                "unknown", "item", query, .2f, .2f, .3f, .3f, .9f,
                ageBand = if (youth) FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER
                    else FaceClusteringEngine.FaceAgeBand.STANDARD, photoEpochMs = t
            )
            return FaceClusteringEngine.findBackgroundMemoryMatchesForAllRecurringPeople(
                listOf(person), listOf(face), eventSupports = { _, _ -> support }
            ).size
        }
        assertEquals(0, matches(.53f, false))
        assertEquals(1, matches(.53f, true))
        assertEquals(0, matches(.49f, true))
        assertEquals(0, matches(.53f, true, youth = true))
    }

    @Test fun milestonesSurviveBatchBoundaries() {
        assertTrue(RecognitionRecovery.crossedMilestone(12, 4))
        assertFalse(RecognitionRecovery.crossedMilestone(12, 2))
        assertFalse(RecognitionRecovery.crossedMilestone(50, 0))
    }

    @Test fun onlyLocalMinimaWithinAnAlbumAreRechecked() {
        val frames = listOf(
            RecognitionRecovery.Frame("a", "album", t, 3, 1),
            RecognitionRecovery.Frame("b", "album", t + 10_000, 2, 1),
            RecognitionRecovery.Frame("c", "album", t + 12_000, 3, 0),
            RecognitionRecovery.Frame("d", "album", t + 40_000, 3, 1),
            RecognitionRecovery.Frame("e", "album", t + 180_000, 0, 0),
            RecognitionRecovery.Frame("f", "other", t + 181_000, 4, 1)
        )
        assertEquals(setOf("b", "c"), RecognitionRecovery.gaps(frames.reversed()))
        assertTrue(RecognitionRecovery.gaps(frames.takeLast(3)).isEmpty())
    }
    @Test fun consecutiveMissesNeedNearbyBookendsOfTheSameKind() {
        fun run(vararg counts: Pair<Int, Int>, step: Long = 10_000L) =
            RecognitionRecovery.gaps(counts.mapIndexed { i, (faces, pets) ->
                RecognitionRecovery.Frame("$i", "camera", t + i * step, faces, pets)
            }.reversed())
        assertEquals(setOf("1", "2"), run(4 to 0, 3 to 0, 3 to 0, 4 to 0))
        assertEquals(setOf("1", "2", "3"), run(0 to 2, 0 to 1, 0 to 0, 0 to 1, 0 to 2))
        assertTrue(run(3 to 0, 0 to 0, 0 to 0, 0 to 2).isEmpty())
        assertTrue(run(3 to 0, 1 to 0, 1 to 0, 3 to 0, step = 40_000L).isEmpty())
        assertTrue(run(3 to 0, 1 to 0, 1 to 0, 3 to 0, step = 0L).isEmpty())
        assertEquals(setOf("1"), run(3 to 0, 1 to 0, 3 to 0, step = 80_000L))
    }

    @Test fun equalPetCountsCanStillLeaveAnUnmatchedAnimal() {
        val saved = listOf(FaceBox(.1f, .2f, .4f, .7f))
        fun animal(x: Float) = SemanticSegmentationEngine.SceneAnimal(
            FaceBox(x, .2f, x + .3f, .7f), .9f, SemanticSegmentationEngine.COCO_CLASS_DOG
        )
        assertFalse(RecognitionRecovery.needsPetPass(saved, listOf(animal(.12f))))
        assertTrue(RecognitionRecovery.needsPetPass(saved, listOf(animal(.6f))))
        assertFalse(RecognitionRecovery.needsPetPass(saved, emptyList()))
        assertTrue(RecognitionRecovery.needsPetPass(emptyList(), emptyList()))
    }

    @Test fun aContestedPetProfileCannotFallThroughToTheOtherDog() {
        val dog = PetRecognitionEngine.PetSpecies.DOG
        fun vector(axis: Int) = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM).also { it[axis] = 1f }
        fun cluster(id: String, axis: Int) = FaceClusteringEngine.ClusterCandidate(
            id, vector(axis), 5, isNamed = true, entityKind = dog.entityKind
        )
        val a = cluster("a", 224)
        val b = cluster("b", 225)
        val first = PetRecognitionEngine.PhotoPetForAssignment(1, dog, vector(224))
        val second = first.copy(petIndex = 2)
        val third = first.copy(petIndex = 3, embedding = vector(225))
        for (pets in listOf(listOf(first, second, third), listOf(third, second, first))) {
            val matches = PetRecognitionEngine.assignPhotoPetsToClusters(pets, listOf(a, b))
            assertEquals(mapOf(3 to "b"), matches.mapValues { it.value.personId })
        }
        val twins = PetRecognitionEngine.assignPhotoPetsToClusters(
            listOf(first, third), listOf(a, cluster("a2", 224), b)
        )
        assertEquals(mapOf(3 to "b"), twins.mapValues { it.value.personId })
    }

    private fun photo(id: String, delta: Long, vararg people: String) =
        people.map { EventParticipant(id, it, t + delta) }

    @Test fun companionsWorkInBothDirectionsAndExcludeHiddenPhotos() {
        val rows = photo("uncertain", 0, "A") + photo("first", -60_000, "A", "B") +
            photo("second", 60_000, "B", "A")
        for (ordered in listOf(rows, rows.reversed())) {
            val events = EventEvidence(ordered)
            assertTrue(events.supports("uncertain", t, "B"))
            assertFalse(events.supports("uncertain", t, "A"))
            assertFalse(events.supports("uncertain", t, "C"))
            assertFalse(events.supports("uncertain", t + 800_000, "B"))
            assertFalse(EventEvidence(ordered, setOf("first")).supports("uncertain", t, "B"))
        }
    }

    @Test fun burstAndUnrelatedCompanionsCannotConfirmAnIdentity() {
        val rows = photo("uncertain", 0, "A") + photo("first", 1_000, "B", "A") +
            photo("second", 3_000, "B", "A") + photo("third", 90_000, "B", "C")
        assertFalse(EventEvidence(rows).supports("uncertain", t, "B"))
    }

    @Test fun companionsMatchEvenWithDuplicateTimestampsAtWindowBoundary() {
        val boundary = -10 * 60_000L
        val rows = photo("uncertain", 0, "A") +
            photo("b1", boundary, "A", "B") +
            photo("b2", boundary, "A", "D") +
            photo("b3", boundary, "A", "E") +
            photo("later", boundary + 40_000L, "A", "B")
        assertTrue(EventEvidence(rows).supports("uncertain", t, "B"))
        assertTrue(EventEvidence(rows.reversed()).supports("uncertain", t, "B"))
    }

    @Test fun identicalEvidenceCannotChooseBetweenTwoIdentities() {
        val vector = FloatArray(512).also { it[0] = 1f }
        val a = FaceClusteringEngine.ClusterCandidate("a", vector, 6, isNamed = true)
        val face = FaceClusteringEngine.BackgroundMemorySighting(
            "unknown", "item", vector, .2f, .2f, .3f, .3f, .9f, photoEpochMs = t
        )
        fun matches(vararg people: FaceClusteringEngine.ClusterCandidate) =
            FaceClusteringEngine.findBackgroundMemoryMatchesForAllRecurringPeople(
                people.toList(), listOf(face), eventSupports = { _, _ -> true }
            )
        assertEquals(1, matches(a).size)
        assertTrue(matches(a, a.copy(personId = "b")).isEmpty())
        assertTrue(matches(a.copy(excludedPhotoIds = setOf("item"))).isEmpty())
        assertTrue(matches(a.copy(photoIds = setOf("item"))).isEmpty())
    }

    @Test fun visibleRowNeedsPeerAgreementAndCannotOverrideADistantVeto() {
        val row = (0..2).map { i ->
            val x = .02f + .13f * i
            FaceSalienceInput(i, FaceBox(x, .3f, x + .08f, .43f), sharpnessScore = 18f,
                edgeAcuityScore = 30f, matchedPersonHeight = .45f, absEulerY = 48f,
                aiDepthScore = .6f, aiSubjectSaliency = .55f, yoloPersonScore = .9f)
        }
        val decision = FaceSalienceDecision(FaceSalienceTier.BACKGROUND_PASSERBY)
        // Backfill only extracts features for the new face. Saved neighbours use negative indices.
        val saved = row.drop(1).map { peer ->
            val body = SemanticSegmentationEngine.ScenePerson(
                FaceBox(peer.box.left - .02f, .28f, peer.box.right + .02f, .85f), .85f
            )
            peer.copy(index = -peer.index, sharpnessScore = 0f, edgeAcuityScore = 0f,
                yoloPersonScore = SemanticSegmentationEngine.bestPersonScoreForFace(peer.box, listOf(body)))
        }
        assertEquals(RecognitionRecovery.Role.PROBABLE,
            RecognitionRecovery.role(row.first(), decision, saved + row.first(), true))
        assertEquals(RecognitionRecovery.Role.UNCERTAIN, RecognitionRecovery.role(row.first(), decision,
            saved.map { it.copy(yoloPersonScore = -1f) } + row.first(), true))
        assertEquals(RecognitionRecovery.Role.PROBABLE, RecognitionRecovery.role(row.first(), decision, row, true))
        assertEquals(RecognitionRecovery.Role.UNCERTAIN, RecognitionRecovery.role(row.first(), decision, row.take(2), true))
        assertEquals(RecognitionRecovery.Role.UNCERTAIN, RecognitionRecovery.role(row.first(), decision, row, false))
        assertEquals(RecognitionRecovery.Role.BYSTANDER,
            RecognitionRecovery.role(row.first(), decision.copy(isDistantBystander = true), row, true))
    }

    @Test fun aSmallFaceNearTheEdgeIsNotEnoughToRejectAParticipant() {
        val edge = FaceSalienceInput(0, FaceBox(.02f, .20f, .06f, .26f),
            aiDepthScore = .10f, aiSubjectSaliency = .05f)
        val group = (1..3).map { i ->
            val x = .20f * i
            edge.copy(index = i, box = FaceBox(x, .50f, x + .08f, .63f),
                aiDepthScore = .55f, aiSubjectSaliency = .82f)
        }
        val peer = edge.copy(index = 4, box = FaceBox(.11f, .20f, .15f, .26f))
        assertTrue(RecognitionRecovery.isolatedBackgroundFace(edge, group + edge))
        assertFalse(RecognitionRecovery.isolatedBackgroundFace(edge, group + edge + peer))
        assertFalse(RecognitionRecovery.isolatedBackgroundFace(edge.copy(aiDepthScore = -.1f), group + edge))
        assertFalse(RecognitionRecovery.isolatedBackgroundFace(edge.copy(aiSubjectSaliency = .5f), group + edge))
    }

    @Test fun markingsNeedTwoRegionsAndIndependentVisualSupport() {
        val a = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM)
        a[118] = .2f
        a[160] = .1f
        a[224] = .9f
        assertEquals(0f, PetRecognitionEngine.regionalMarkingSupport(a, a), 1e-5f)
        a[176] = .1f
        assertTrue(PetRecognitionEngine.regionalMarkingSupport(a, a) > .5f)
        val different = a.copyOf().also { it[224] = 0f; it[225] = .9f }
        assertEquals(0f, PetRecognitionEngine.regionalMarkingSupport(a, different), 1e-5f)
    }

    @Test fun recedingRowRequiresFourAlignedParticipantsAndConsistentDepth() {
        val row = (0..3).map { i ->
            val x = .1f + i * .08f
            val y = .4f - i * .026f
            FaceSalienceInput(i, FaceBox(x, y, x + .03f + i * .005f, y + .07f),
                sharpnessScore = 18f, edgeAcuityScore = 34f, matchedPersonHeight = .4f,
                aiDepthScore = .4f + .06f * i, aiSubjectSaliency = if (i == 0) .1f else .5f,
                yoloPersonScore = .8f, rawFeatureNorm = 21f)
        }
        assertTrue(RecognitionRecovery.continuesRow(row.first(), row.reversed()))
        assertFalse(RecognitionRecovery.continuesRow(row.first(), row.take(3)))
        assertFalse(RecognitionRecovery.continuesRow(row.first(), row.take(3) + row.last().copy(aiDepthScore = .9f)))
        assertFalse(RecognitionRecovery.continuesRow(row.first(), row.take(3) +
            row.last().copy(box = FaceBox(.34f, .8f, .39f, .88f))))
        val savedPeers = row.drop(1).map {
            it.copy(index = -it.index, sharpnessScore = 0f, edgeAcuityScore = 0f, rawFeatureNorm = 0f)
        }
        assertTrue(RecognitionRecovery.continuesRow(row.first(), savedPeers + row.first()))
        assertFalse(RecognitionRecovery.continuesRow(
            row.first(),
            savedPeers.dropLast(1) + savedPeers.last().copy(aiDepthScore = .1f) + row.first()
        ))
    }

    @Test fun petCloseUpNeedsBothVisualAndPhotoEvidence() {
        val dog = AnimalTaxonomy.Group.DOG
        val crop = AnimalTaxonomy.Analysis(mapOf(dog to .42f), .45f, .02f, .01f,
            dominant = dog, dominantMass = .42f, runnerUpMass = .04f, parrotShareOfBirds = 0f, dominantTopIndex = 151)
        fun proposal(input: AnimalTaxonomy.Analysis = crop, label: String = "Dog", area: Float = .8f) =
            PetRecognitionEngine.closeUpProposal(input, listOf(label to .92f), area,
                SemanticSegmentationEngine.COCO_CLASS_DOG, .86f)
        assertEquals(PetRecognitionEngine.PetSpecies.DOG, proposal()?.species)
        assertNull(proposal(label = "Cat"))
        assertNull(proposal(area = .2f))
        assertNull(proposal(crop.copy(humanCueMass = .8f)))
        assertNull(proposal(crop.copy(runnerUpMass = .40f)))
        assertNull(proposal(crop.copy(masses = mapOf(dog to .42f, AnimalTaxonomy.Group.PRIMATE to .3f))))
    }

    @Test fun inconsistentHeadCropDoesNotOverruleTheBody() {
        assertEquals(0f, PetVisualEmbeddingEngine.headViewWeight(.1f, true), 1e-6f)
        assertTrue(PetVisualEmbeddingEngine.headViewWeight(.9f, false) <
            PetVisualEmbeddingEngine.headViewWeight(.9f, true))
        assertEquals(0f, PetVisualEmbeddingEngine.headViewWeight(Float.NaN, true), 1e-6f)
    }

    @Test fun standardGroupDetailAndOutingEventEvidenceBehaveSafely() {
        val heap = 384L * 1024 * 1024
        assertTrue(RecognitionRecovery.needsStandardGroupDetail(false, 960f, heap, 5, true))
        assertFalse(RecognitionRecovery.needsStandardGroupDetail(false, 960f, heap, 4, true))
        assertFalse(RecognitionRecovery.needsStandardGroupDetail(false, 960f, heap, 5, false))
        assertFalse(RecognitionRecovery.needsStandardGroupDetail(true, 960f, heap, 5, true))

        // 4-hour 3-photo outing rule passes with >= 3 distinct co-photos spanning >= 10 min,
        // while keeping 2-photo pair outside ±10 min rejected and rapid bursts rejected.
        val hour = 60 * 60_000L
        val outingRows = photo("uncertain", 4 * hour, "A") +
            photo("p1", 1 * hour, "A", "B") +
            photo("p2", 2 * hour, "A", "B") +
            photo("p3", 3 * hour, "A", "B")
        assertTrue(EventEvidence(outingRows).supports("uncertain", t + 4 * hour, "B"))

        val twoPhotosOnly = photo("uncertain", 4 * hour, "A") +
            photo("p1", 2 * hour, "A", "B") +
            photo("p2", 3 * hour, "A", "B")
        assertFalse(EventEvidence(twoPhotosOnly).supports("uncertain", t + 4 * hour, "B"))
    }

    @Test fun multiFaceBackgroundLinkingAcceptsRecurringUnnamedButSkipsStrangers() {
        val recurringVec = FaceClusteringEngine.l2Normalize(FloatArray(512).apply { this[0] = 1f })
        val strangerVec = FaceClusteringEngine.l2Normalize(FloatArray(512).apply { this[1] = 1f })
        val recurringUnnamed = FaceClusteringEngine.ClusterCandidate(
            personId = "unnamed_recurring",
            centroid = recurringVec,
            sampleCount = 3,
            isNamed = false,
            photoIds = setOf("p1", "p2", "p3"),
            minPhotoEpochMs = t,
            maxPhotoEpochMs = t + 120_000L
        )
        val strangerSingleton = FaceClusteringEngine.ClusterCandidate(
            personId = "stranger_singleton",
            centroid = strangerVec,
            sampleCount = 1,
            isNamed = false,
            photoIds = setOf("s1"),
            minPhotoEpochMs = t,
            maxPhotoEpochMs = t
        )
        val matches = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(
                FaceClusteringEngine.PhotoFaceForAssignment(0, recurringVec, 0.85f, isBackgroundPasserby = true),
                FaceClusteringEngine.PhotoFaceForAssignment(1, strangerVec, 0.85f, isBackgroundPasserby = true)
            ),
            candidates = listOf(recurringUnnamed, strangerSingleton)
        )
        assertEquals("unnamed_recurring", matches[0]?.personId)
        assertNull(matches[1])
    }

    @Test fun globalIgnoredSignatureEnforcesSemanticConfidenceGates() {
        val dummyEmb = FloatArray(512).apply { this[0] = 1f }
        val otherEmb = FloatArray(512).apply { this[1] = 1f }
        val clipVec = FloatArray(512).apply { this[0] = 1f }
        val sig = FaceClusteringEngine.GlobalIgnoredSignature(
            signatureId = "poster_sig",
            embedding = dummyEmb,
            semanticInt8 = SemanticEmbeddingCodec.encodeInt8(clipVec)
        )
        // High SCRFD or high YOLO blocks semantic fallback; low SCRFD + low YOLO allows it.
        assertNull(
            FaceClusteringEngine.matchGlobalIgnoredSignature(
                embedding = otherEmb,
                signatures = listOf(sig),
                cropSemanticVec = clipVec,
                scrfdConfidence = 0.85f,
                yoloPersonScore = 0.20f
            )
        )
        assertEquals(
            "poster_sig",
            FaceClusteringEngine.matchGlobalIgnoredSignature(
                embedding = otherEmb,
                signatures = listOf(sig),
                cropSemanticVec = clipVec,
                scrfdConfidence = 0.45f,
                yoloPersonScore = 0.30f
            )
        )
    }

    @Test fun scanSchedulesAndBlazeFaceFallbackGatesMatchPolicy() {
        assertTrue(SmartRecognitionManager.shouldRunPeriodicConsolidation(250))
        assertTrue(SmartRecognitionManager.shouldRunPeriodicConsolidation(750))
        assertFalse(SmartRecognitionManager.shouldRunPeriodicConsolidation(500))
        assertTrue(SmartRecognitionManager.shouldRunPeriodicConsolidation(3_000))

        assertTrue(SmartRecognitionManager.shouldRunPeriodicMilestonePromotion(125))
        assertTrue(SmartRecognitionManager.shouldRunPeriodicMilestonePromotion(500))
        assertTrue(SmartRecognitionManager.shouldRunPeriodicMilestonePromotion(1_125))
        assertTrue(SmartRecognitionManager.shouldRunPeriodicMilestonePromotion(2_250))
        assertFalse(SmartRecognitionManager.shouldRunPeriodicMilestonePromotion(750))

        assertFalse(SmartRecognitionManager.shouldRunFullFrameBlazeFaceFallback(true, false, 2, true))
        assertTrue(SmartRecognitionManager.shouldRunFullFrameBlazeFaceFallback(true, false, 0, true))
        assertTrue(SmartRecognitionManager.shouldRunFullFrameBlazeFaceFallback(true, true, 2, true))
    }

    @Test fun gpsVenueOutingSupportsTwoDistinctCoPhotosSpanningTenMinutesUpToSixHours() {
        val baseEpoch = 1_700_000_000_000L
        val fiveHoursAgo = baseEpoch - 5L * 60L * 60_000L
        val fourHoursAgo = baseEpoch - 4L * 60L * 60_000L
        fun at(id: String, epoch: Long, vararg people: String) = people.map { EventParticipant(id, it, epoch) }
        val rows = at("uncertain", baseEpoch, "A") +
            at("outing1", fiveHoursAgo, "A", "B") +
            at("outing2", fourHoursAgo, "A", "B")
        val nearGps = mapOf(
            "uncertain" to (52.3676 to 4.9041),
            "outing1" to (52.3680 to 4.9042),
            "outing2" to (52.3682 to 4.9043)
        )
        val farGps = nearGps + ("outing2" to (52.3750 to 4.9043))
        // Without GPS, 2 co-photos 4-5h away are outside OUTING_WINDOW (4h) and < 3 co-photos.
        assertFalse(EventEvidence(rows).supports("uncertain", baseEpoch, "B"))
        // With same-venue GPS (<= 250 m), 2 co-photos >= 10 min apart up to 6h confirm identity.
        assertTrue(EventEvidence(rows, gpsByItemId = nearGps).supports("uncertain", baseEpoch, "B"))
        // Distant GPS (> 250 m) or tight 2-min burst must NOT confirm.
        assertFalse(EventEvidence(rows, gpsByItemId = farGps).supports("uncertain", baseEpoch, "B"))
        val burstRows = at("uncertain", baseEpoch, "A") +
            at("outing1", fiveHoursAgo, "A", "B") +
            at("outing2", fiveHoursAgo + 120_000L, "A", "B")
        assertFalse(EventEvidence(burstRows, gpsByItemId = nearGps).supports("uncertain", baseEpoch, "B"))
    }
}
