package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.ConceptBankCacheCodec
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceDecision
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.Point2D
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.SemanticGroupRoleAction
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.ScrfdFaceDecoder
import com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary.SearchTerm
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.StudioMattingMath
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GroupAndAnimalSearchTest {
    private val foreground = (0..4).map { i ->
        val x = 0.20f + i * 0.14f
        FaceSalienceInput(
            i, FaceBox(x, 0.40f, x + 0.08f, 0.52f), sharpnessScore = 19f,
            aiSubjectSaliency = 0.91f, aiDepthScore = 0.81f, matchedPersonHeight = 0.53f
        )
    }
    private val spectator = FaceSalienceInput(
        5, FaceBox(0.35f, 0.24f, 0.395f, 0.31f), sharpnessScore = 20f,
        aiSubjectSaliency = 0.02f, aiDepthScore = 0.18f, matchedPersonHeight = 0.18f
    )

    @Test
    fun aSharpSpectatorNextToAPosedGroupDoesNotInheritGroupMembership() {
        val members = foreground + spectator
        for (order in listOf(members, members.reversed())) {
            val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(order)
            val stranger = decisions.getValue(5)
            assertFalse(stranger.isPosedGroupMember)
            assertTrue(stranger.isDistantBystander)
            assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, stranger.tier)
            foreground.forEach { assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions.getValue(it.index).tier) }
        }
    }

    @Test
    fun nearbyDinersCanStillBeInFrontOfSpectatorsWhenOneGuestIsVeryClose() {
        val group = foreground.mapIndexed { i, guest ->
            guest.copy(aiDepthScore = if (i == 0) 0.86f else 0.39f)
        }
        val background = spectator.copy(aiDepthScore = 0.07f)
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(group + background)
        assertTrue(decisions.getValue(5).isDistantBystander)
        group.forEach { assertFalse(decisions.getValue(it.index).isDistantBystander) }
    }

    @Test
    fun backRowPeersChildrenAndMissingDepthKeepPosedGroupProtection() {
        val peer = spectator.copy(index = 6, box = FaceBox(0.45f, 0.24f, 0.50f, 0.31f), aiSubjectSaliency = 0.87f)
        for (members in listOf(
            foreground + spectator.copy(aiDepthScore = 0.65f),
            foreground + spectator.copy(aiDepthScore = -1f),
            foreground + spectator.copy(ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD),
            foreground + spectator + peer,
            foreground.map { if (it.index == 0) it else it.copy(aiSubjectSaliency = -1f) } + spectator
        )) {
            val decision = FaceClusteringEngine.classifyFaceSalienceDetailed(members).getValue(5)
            assertFalse(decision.isDistantBystander)
            assertTrue(decision.isPosedGroupMember)
            assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decision.tier)
        }
    }

    @Test
    fun animalWordsRespectBoundariesEvenInOldLabelsAndMetadata() {
        for ((word, other) in listOf("bear" to "beard", "bear" to "bearskin", "horse" to "horsepower",
            "dog" to "hotdog", "cat" to "catering", "lion" to "million", "hond" to "honderd")) {
            assertFalse(SearchTerm(word).matchesText("IMG_" + other + ".jpg"))
            assertFalse(SearchTerm(word).matchesLabels(other, other))
            assertFalse(SmartObjectVocabulary.tokensMatch(other, word))
        }
        assertTrue(SearchTerm("BEAR").matchesText("IMG_polar-bears_01.jpg"))
        assertTrue(SearchTerm("bears").matchesLabels("Brown Bear", null))
        assertTrue(SearchTerm("cat").matchesLabels("Kitten", "cats pet"))
        assertTrue(SearchTerm("hond").matchesText("Honden"))
        assertTrue(SearchTerm("parr").matchesLabels("Parrot", null))
        assertTrue(SearchTerm("IMG_20").matchesText("IMG_20261213.jpg"))
    }

    @Test
    fun bearIncludesWildlifeAndToys() {
        val expanded = SmartObjectVocabulary.buildSearchTokens(listOf("Teddy bear"))
        assertTrue(SearchTerm("bear").matchesLabels("Teddy bear", expanded))
        assertTrue(SearchTerm("bear").matchesText("toy_bear.jpg"))
        assertTrue(SearchTerm("bear").matchesText("Wild bears"))
        assertEquals(0.078f, SemanticEmbeddingCodec.minimumMatchScore("teddy bear", 768), 0f)
        for (word in listOf("bear", " BEARS ")) {
            assertTrue(SemanticEmbeddingCodec.isBearQuery(word))
            assertEquals(0.078f, SemanticEmbeddingCodec.minimumMatchScore(word, 768), 0f)
            assertEquals(0.215f, SemanticEmbeddingCodec.minimumMatchScore(word, 512), 0f)
        }
    }

    @Test
    fun relativeBestMatchAloneCannotQualifyWeakBearResults() {
        val query = FloatArray(768).apply { this[0] = 1f }
        fun example(score: Int) = ByteArray(768).apply { this[0] = score.toByte(); this[1] = 100 }
        val negatives = (0..60).associate { it.toString() to example(if (it == 0) 9 else 4) }
        assertTrue(SemanticEmbeddingCodec.rankMatches(query, negatives, "bear").isEmpty())
        assertTrue(SemanticEmbeddingCodec.rankMatches(query, negatives, "bears").isEmpty())
        val photos = negatives + ("bear" to example(12))
        assertEquals(setOf("bear"), SemanticEmbeddingCodec.rankMatches(query, photos, "bear").keys)
    }

    @Test
    fun backlitThreePersonBackRowProtectsAllMembersIncludingEdges() {
        val frontRow = listOf(
            FaceSalienceInput(
                0, FaceBox(0.18f, 0.56f, 0.28f, 0.72f), sharpnessScore = 20f,
                aiSubjectSaliency = 0.92f, aiDepthScore = 0.85f, matchedPersonHeight = 0.52f
            ),
            FaceSalienceInput(
                1, FaceBox(0.68f, 0.56f, 0.78f, 0.72f), sharpnessScore = 20f,
                aiSubjectSaliency = 0.90f, aiDepthScore = 0.83f, matchedPersonHeight = 0.50f
            )
        )
        for (height in listOf(0f, 0.25f)) {
            val backRow = listOf(2, 3, 4).mapIndexed { idx, id ->
                val x = 0.24f + idx * 0.14f
                FaceSalienceInput(
                    id, FaceBox(x, 0.26f, x + 0.048f, 0.33f), sharpnessScore = 16f,
                    aiSubjectSaliency = 0.05f, aiDepthScore = 0.24f, matchedPersonHeight = height
                )
            }
            val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(frontRow + backRow)
            for (member in backRow) {
                val decision = decisions.getValue(member.index)
                assertFalse("Backlit row member ${member.index} (h=$height) should not be distantBystander", decision.isDistantBystander)
                assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decision.tier)
            }
        }
        // Distant tiny spectators (matchedPersonHeight = 0.18f < 0.22f) remain distant bystanders
        val tinySpectators = listOf(2, 3, 4).mapIndexed { idx, id ->
            val x = 0.24f + idx * 0.14f
            FaceSalienceInput(
                id, FaceBox(x, 0.26f, x + 0.048f, 0.33f), sharpnessScore = 16f,
                aiSubjectSaliency = 0.05f, aiDepthScore = 0.24f, matchedPersonHeight = 0.18f
            )
        }
        val tinyDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(frontRow + tinySpectators)
        tinySpectators.forEach { assertTrue(tinyDecisions.getValue(it.index).isDistantBystander) }

        // Scattered non-contiguous spectators remain distant bystanders
        val scattered = listOf(0.10f, 0.48f, 0.86f).mapIndexed { idx, x ->
            FaceSalienceInput(
                idx + 2, FaceBox(x, 0.26f, x + 0.045f, 0.33f), sharpnessScore = 16f,
                aiSubjectSaliency = 0.05f, aiDepthScore = 0.24f, matchedPersonHeight = 0f
            )
        }
        val scatteredDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(frontRow + scattered)
        scattered.forEach { assertTrue(scatteredDecisions.getValue(it.index).isDistantBystander) }
    }

    @Test
    fun compoundAnimalFilenamesAndDutchAnimalWordsMatchWithoutFalseSubstrings() {
        val compounds = listOf(
            "bear" to "IMG_teddybear.jpg",
            "bear" to "polarbear_01.jpg",
            "fish" to "goldfish.jpg",
            "bird" to "blackbird.jpg",
            "dog" to "bulldog.jpg",
            "horse" to "seahorse.jpg"
        )
        for ((query, filename) in compounds) {
            assertTrue("$query should match $filename", SearchTerm(query).matchesText(filename))
        }
        for ((query, text) in listOf(
            "paard" to "wit paard op strand",
            "paarden" to "twee paarden",
            "olifant" to "Olifant in dierentuin",
            "beren" to "bruine beren"
        )) {
            assertTrue("$query should match '$text'", SearchTerm(query).matchesText(text))
            assertTrue("$query should match label '$text'", SearchTerm(query).matchesLabels(text, null))
        }
        for ((word, other) in listOf(
            "bear" to "beard", "bear" to "bearskin", "dog" to "hotdog",
            "cat" to "catering", "horse" to "horsepower", "lion" to "million",
            "hond" to "honderd", "beren" to "beer"
        )) {
            assertFalse("$word must not match $other", SearchTerm(word).matchesText("IMG_" + other + ".jpg"))
            assertFalse("$word must not match label $other", SearchTerm(word).matchesLabels(other, other))
        }
    }

    @Test
    fun pluralNormalizationAndDutchAnimalTranslationsWorkCleanly() {
        assertEquals("bear", SemanticEmbeddingCodec.normalizeSingleWordPluralQuery("bears"))
        assertEquals("dog", SemanticEmbeddingCodec.normalizeSingleWordPluralQuery("dogs"))
        assertEquals("cat", SemanticEmbeddingCodec.normalizeSingleWordPluralQuery("cats"))
        assertEquals("wolf", SemanticEmbeddingCodec.normalizeSingleWordPluralQuery("wolves"))
        assertEquals("fox", SemanticEmbeddingCodec.normalizeSingleWordPluralQuery("foxes"))
        assertEquals("brown bear", SemanticEmbeddingCodec.normalizeSingleWordPluralQuery("brown bear"))
        assertEquals("beach", SemanticEmbeddingCodec.normalizeSingleWordPluralQuery("beach"))
        assertTrue(SemanticEmbeddingCodec.isBearQuery("beren"))
        assertEquals("bear elephant horse", SemanticEmbeddingCodec.prepareSemanticQueryText("beren olifant paard"))
    }

    @Test
    fun rankMatchesRejectsWeakOodTailsForNonBearQueriesWhileKeepingConfidentHits() {
        val query = FloatArray(768).apply { this[0] = 1f }
        fun example(score: Int) = ByteArray(768).apply { this[0] = score.toByte(); this[1] = 100 }
        val smallNegatives = (0..60).associate { it.toString() to example(if (it == 0) 9 else 4) }
        val largeNegatives = (0..4999).associate { it.toString() to example(if (it < 5) 9 else 4) }
        for (q in listOf("cat", "bird", "giraffe")) {
            assertTrue("60-photo OOD should be empty for $q", SemanticEmbeddingCodec.rankMatches(query, smallNegatives, q).isEmpty())
            assertTrue("5000-photo OOD should be empty for $q", SemanticEmbeddingCodec.rankMatches(query, largeNegatives, q).isEmpty())
            val withHit = largeNegatives + ("hit" to example(16))
            assertEquals(setOf("hit"), SemanticEmbeddingCodec.rankMatches(query, withHit, q).keys)
        }
    }

    @Test
    fun eyeLevelCoupleWithStreetPassersbyClassifiesBystandersEvenWithZeroRowGapAndTallYoloBody() {
        val couple = listOf(
            FaceSalienceInput(
                0, FaceBox(0.26f, 0.28f, 0.36f, 0.44f), sharpnessScore = 24f,
                aiSubjectSaliency = 0.94f, aiDepthScore = 0.84f, matchedPersonHeight = 0.65f, scenePersonCount = 5
            ),
            FaceSalienceInput(
                1, FaceBox(0.54f, 0.28f, 0.64f, 0.44f), sharpnessScore = 24f,
                aiSubjectSaliency = 0.92f, aiDepthScore = 0.82f, matchedPersonHeight = 0.64f, scenePersonCount = 5
            )
        )
        // Bystanders at exact same Y (rowGap = 0) with YOLO matchedPersonHeight = 0.36f
        val streetPassersby = listOf(0.06f, 0.44f, 0.84f).mapIndexed { i, x ->
            FaceSalienceInput(
                i + 2, FaceBox(x, 0.30f, x + 0.048f, 0.37f), sharpnessScore = 18f,
                aiSubjectSaliency = 0.03f, aiDepthScore = 0.22f, matchedPersonHeight = 0.36f, scenePersonCount = 5
            )
        }
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(couple + streetPassersby)
        couple.forEach { fg ->
            val d = decisions.getValue(fg.index)
            assertEquals(PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS, d.sceneType)
            assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, d.tier)
            assertFalse(d.isDistantBystander)
        }
        streetPassersby.forEach { bg ->
            val d = decisions.getValue(bg.index)
            assertEquals(PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS, d.sceneType)
            assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, d.tier)
            assertTrue(d.isDistantBystander)
        }
    }

    @Test
    fun soloPortraitSuppressesBystanderWhileCoupleWithHeldBabyProtectsBaby() {
        val solo = FaceSalienceInput(
            0, FaceBox(0.32f, 0.24f, 0.48f, 0.46f), sharpnessScore = 26f,
            aiSubjectSaliency = 0.96f, aiDepthScore = 0.88f, matchedPersonHeight = 0.72f, scenePersonCount = 2
        )
        val sharpBystander = FaceSalienceInput(
            1, FaceBox(0.76f, 0.30f, 0.81f, 0.38f), sharpnessScore = 22f,
            aiSubjectSaliency = 0.04f, aiDepthScore = 0.18f, matchedPersonHeight = 0.32f, scenePersonCount = 2
        )
        val soloDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(solo, sharpBystander))
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, soloDecisions.getValue(0).tier)
        assertEquals(PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS, soloDecisions.getValue(1).sceneType)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, soloDecisions.getValue(1).tier)
        assertTrue(soloDecisions.getValue(1).isDistantBystander)

        // Held baby in foreground arms stays PRIMARY_SUBJECT while distant passerby is suppressed
        val couple = listOf(
            FaceSalienceInput(
                0, FaceBox(0.24f, 0.24f, 0.36f, 0.42f), sharpnessScore = 25f,
                aiSubjectSaliency = 0.94f, aiDepthScore = 0.85f, matchedPersonHeight = 0.68f, scenePersonCount = 4
            ),
            FaceSalienceInput(
                1, FaceBox(0.56f, 0.24f, 0.68f, 0.42f), sharpnessScore = 25f,
                aiSubjectSaliency = 0.92f, aiDepthScore = 0.83f, matchedPersonHeight = 0.66f, scenePersonCount = 4
            )
        )
        val heldBaby = FaceSalienceInput(
            2, FaceBox(0.42f, 0.42f, 0.47f, 0.49f), sharpnessScore = 20f,
            ageBand = FaceAgeBand.INFANT_OR_TODDLER,
            aiSubjectSaliency = 0.12f, aiDepthScore = 0.78f, matchedPersonHeight = 0.26f, scenePersonCount = 4
        )
        val babyScene = FaceClusteringEngine.classifyFaceSalienceDetailed(couple + heldBaby + sharpBystander.copy(index = 3))
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, babyScene.getValue(2).tier)
        assertFalse(babyScene.getValue(2).isDistantBystander)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, babyScene.getValue(3).tier)
        assertTrue(babyScene.getValue(3).isDistantBystander)
    }

    @Test
    fun nonFaceMainSubjectSuppressesBackgroundPedestrianWhileKeepingForegroundHuman() {
        val pedestrianBehindCar = FaceSalienceInput(
            0, FaceBox(0.18f, 0.24f, 0.225f, 0.31f), sharpnessScore = 18f,
            aiSubjectSaliency = 0.02f, aiDepthScore = 0.22f, matchedPersonHeight = 0.30f,
            maskForegroundFraction = 0.30f, scenePersonCount = 1
        )
        val carDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(pedestrianBehindCar))
        assertEquals(PhotoSceneType.NON_FACE_MAIN_SUBJECT, carDecisions.getValue(0).sceneType)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, carDecisions.getValue(0).tier)
        assertTrue(carDecisions.getValue(0).isDistantBystander)

        // Person standing right next to the car at foreground depth stays PRIMARY_SUBJECT
        val personBesideCar = FaceSalienceInput(
            0, FaceBox(0.44f, 0.22f, 0.495f, 0.31f), sharpnessScore = 18f,
            aiSubjectSaliency = 0.08f, aiDepthScore = 0.62f, matchedPersonHeight = 0.36f,
            maskForegroundFraction = 0.30f, scenePersonCount = 1
        )
        val besideDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(personBesideCar))
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, besideDecisions.getValue(0).tier)
        assertFalse(besideDecisions.getValue(0).isDistantBystander)

        // Tall foreground runner (depth unavailable) stays PRIMARY_SUBJECT
        val runner = FaceSalienceInput(
            0, FaceBox(0.46f, 0.05f, 0.505f, 0.115f), sharpnessScore = 15f, edgeAcuityScore = 30f,
            aiSubjectSaliency = 0.08f, aiDepthScore = -1f, matchedPersonHeight = 0.48f,
            maskForegroundFraction = 0.18f, relMaxDim = 0.055f, scenePersonCount = 1
        )
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(runner)).getValue(0).tier)
    }

    @Test
    fun coherentGroupSuppressesDeepLowSaliencyEdgeBystanderDespiteTallYoloBox() {
        val diners = listOf(
            FaceSalienceInput(
                0, FaceBox(0.14f, 0.41f, 0.219f, 0.527f), sharpnessScore = 13.4f,
                aiSubjectSaliency = 0.81f, aiDepthScore = 0.40f, matchedPersonHeight = 0.53f, scenePersonCount = 6
            ),
            FaceSalienceInput(
                1, FaceBox(0.47f, 0.08f, 0.558f, 0.197f), sharpnessScore = 18.0f,
                aiSubjectSaliency = 1.00f, aiDepthScore = 0.27f, matchedPersonHeight = 0.63f, scenePersonCount = 6
            ),
            FaceSalienceInput(
                2, FaceBox(0.66f, 0.22f, 0.727f, 0.310f), sharpnessScore = 11.5f,
                aiSubjectSaliency = 0.93f, aiDepthScore = 0.23f, matchedPersonHeight = 0.59f, scenePersonCount = 6
            ),
            FaceSalienceInput(
                3, FaceBox(0.79f, 0.57f, 0.878f, 0.710f), sharpnessScore = 15.7f,
                aiSubjectSaliency = 0.91f, aiDepthScore = 0.70f, matchedPersonHeight = 0.48f, scenePersonCount = 6
            )
        )
        val edgeBystander = FaceSalienceInput(
            4, FaceBox(0.07f, 0.18f, 0.111f, 0.238f), sharpnessScore = 11.6f,
            aiSubjectSaliency = 0.06f, aiDepthScore = 0.07f, matchedPersonHeight = 0.55f, scenePersonCount = 6
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(diners + edgeBystander)
        diners.forEach { d ->
            assertEquals(PhotoSceneType.COHERENT_GROUP, decisions.getValue(d.index).sceneType)
            assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, decisions.getValue(d.index).tier)
        }
        val bgDecision = decisions.getValue(4)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, bgDecision.tier)
        assertTrue(bgDecision.isDistantBystander)
    }

    @Test
    fun unlinkedBackgroundViewerVisibilityFollowsSceneTypePolicy() {
        fun checkPolicy(
            isDistantBystander: Boolean = false,
            sceneType: PhotoSceneType = PhotoSceneType.STANDARD_OR_CROWD,
            isViewerOnlyRecovery: Boolean = false,
            isBackgroundPasserby: Boolean = true,
            aiSubjectSaliency: Float = 0.05f,
            aiDepthScore: Float = 0.20f
        ) = SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
            hasAssignedPerson = false,
            isVideo = false,
            isDistantBystander = isDistantBystander,
            sceneType = sceneType,
            isViewerOnlyRecovery = isViewerOnlyRecovery,
            isBackgroundPasserby = isBackgroundPasserby,
            confirmedFace = true,
            isSideProfileOnly = false,
            isUnclearBlurryOnly = false,
            aiSubjectSaliency = aiSubjectSaliency,
            aiDepthScore = aiDepthScore,
            isDepictedIdentityOnly = false,
            isNonCameraClutterPhoto = false,
            isPrintedPortraitLayout = false
        )

        // Suppressed in foreground+bystanders, non-face subject, low-saliency crowd, and passerby+viewerOnly
        assertFalse(checkPolicy(sceneType = PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS, aiSubjectSaliency = 0.50f, aiDepthScore = 0.50f))
        assertFalse(checkPolicy(sceneType = PhotoSceneType.NON_FACE_MAIN_SUBJECT, aiSubjectSaliency = 0.50f, aiDepthScore = 0.50f))
        assertFalse(checkPolicy(sceneType = PhotoSceneType.STANDARD_OR_CROWD, aiSubjectSaliency = 0.02f, aiDepthScore = 0.20f))
        assertFalse(checkPolicy(sceneType = PhotoSceneType.COHERENT_GROUP, isViewerOnlyRecovery = true, isBackgroundPasserby = true, aiSubjectSaliency = 0.01f, aiDepthScore = 0.08f))

        // Allowed for non-passerby group viewer recovery (e.g. steep profile panelist) and foreground-salient group peer
        assertTrue(checkPolicy(sceneType = PhotoSceneType.COHERENT_GROUP, isViewerOnlyRecovery = true, isBackgroundPasserby = false, aiSubjectSaliency = 0.15f, aiDepthScore = 0.63f))
        assertTrue(checkPolicy(sceneType = PhotoSceneType.COHERENT_GROUP, isViewerOnlyRecovery = false, isBackgroundPasserby = true, aiSubjectSaliency = 0.69f, aiDepthScore = 0.72f))
    }

    @Test
    fun connectedGroupGraphProtectsRecedingDiningTableWhileRejectingDisconnectedSpectator() {
        val tableMembers = listOf(
            FaceSalienceInput(
                0, FaceBox(0.110f, 0.374f, 0.203f, 0.568f), sharpnessScore = 39.1f, edgeAcuityScore = 67.2f,
                matchedPersonHeight = 0.66f, absEulerY = 14.0f, aiSubjectSaliency = 0.971f, aiDepthScore = 0.917f,
                rawFeatureNorm = 26.0f, scenePersonCount = 8
            ),
            FaceSalienceInput(
                5, FaceBox(0.237f, 0.269f, 0.293f, 0.397f), sharpnessScore = 31.7f, edgeAcuityScore = 57.7f,
                matchedPersonHeight = 0.66f, absEulerY = 13.5f, aiSubjectSaliency = 0.456f, aiDepthScore = 0.405f,
                rawFeatureNorm = 25.2f, scenePersonCount = 8
            ),
            FaceSalienceInput(
                4, FaceBox(0.335f, 0.239f, 0.386f, 0.347f), sharpnessScore = 17.3f, edgeAcuityScore = 39.9f,
                matchedPersonHeight = 0.66f, absEulerY = 17.2f, aiSubjectSaliency = 0.09f, aiDepthScore = 0.18f,
                rawFeatureNorm = 23.0f, scenePersonCount = 8
            ),
            FaceSalienceInput(
                2, FaceBox(0.401f, 0.208f, 0.434f, 0.282f), sharpnessScore = 5.2f, edgeAcuityScore = 25.5f,
                matchedPersonHeight = 0.42f, absEulerY = 1.7f, aiSubjectSaliency = 0.008f, aiDepthScore = 0.11f,
                rawFeatureNorm = 25.4f, scenePersonCount = 8
            ),
            FaceSalienceInput(
                6, FaceBox(0.630f, 0.201f, 0.666f, 0.276f), sharpnessScore = 13.4f, edgeAcuityScore = 44.4f,
                matchedPersonHeight = 0.53f, absEulerY = 17.4f, aiSubjectSaliency = 0.471f, aiDepthScore = 0.097f,
                rawFeatureNorm = 26.9f, scenePersonCount = 8
            ),
            FaceSalienceInput(
                3, FaceBox(0.717f, 0.242f, 0.757f, 0.340f), sharpnessScore = 22.5f, edgeAcuityScore = 62.7f,
                matchedPersonHeight = 0.53f, absEulerY = 10.5f, aiSubjectSaliency = 0.979f, aiDepthScore = 0.260f,
                rawFeatureNorm = 26.3f, scenePersonCount = 8
            ),
            FaceSalienceInput(
                1, FaceBox(0.766f, 0.255f, 0.824f, 0.374f), sharpnessScore = 21.1f, edgeAcuityScore = 48.1f,
                matchedPersonHeight = 0.53f, absEulerY = 22.3f, aiSubjectSaliency = 0.999f, aiDepthScore = 0.448f,
                rawFeatureNorm = 22.7f, scenePersonCount = 8
            )
        )
        val distantBeachSpectator = FaceSalienceInput(
            9, FaceBox(0.110f, 0.045f, 0.136f, 0.080f), sharpnessScore = 16.0f, edgeAcuityScore = 30.0f,
            matchedPersonHeight = 0.16f, absEulerY = 12.0f, aiSubjectSaliency = 0.01f, aiDepthScore = 0.03f,
            rawFeatureNorm = 21.0f, scenePersonCount = 8
        )
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(tableMembers + distantBeachSpectator)
        for (member in tableMembers) {
            val d = decisions.getValue(member.index)
            assertEquals(PhotoSceneType.COHERENT_GROUP, d.sceneType)
            assertFalse("Table member ${member.index} must not be distantBystander", d.isDistantBystander)
            assertEquals("Table member ${member.index} must stay PRIMARY_SUBJECT", FaceSalienceTier.PRIMARY_SUBJECT, d.tier)
        }
        val spectatorDecision = decisions.getValue(9)
        assertTrue(spectatorDecision.isDistantBystander)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, spectatorDecision.tier)
    }

    @Test
    fun conceptBankCacheCodecRoundTripsGroupRoleVectors() {
        val dim = 16
        fun unitVec(seed: Int): FloatArray = FaceClusteringEngine.l2Normalize(
            FloatArray(dim) { i -> ((seed * 11 + i * 5) % 23 - 11).toFloat() + 0.15f }
        )
        val fp = ConceptBankCacheCodec.computeFingerprint(
            textModelAssetName = "siglip2_base_256_text_int8.onnx",
            textModelFileBytes = 270_000_000L,
            tokenizerAssetName = "siglip2_tokenizer.model",
            embeddingDim = dim,
            promptSignatureLines = listOf("grp_pos:p1|p2", "grp_neg:n1|n2")
        )
        val snapshot = ConceptBankCacheCodec.Snapshot(
            fingerprint = fp,
            embeddingDim = dim,
            realFace = unitVec(1),
            poster = unitVec(2),
            backOfHead = unitVec(3),
            statue = unitVec(4),
            doll = unitVec(5),
            monkeyFace = unitVec(6),
            faceJury = Array(SubjectVerificationJury.FaceConcept.entries.size) { unitVec(10 + it) },
            petJury = Array(SubjectVerificationJury.PetConcept.entries.size) { unitVec(30 + it) },
            petConcepts = listOf("DOG" to unitVec(50), "CAT" to unitVec(51)),
            nonPetConcepts = listOf(true to unitVec(60), false to unitVec(61)),
            smartScenes = listOf("sunsets" to unitVec(70)),
            groupRolePositive = Array(5) { unitVec(100 + it) },
            groupRoleNegative = Array(5) { unitVec(200 + it) }
        )
        val encoded = ConceptBankCacheCodec.encode(snapshot)
        val decoded = ConceptBankCacheCodec.decode(encoded, fp, dim)
        assertNotNull(decoded)
        assertEquals(5, decoded!!.groupRolePositive.size)
        assertEquals(5, decoded.groupRoleNegative.size)
        for (i in 0 until 5) {
            assertEquals(snapshot.groupRolePositive[i][4], decoded.groupRolePositive[i][4], 1e-6f)
            assertEquals(snapshot.groupRoleNegative[i][7], decoded.groupRoleNegative[i][7], 1e-6f)
        }
    }

    @Test
    fun groupRoleContextCropBoundsUsesAsymmetricTorsoFraming() {
        val bounds = SemanticEmbeddingCodec.computeGroupRoleContextCropBounds(
            imgW = 1000,
            imgH = 1000,
            left = 0.45f,
            top = 0.35f,
            right = 0.55f,
            bottom = 0.45f
        )!!
        // bw = bh ~= 100 -> s ~= 350, cx = 500, cy = 400 -> x~=[325..675], y~=[267..617]
        assertTrue("Expected x0~325, got ${bounds[0]}", bounds[0] in 324..326)
        assertTrue("Expected y0~267, got ${bounds[1]}", bounds[1] in 266..268)
        assertTrue("Expected x1~675, got ${bounds[2]}", bounds[2] in 674..676)
        assertTrue("Expected y1~617, got ${bounds[3]}", bounds[3] in 616..618)
        assertTrue("Torso crop extends further below face than above", (bounds[3] - 400) > (400 - bounds[1]))

        val clamped = SemanticEmbeddingCodec.computeGroupRoleContextCropBounds(
            imgW = 1000,
            imgH = 800,
            left = 0.0f,
            top = 0.0f,
            right = 0.1f,
            bottom = 0.1f
        )!!
        assertEquals(0, clamped[0])
        assertEquals(0, clamped[1])
        assertTrue(clamped[2] > clamped[0] && clamped[3] > clamped[1])
    }

    @Test
    fun semanticGroupRoleTieBreakerRescuesBorderlineTableMemberAndVetoesEdgeBystander() {
        val borderlineTableFace = FaceSalienceInput(
            index = 2,
            box = FaceBox(0.54f, 0.30f, 0.584f, 0.37f),
            sharpnessScore = 15f,
            absEulerY = 12f,
            aiSubjectSaliency = 0.08f,
            aiDepthScore = 0.25f,
            matchedPersonHeight = 0.36f,
            rawFeatureNorm = 24f
        )
        assertEquals(
            SemanticGroupRoleAction.RESCUE_AS_PRIMARY,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = borderlineTableFace,
                decision = FaceSalienceDecision(
                    tier = FaceSalienceTier.BACKGROUND_PASSERBY,
                    isDistantBystander = true,
                    sceneType = PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS
                ),
                maxPhotoRelWidth = 0.12f,
                roleMargin = 0.016f
            )
        )
        assertEquals(
            SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = borderlineTableFace,
                decision = FaceSalienceDecision(
                    tier = FaceSalienceTier.BACKGROUND_PASSERBY,
                    sceneType = PhotoSceneType.NON_FACE_MAIN_SUBJECT
                ),
                maxPhotoRelWidth = 0.12f,
                roleMargin = 0.016f
            )
        )
        val farEdgeFace = borderlineTableFace.copy(box = FaceBox(0.88f, 0.30f, 0.924f, 0.37f))
        assertEquals(
            SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = farEdgeFace,
                decision = FaceSalienceDecision(
                    tier = FaceSalienceTier.BACKGROUND_PASSERBY,
                    sceneType = PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS
                ),
                maxPhotoRelWidth = 0.12f,
                roleMargin = 0.020f
            )
        )

        val edgeChildBystander = FaceSalienceInput(
            index = 3,
            box = FaceBox(0.06f, 0.40f, 0.10f, 0.46f),
            sharpnessScore = 14f,
            ageBand = FaceAgeBand.YOUNG_CHILD,
            absEulerY = 10f,
            aiSubjectSaliency = 0.02f,
            aiDepthScore = 0.06f,
            matchedPersonHeight = 0.22f
        )
        assertEquals(
            SemanticGroupRoleAction.VETO_AS_BYSTANDER,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = edgeChildBystander,
                decision = FaceSalienceDecision(
                    tier = FaceSalienceTier.PRIMARY_SUBJECT,
                    isPosedGroupMember = false,
                    sceneType = PhotoSceneType.STANDARD_OR_CROWD
                ),
                maxPhotoRelWidth = 0.12f,
                roleMargin = -0.0029f
            )
        )
        assertEquals(
            SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = edgeChildBystander,
                decision = FaceSalienceDecision(
                    tier = FaceSalienceTier.PRIMARY_SUBJECT,
                    isPosedGroupMember = true,
                    sceneType = PhotoSceneType.COHERENT_GROUP
                ),
                maxPhotoRelWidth = 0.12f,
                roleMargin = -0.010f
            )
        )
    }

    @Test
    fun studioMattingContextAwarePreservesArmsAndCatEarsAndPrunesDepthBackgroundChunk() {
        val sz = 64

        // A. Case 2: Outstretched arm (x=10..18) forgotten by EdgeSAM, saved by YOLO semantic mask
        //    even with a touching neighbor on the right (x=38..58)!
        val rmbgWithNeighbor = FloatArray(sz * sz)
        val samCoreOnly = FloatArray(sz * sz)
        val yoloWithArm = FloatArray(sz * sz)
        for (y in 12..52) {
            for (x in 10..58) rmbgWithNeighbor[y * sz + x] = 0.96f
            for (x in 20..36) samCoreOnly[y * sz + x] = 0.94f
            for (x in 10..36) yoloWithArm[y * sz + x] = 0.92f
        }
        val armFused = StudioMattingMath.fuseStudioMatteWithInstanceSelection(
            rmbgAlpha = rmbgWithNeighbor,
            rmbgWidth = sz,
            rmbgHeight = sz,
            instanceAlpha = samCoreOnly,
            instanceWidth = sz,
            instanceHeight = sz,
            tapCropX = 28f / sz,
            tapCropY = 32f / sz,
            neighborBoxesInCrop = listOf(FaceBox(38f / sz, 12f / sz, 58f / sz, 52f / sz)),
            semanticObjectAlpha = yoloWithArm,
            semanticObjectWidth = sz,
            semanticObjectHeight = sz
        )
        assertTrue(
            "Outstretched arm confirmed by YOLO + RMBG must not be chopped (${armFused.alpha[32 * sz + 14]})",
            armFused.alpha[32 * sz + 14] >= 0.80f
        )
        assertTrue(
            "Touching neighbor must stay excluded (${armFused.alpha[32 * sz + 48]})",
            armFused.alpha[32 * sz + 48] <= 0.10f
        )

        // B. Case 1: Isolated cat where RMBG dips on dark ear (x=22..26, y=8..14), rescued by EdgeSAM + YOLO
        val rmbgCatDippedEar = FloatArray(sz * sz)
        val samCat = FloatArray(sz * sz)
        val yoloCat = FloatArray(sz * sz)
        val depthCat = FloatArray(sz * sz) { 0.25f }
        for (y in 18..54) {
            for (x in 18..46) {
                rmbgCatDippedEar[y * sz + x] = 0.96f
                samCat[y * sz + x] = 0.94f
                yoloCat[y * sz + x] = 0.92f
                depthCat[y * sz + x] = 0.80f
            }
        }
        for (y in 8..17) {
            for (x in 21..27) {
                rmbgCatDippedEar[y * sz + x] = 0.15f
                samCat[y * sz + x] = 0.84f
                yoloCat[y * sz + x] = 0.82f
                depthCat[y * sz + x] = 0.78f
            }
        }
        val catFused = StudioMattingMath.fuseStudioMatteWithInstanceSelection(
            rmbgAlpha = rmbgCatDippedEar,
            rmbgWidth = sz,
            rmbgHeight = sz,
            instanceAlpha = samCat,
            instanceWidth = sz,
            instanceHeight = sz,
            tapCropX = 32f / sz,
            tapCropY = 36f / sz,
            semanticObjectAlpha = yoloCat,
            semanticObjectWidth = sz,
            semanticObjectHeight = sz,
            depthAlpha = depthCat,
            depthWidth = sz,
            depthHeight = sz
        )
        assertTrue(
            "Dark cat ear corroborated by EdgeSAM + YOLO at cat depth must be rescued (${catFused.alpha[12 * sz + 24]})",
            catFused.alpha[12 * sz + 24] >= 0.65f
        )

        // C. 3D Depth background chunk veto: RMBG grabs chair behind subject (x=48..58, depth=0.22f)
        val rmbgWithChair = FloatArray(sz * sz)
        val samSubjectOnly = FloatArray(sz * sz)
        val yoloSubjectOnly = FloatArray(sz * sz)
        val depthWithChair = FloatArray(sz * sz) { 0.22f }
        for (y in 14..50) {
            for (x in 16..46) {
                rmbgWithChair[y * sz + x] = 0.96f
                samSubjectOnly[y * sz + x] = 0.94f
                yoloSubjectOnly[y * sz + x] = 0.92f
                depthWithChair[y * sz + x] = 0.82f
            }
            for (x in 47..58) {
                rmbgWithChair[y * sz + x] = 0.95f
                samSubjectOnly[y * sz + x] = 0.05f
                yoloSubjectOnly[y * sz + x] = 0.05f
                depthWithChair[y * sz + x] = 0.22f
            }
        }
        val chairPruned = StudioMattingMath.fuseStudioMatteWithInstanceSelection(
            rmbgAlpha = rmbgWithChair,
            rmbgWidth = sz,
            rmbgHeight = sz,
            instanceAlpha = samSubjectOnly,
            instanceWidth = sz,
            instanceHeight = sz,
            tapCropX = 30f / sz,
            tapCropY = 32f / sz,
            semanticObjectAlpha = yoloSubjectOnly,
            semanticObjectWidth = sz,
            semanticObjectHeight = sz,
            depthAlpha = depthWithChair,
            depthWidth = sz,
            depthHeight = sz
        )
        assertTrue("Subject core stays solid", chairPruned.alpha[32 * sz + 30] >= 0.85f)
        assertTrue(
            "Far-plane chair chunk grabbed only by RMBG must be sheared (${chairPruned.alpha[32 * sz + 52]})",
            chairPruned.alpha[32 * sz + 52] <= 0.15f
        )
    }

    @Test
    fun recurringPersonBackgroundMemoryPromotesAfterSecondGroupPhotoAndBlocksBurstStrangers() {
        val rng = java.util.Random(4242L)
        fun unitVec(): FloatArray = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        fun mix(a: FloatArray, b: FloatArray, cosTarget: Float): FloatArray {
            val dot = FaceClusteringEngine.cosineSimilarity(a, b)
            val orth = FaceClusteringEngine.l2Normalize(FloatArray(512) { b[it] - dot * a[it] })
            val sinTarget = kotlin.math.sqrt((1f - cosTarget * cosTarget).coerceAtLeast(0f))
            return FaceClusteringEngine.l2Normalize(FloatArray(512) { a[it] * cosTarget + orth[it] * sinTarget })
        }

        val vecA = unitVec()
        val vecB = unitVec()
        val vecSingleton = unitVec()
        val vecBurst = unitVec()

        val singleton = FaceClusteringEngine.ClusterCandidate("p_single", vecSingleton, sampleCount = 1, isNamed = false, photoIds = setOf("g1"))
        val burstOnly = FaceClusteringEngine.ClusterCandidate(
            "p_burst", vecBurst, sampleCount = 2, isNamed = false,
            photoIds = setOf("b1", "b2"), minPhotoEpochMs = 500_000L, maxPhotoEpochMs = 505_000L
        )
        val unnamedRecurringA = FaceClusteringEngine.ClusterCandidate(
            "p_rec_a", vecA, sampleCount = 2, isNamed = false,
            photoIds = setOf("a1", "a2"), minPhotoEpochMs = 1_000_000L, maxPhotoEpochMs = 1_200_000L
        )
        val rivalB = FaceClusteringEngine.ClusterCandidate(
            "p_rival_b", vecB, sampleCount = 3, isNamed = true,
            photoIds = setOf("r1", "r2", "r3"), minPhotoEpochMs = 1_000_000L, maxPhotoEpochMs = 2_000_000L
        )
        val namedSingleton = singleton.copy(personId = "p_named_single", isNamed = true)
        val pet = unnamedRecurringA.copy(
            personId = "p_cat",
            entityKind = com.luminagallery.drive.data.local.entity.PersonClusterEntity.KIND_PET_CAT
        )

        assertFalse(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(singleton))
        assertFalse(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(burstOnly))
        assertTrue(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(unnamedRecurringA))
        assertTrue(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(namedSingleton))
        assertFalse(FaceClusteringEngine.isRecurringKnownPersonForBackgroundMatch(pet))

        val strongA = mix(vecA, unitVec(), 0.60f)
        val dupStrongA = mix(vecA, unitVec(), 0.56f)
        val strongSingleton = mix(vecSingleton, unitVec(), 0.65f)
        val strongBurst = mix(vecBurst, unitVec(), 0.65f)
        val twinAB = FaceClusteringEngine.l2Normalize(FloatArray(512) { vecA[it] * 0.56f + vecB[it] * 0.55f })

        val sightings = listOf(
            FaceClusteringEngine.BackgroundMemorySighting("bg_a1", "photo_earlier_bg", strongA, 0.1f, 0.2f, 0.15f, 0.26f, 0.70f),
            FaceClusteringEngine.BackgroundMemorySighting("bg_a1_dup", "photo_earlier_bg", dupStrongA, 0.7f, 0.2f, 0.75f, 0.26f, 0.60f),
            FaceClusteringEngine.BackgroundMemorySighting("bg_single", "photo_single_bg", strongSingleton, 0.2f, 0.2f, 0.25f, 0.26f, 0.75f),
            FaceClusteringEngine.BackgroundMemorySighting("bg_burst", "photo_burst_bg", strongBurst, 0.2f, 0.2f, 0.25f, 0.26f, 0.75f),
            FaceClusteringEngine.BackgroundMemorySighting("bg_twin", "photo_twin_bg", twinAB, 0.2f, 0.2f, 0.25f, 0.26f, 0.75f)
        )
        val promotions = FaceClusteringEngine.findBackgroundMemoryMatchesForAllRecurringPeople(
            allClusters = listOf(singleton, burstOnly, unnamedRecurringA, rivalB),
            sightings = sightings
        )
        assertEquals("Expected ONLY the unambiguous earlier sighting of recurring unnamed Person A, got $promotions", 1, promotions.size)
        assertEquals("p_rec_a", promotions[0].targetPersonId)
        assertEquals("bg_a1", promotions[0].sighting.bgFaceId)
        assertEquals("photo_earlier_bg", promotions[0].sighting.itemId)
    }

    @Test
    fun nonFaceBirdSceneSuppressesBackgroundChildAndEdgeVisitorWhileProtectingHeldChild() {
        val bgChildBeanie = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.73f, 0.30f, 0.785f, 0.365f),
            sharpnessScore = 13f,
            ageBand = FaceAgeBand.YOUNG_CHILD,
            matchedPersonHeight = 0.25f,
            absEulerY = 12f,
            aiSubjectSaliency = 0.04f,
            maskForegroundFraction = 0.16f,
            relMaxDim = 0.060f,
            scenePersonCount = 2,
            aiDepthScore = 0.34f,
            sceneForegroundDepth = 0.78f
        )
        val bgEdgeVisitor = FaceSalienceInput(
            index = 1,
            box = FaceBox(0.925f, 0.15f, 0.985f, 0.215f),
            sharpnessScore = 8.8f,
            ageBand = FaceAgeBand.STANDARD,
            matchedPersonHeight = 0.29f,
            absEulerY = 18f,
            aiSubjectSaliency = 0.05f,
            maskForegroundFraction = 0.16f,
            relMaxDim = 0.062f,
            scenePersonCount = 2,
            aiDepthScore = 0.45f,
            sceneForegroundDepth = 0.78f
        )
        val bystanderDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(bgChildBeanie, bgEdgeVisitor))
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, bystanderDecisions[0]?.tier)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, bystanderDecisions[1]?.tier)

        val foregroundChildWithPet = bgChildBeanie.copy(
            index = 2,
            box = FaceBox(0.35f, 0.24f, 0.42f, 0.33f),
            aiDepthScore = 0.72f,
            aiSubjectSaliency = 0.14f,
            matchedPersonHeight = 0.42f
        )
        val fgDecision = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(foregroundChildWithPet))
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, fgDecision[2]?.tier)
    }

    @Test
    fun estimateSalientForegroundDepthUsesP65OfSalientPixels() {
        val w = 48
        val h = 48
        val depth = FloatArray(w * h) { 0.22f }
        val saliency = FloatArray(w * h) { 0.05f }
        for (y in 20 until 32) {
            for (x in 16 until 28) {
                saliency[y * w + x] = 0.85f
                depth[y * w + x] = 0.79f
            }
        }
        val fgDepth = com.luminagallery.drive.data.repository.ai.DepthSubjectScorer.estimateSalientForegroundDepth(
            depthMap = depth,
            depthW = w,
            depthH = h,
            saliencyMask = saliency,
            saliencyW = w,
            saliencyH = h
        )
        assertTrue("Expected salient foreground depth near 0.79f, was $fgDepth", fgDepth >= 0.75f)
    }

    @Test
    fun studioMattingRescuesDroppedDarkSleeveInSingleAndDualModelScenes() {
        val w = 48
        val h = 48
        val total = w * h
        val rmbg = FloatArray(total)
        val inst = FloatArray(total)
        val sem = FloatArray(total)
        val human = FloatArray(total)
        val depth = FloatArray(total) { 0.15f }

        // Main subject torso
        for (y in 12 until 36) {
            for (x in 14 until 30) {
                val idx = y * w + x
                rmbg[idx] = 0.96f
                inst[idx] = 0.94f
                sem[idx] = 0.92f
                human[idx] = 0.95f
                depth[idx] = 0.82f
            }
        }
        // Dark outstretched arm where RMBG dropped completely to 0.04 while EdgeSAM & Selfie Multiclass hold strong
        for (y in 20 until 26) {
            for (x in 30 until 36) {
                val idx = y * w + x
                rmbg[idx] = 0.04f
                inst[idx] = 0.86f
                sem[idx] = 0.84f
                human[idx] = 0.90f
                depth[idx] = 0.80f
            }
        }

        val fusedDual = StudioMattingMath.fuseStudioMatteWithInstanceSelection(
            rmbgAlpha = rmbg.copyOf(),
            rmbgWidth = w,
            rmbgHeight = h,
            instanceAlpha = inst,
            instanceWidth = w,
            instanceHeight = h,
            tapCropX = 0.45f,
            tapCropY = 0.50f,
            neighborBoxesInCrop = listOf(FaceBox(0.02f, 0.1f, 0.18f, 0.9f)),
            semanticObjectAlpha = sem,
            semanticObjectWidth = w,
            semanticObjectHeight = h,
            depthAlpha = depth,
            depthWidth = w,
            depthHeight = h,
            humanSemanticAlpha = human,
            humanSemanticWidth = w,
            humanSemanticHeight = h
        )
        val armIdx = 23 * w + 32
        assertTrue(
            "Expected dual-model matting to rescue dark outstretched arm >= 0.55f, got ${fusedDual.alpha[armIdx]}",
            fusedDual.alpha[armIdx] >= 0.55f
        )

        val fusedSingle = StudioMattingMath.fuseStudioMatteWithInstanceSelection(
            rmbgAlpha = rmbg.copyOf(),
            rmbgWidth = w,
            rmbgHeight = h,
            instanceAlpha = inst,
            instanceWidth = w,
            instanceHeight = h,
            tapCropX = 0.45f,
            tapCropY = 0.50f,
            neighborBoxesInCrop = listOf(FaceBox(0.02f, 0.1f, 0.18f, 0.9f)),
            semanticObjectAlpha = null,
            semanticObjectWidth = 0,
            semanticObjectHeight = 0,
            depthAlpha = depth,
            depthWidth = w,
            depthHeight = h,
            humanSemanticAlpha = null,
            humanSemanticWidth = 0,
            humanSemanticHeight = 0
        )
        assertTrue(
            "Expected single-model EdgeSAM extremity rescue >= 0.55f, got ${fusedSingle.alpha[armIdx]}",
            fusedSingle.alpha[armIdx] >= 0.55f
        )
    }

    @Test
    fun catAndAdultConsolidationThresholdsMatchRecallImprovements() {
        assertEquals(0.785f, PetRecognitionEngine.PET_DINOV2_CAT_AUTO_CONSOLIDATE_THRESHOLD, 1e-4f)
        assertEquals(0.855f, PetRecognitionEngine.PET_DINOV2_BASE_CAT_AUTO_CONSOLIDATE_THRESHOLD, 1e-4f)
        assertEquals(0.51f, FaceClusteringEngine.ARCFACE_AUTO_CONSOLIDATE_MULTI_THRESHOLD, 1e-4f)
        assertEquals(0.56f, FaceClusteringEngine.ARCFACE_AUTO_CONSOLIDATE_SINGLE_THRESHOLD, 1e-4f)
    }

    @Test
    fun retroactivePullMatchesUnlinkedFacesToEstablishedAnchorWhileBlockingSamePhotoDuplicates() {
        val baseAnchorEmb = FloatArray(512) { idx -> if (idx == 0) 1f else 0f }
        val orthogonalRival = FloatArray(512) { idx -> if (idx == 1) 1f else 0f }
        val samePersonUnlinkedEmb = FaceClusteringEngine.l2Normalize(
            FloatArray(512) { idx -> if (idx == 0) 0.85f else if (idx == 2) 0.52f else 0f }
        )
        val samePersonSmall3Emb = FaceClusteringEngine.l2Normalize(
            FloatArray(512) { idx -> if (idx == 0) 0.85f else if (idx == 3) 0.52f else 0f }
        )
        val threePhotoClusterCentroid = FaceClusteringEngine.l2Normalize(
            FloatArray(512) { idx -> if (idx == 0) 0.55f else if (idx == 3) 0.835f else 0f }
        )

        val anchor = FaceClusteringEngine.ClusterCandidate(
            personId = "anchor_alice",
            centroid = baseAnchorEmb,
            sampleCount = 6,
            isNamed = true,
            photoIds = setOf("photo_1", "photo_2", "photo_3", "photo_4", "photo_5", "photo_6")
        )
        val rival = FaceClusteringEngine.ClusterCandidate(
            personId = "anchor_bob",
            centroid = orthogonalRival,
            sampleCount = 6,
            isNamed = true,
            photoIds = setOf("bob_1", "bob_2", "bob_3", "bob_4", "bob_5", "bob_6")
        )
        val threePhotoUnnamed = FaceClusteringEngine.ClusterCandidate(
            personId = "small_unnamed_3",
            centroid = threePhotoClusterCentroid,
            sampleCount = 3,
            isNamed = false,
            photoIds = setOf("u1", "u2", "u3")
        )

        val unlinkedGroupFace = FaceClusteringEngine.RetroactiveFaceCandidate(
            faceId = "face_group_unlinked__bg_unlinked_",
            itemId = "photo_group_7",
            sourcePersonId = "",
            embedding = samePersonUnlinkedEmb,
            qualityScore = 0.82f
        )
        val duplicateInSamePhoto = unlinkedGroupFace.copy(
            faceId = "face_dup__bg_unlinked_",
            itemId = "photo_1"
        )
        val small3Face = FaceClusteringEngine.RetroactiveFaceCandidate(
            faceId = "face_small3_1",
            itemId = "u1",
            sourcePersonId = "small_unnamed_3",
            embedding = samePersonSmall3Emb,
            qualityScore = 0.84f
        )

        val pulled = FaceClusteringEngine.findRetroactiveFacesForAnchorsBatch(
            anchors = listOf(anchor),
            allClusters = listOf(anchor, rival, threePhotoUnnamed),
            candidateFaces = listOf(unlinkedGroupFace, duplicateInSamePhoto, small3Face),
            maxSourceSampleCount = 3
        )
        val pulledIds = pulled["anchor_alice"].orEmpty().map { it.faceId }.toSet()
        assertTrue("Expected unlinked group face to pull into matching anchor, got $pulledIds", "face_group_unlinked__bg_unlinked_" in pulledIds)
        assertTrue("Expected 3-photo unnamed face to pull with maxSourceSampleCount=3, got $pulledIds", "face_small3_1" in pulledIds)
        assertFalse("Same-photo duplicate must not pull into anchor", "face_dup__bg_unlinked_" in pulledIds)
    }

    @Test
    fun studioMatting_rescuesDarkCatEarWithYoloAndDepth_andPrunesProtrudingTowelLobe() {
        val sz = 96
        val rmbg = FloatArray(sz * sz)
        val sam = FloatArray(sz * sz)
        val yolo = FloatArray(sz * sz)
        val depth = FloatArray(sz * sz) { 0.30f }

        // Main cat body/head (x=32..68, y=24..82) agreed by all models + foreground depth
        for (y in 24..82) {
            for (x in 32..68) {
                val idx = y * sz + x
                rmbg[idx] = 0.96f
                sam[idx] = 0.94f
                yolo[idx] = 0.92f
                depth[idx] = 0.82f
            }
        }
        // Dark backlit left cat ear (x=36..44, y=10..23): RMBG & EdgeSAM dipped, YOLO + 3D Depth confirm!
        for (y in 10..23) {
            for (x in 36..44) {
                val idx = y * sz + x
                rmbg[idx] = 0.03f
                sam[idx] = 0.15f
                yolo[idx] = 0.72f
                depth[idx] = 0.78f
            }
        }
        // Protruding brown folded towel on the left cheek (x=6..24, y=44..64) on a same-plane table:
        // RMBG falsely included it (0.95), while BOTH EdgeSAM and YOLO reject it (0.04)
        for (y in 44..64) {
            for (x in 6..31) {
                val idx = y * sz + x
                rmbg[idx] = 0.95f
                sam[idx] = 0.04f
                yolo[idx] = 0.04f
                depth[idx] = 0.76f
            }
        }

        val fused = StudioMattingMath.fuseStudioMatteWithInstanceSelection(
            rmbgAlpha = rmbg,
            rmbgWidth = sz,
            rmbgHeight = sz,
            instanceAlpha = sam,
            instanceWidth = sz,
            instanceHeight = sz,
            tapCropX = 50f / sz,
            tapCropY = 50f / sz,
            semanticObjectAlpha = yolo,
            semanticObjectWidth = sz,
            semanticObjectHeight = sz,
            depthAlpha = depth,
            depthWidth = sz,
            depthHeight = sz
        )
        assertTrue(
            "Dark backlit cat ear confirmed by YOLO + 3D depth must be rescued (${fused.alpha[16 * sz + 40]})",
            fused.alpha[16 * sz + 40] >= 0.55f
        )
        assertTrue(
            "Protruding background towel rejected by both EdgeSAM & YOLO must be pruned (${fused.alpha[54 * sz + 14]})",
            fused.alpha[54 * sz + 14] <= 0.15f
        )
    }

    @Test
    fun studioMatting_doesRmbgDiverge_detectsSmallProtrusionAndMissedEar() {
        val sz = 64
        val base = FloatArray(sz * sz)
        for (y in 16..48) {
            for (x in 20..44) {
                base[y * sz + x] = 0.95f
            }
        }
        // Agreeing masks should NOT diverge
        assertFalse(
            StudioMattingMath.doesRmbgDivergeFromInstance(
                rmbgAlpha = base,
                rmbgWidth = sz,
                rmbgHeight = sz,
                instanceAlpha = base,
                instanceWidth = sz,
                instanceHeight = sz,
                semanticObjectAlpha = base,
                semanticObjectWidth = sz,
                semanticObjectHeight = sz
            )
        )

        // Small ~4% protruding RMBG-only lump (x=10..17, y=28..35) must trigger depth check
        val rmbgWithLump = base.copyOf()
        for (y in 28..35) {
            for (x in 10..17) {
                rmbgWithLump[y * sz + x] = 0.94f
            }
        }
        assertTrue(
            "Small protruding RMBG-only lobe must trigger divergence",
            StudioMattingMath.doesRmbgDivergeFromInstance(
                rmbgAlpha = rmbgWithLump,
                rmbgWidth = sz,
                rmbgHeight = sz,
                instanceAlpha = base,
                instanceWidth = sz,
                instanceHeight = sz,
                semanticObjectAlpha = base,
                semanticObjectWidth = sz,
                semanticObjectHeight = sz
            )
        )

        // Small ~4% missed ear by RMBG (x=22..29, y=8..15) must trigger depth check
        val yoloWithEar = base.copyOf()
        for (y in 8..15) {
            for (x in 22..29) {
                yoloWithEar[y * sz + x] = 0.85f
            }
        }
        assertTrue(
            "Small missed extremity in RMBG must trigger divergence",
            StudioMattingMath.doesRmbgDivergeFromInstance(
                rmbgAlpha = base,
                rmbgWidth = sz,
                rmbgHeight = sz,
                instanceAlpha = base,
                instanceWidth = sz,
                instanceHeight = sz,
                semanticObjectAlpha = yoloWithEar,
                semanticObjectWidth = sz,
                semanticObjectHeight = sz
            )
        )
    }

    @Test
    fun studioMatting_applyBrushStrokeToMask_addsAndErasesSmoothly() {
        val sz = 100
        val original = FloatArray(sz * sz) { i ->
            val x = i % sz
            val y = i / sz
            if (x in 30..70 && y in 30..70) 0.95f else 0f
        }
        val snapshotBefore = original.copyOf()

        // Add stroke across background (0.10..0.25, y=0.20)
        val added = StudioMattingMath.applyBrushStrokeToMask(
            baseFullAlpha = original,
            width = sz,
            height = sz,
            strokePointsNorm = listOf(0.10f to 0.20f, 0.25f to 0.20f),
            radiusNorm = 0.05f,
            addMode = true
        )
        assertTrue("Input mask must remain unmutated", original.contentEquals(snapshotBefore))
        assertTrue("Painted start must be restored >= 0.95", added[20 * sz + 10] >= 0.95f)
        assertTrue("Painted midpoint must be restored >= 0.95", added[20 * sz + 18] >= 0.95f)
        assertTrue("Painted end must be restored >= 0.95", added[20 * sz + 25] >= 0.95f)
        assertTrue("Existing subject core stays intact", added[50 * sz + 50] >= 0.95f)

        // Single-point erase tap in the middle of the subject (0.50, 0.50)
        val erased = StudioMattingMath.applyBrushStrokeToMask(
            baseFullAlpha = added,
            width = sz,
            height = sz,
            strokePointsNorm = listOf(0.50f to 0.50f),
            radiusNorm = 0.06f,
            addMode = false
        )
        assertTrue("Erased center must drop <= 0.05", erased[50 * sz + 50] <= 0.05f)
        assertTrue("Outside erase radius must stay solid", erased[35 * sz + 35] >= 0.95f)
    }

    @Test
    fun arcDeTriompheBackTurnedSubjectSuppressesTinyShoulderTouristWhileKeepingFullSizePeer() {
        // Photo A: back-turned brown-hoodie photographer (height=0.40) has no detected face,
        // while a tiny red-jacket tourist peeks past his shoulder with saliency/depth bleed.
        val tinyShoulderTourist = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.50f, 0.715f, 0.518f, 0.733f),
            sharpnessScore = 18f,
            aiSubjectSaliency = 0.85f, // U2-Net-P saliency bleed from hoodie
            aiDepthScore = 0.72f,
            matchedPersonHeight = 0.17f,
            scenePersonCount = 9,
            maxScenePersonHeight = 0.40f,
            hasLargerNonFaceForegroundPerson = true,
            isLandmarkOrScenicNonPortraitScene = true
        )
        val touristDecisions = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(tinyShoulderTourist))
        val touristDecision = touristDecisions.getValue(0)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, touristDecision.tier)
        assertTrue(touristDecision.isDistantBystander)
        assertEquals(PhotoSceneType.NON_FACE_MAIN_SUBJECT, touristDecision.sceneType)

        // Contrast: a real full-size friend standing beside a back-turned friend stays PRIMARY_SUBJECT!
        val fullSizeFriend = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.30f, 0.25f, 0.40f, 0.39f),
            sharpnessScore = 22f,
            aiSubjectSaliency = 0.90f,
            aiDepthScore = 0.80f,
            matchedPersonHeight = 0.42f,
            scenePersonCount = 2,
            maxScenePersonHeight = 0.45f,
            hasLargerNonFaceForegroundPerson = true,
            isLandmarkOrScenicNonPortraitScene = false
        )
        val friendDecision = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(fullSizeFriend)).getValue(0)
        assertEquals(FaceSalienceTier.PRIMARY_SUBJECT, friendDecision.tier)
        assertFalse(friendDecision.isDistantBystander)
    }

    @Test
    fun arcDeTriompheMonumentBottomCrowdStripSuppressesHighDepthTourist() {
        // Photo B: monument fills top 90%; tourists along bottom strip (centerY=0.93, pH=0.10)
        // get Depth Anything V2 = 0.98 because they are the lowest vertical pixels.
        val bottomStripTourist = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.452f, 0.916f, 0.484f, 0.952f),
            sharpnessScore = 16f,
            aiSubjectSaliency = 0.06f,
            aiDepthScore = 0.98f,
            matchedPersonHeight = 0.10f,
            scenePersonCount = 11,
            maxScenePersonHeight = 0.12f,
            hasLargerNonFaceForegroundPerson = false,
            isLandmarkOrScenicNonPortraitScene = true
        )
        val decision = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(bottomStripTourist)).getValue(0)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decision.tier)
        assertTrue(decision.isDistantBystander)
    }

    @Test
    fun unlinkedBackgroundPolicyBlocksStandardCrowdPasserbyWhileKeepingCoherentGroupPeer() {
        fun check(sceneType: PhotoSceneType, sal: Float = 0.72f, depth: Float = 0.85f) =
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = sceneType,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = true,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = false,
                aiSubjectSaliency = sal,
                aiDepthScore = depth,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false
            )

        assertFalse(
            "STANDARD_OR_CROWD passerby must NEVER leak into viewer/Unnamed clusters even with high sal/depth",
            check(PhotoSceneType.STANDARD_OR_CROWD)
        )
        assertFalse(check(PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS))
        assertFalse(check(PhotoSceneType.NON_FACE_MAIN_SUBJECT))
        assertTrue(
            "COHERENT_GROUP salient peer remains visible in viewer",
            check(PhotoSceneType.COHERENT_GROUP)
        )
    }

    @Test
    fun semanticRoleTieBreakerVetoesLoneSmallLandmarkTouristWhileProtectingPosedFriend() {
        val smallLandmarkTourist = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.50f, 0.68f, 0.535f, 0.73f),
            sharpnessScore = 18f,
            aiSubjectSaliency = 0.55f,
            aiDepthScore = 0.70f,
            matchedPersonHeight = 0.22f,
            scenePersonCount = 6,
            isLandmarkOrScenicNonPortraitScene = true
        )
        val primaryDecision = FaceSalienceDecision(
            tier = FaceSalienceTier.PRIMARY_SUBJECT,
            isPosedGroupMember = false,
            sceneType = PhotoSceneType.STANDARD_OR_CROWD
        )
        assertEquals(
            SemanticGroupRoleAction.VETO_AS_BYSTANDER,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = smallLandmarkTourist,
                decision = primaryDecision,
                maxPhotoRelWidth = 0.035f,
                roleMargin = -0.004f
            )
        )

        // Posed friend in a group (isPosedGroupMember = true) is protected from veto
        val posedFriend = smallLandmarkTourist.copy(box = FaceBox(0.42f, 0.38f, 0.46f, 0.44f))
        assertEquals(
            SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = posedFriend,
                decision = primaryDecision.copy(isPosedGroupMember = true, sceneType = PhotoSceneType.COHERENT_GROUP),
                maxPhotoRelWidth = 0.04f,
                roleMargin = -0.020f
            )
        )
    }

    @Test
    fun staleLoneMicroscopicStrangerPruneProtectsGroupPhotosAndNamedPeople() {
        val tinyBox = FaceBox(0.50f, 0.715f, 0.518f, 0.733f) // 1.8% width
        assertTrue(
            SmartRecognitionManager.shouldPruneStaleLoneMicroscopicStranger(
                faceId = "item1_face0",
                box = tinyBox,
                ownerSampleCount = 1,
                photoActiveFaceCount = 1,
                isUncuratedUnnamedHuman = true,
                isUserProtected = false
            )
        )
        // Protects multi-person group photos (>= 3 active faces)
        assertFalse(
            SmartRecognitionManager.shouldPruneStaleLoneMicroscopicStranger(
                faceId = "item1_face0",
                box = tinyBox,
                ownerSampleCount = 1,
                photoActiveFaceCount = 5,
                isUncuratedUnnamedHuman = true,
                isUserProtected = false
            )
        )
        // Protects named/curated people & multi-photo clusters
        assertFalse(
            SmartRecognitionManager.shouldPruneStaleLoneMicroscopicStranger(
                faceId = "item1_face0",
                box = tinyBox,
                ownerSampleCount = 1,
                photoActiveFaceCount = 1,
                isUncuratedUnnamedHuman = false,
                isUserProtected = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldPruneStaleLoneMicroscopicStranger(
                faceId = "item1_face0",
                box = tinyBox,
                ownerSampleCount = 3,
                photoActiveFaceCount = 1,
                isUncuratedUnnamedHuman = true,
                isUserProtected = false
            )
        )
        // Protects manual/tap tags & user anchors
        assertFalse(
            SmartRecognitionManager.shouldPruneStaleLoneMicroscopicStranger(
                faceId = "item1_tap_0",
                box = tinyBox,
                ownerSampleCount = 1,
                photoActiveFaceCount = 1,
                isUncuratedUnnamedHuman = true,
                isUserProtected = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldPruneStaleLoneMicroscopicStranger(
                faceId = "item1_face0",
                box = tinyBox,
                ownerSampleCount = 1,
                photoActiveFaceCount = 1,
                isUncuratedUnnamedHuman = true,
                isUserProtected = true
            )
        )
    }

    @Test
    fun scrfdYawEstimatorHandlesCollapsedEyeLeftAndRightProfilesSymmetrically() {
        // Real SCRFD collapsed-eye 5-point landmarks from the studio painting photo:
        // Boy facing right: eyes collapsed (0.80px apart), nose points right
        val boyYaw = ScrfdFaceDecoder.estimateYawFromFivePoints(
            eyeA = Point2D(131.1f, 269.4f),
            eyeB = Point2D(131.6f, 270.1f),
            nose = Point2D(132.1f, 277.5f),
            mouthMid = Point2D(122.4f, 279.65f)
        )
        // Lady facing left: eyes collapsed (1.11px apart), nose points left (previously misread as -8.7 deg!)
        val ladyYaw = ScrfdFaceDecoder.estimateYawFromFivePoints(
            eyeA = Point2D(339.0f, 250.9f),
            eyeB = Point2D(340.0f, 251.5f),
            nose = Point2D(334.7f, 258.1f),
            mouthMid = Point2D(339.55f, 264.75f)
        )
        assertTrue("Right-facing collapsed-eye boy must stay steep positive profile (>= +46 deg), got $boyYaw", boyYaw >= 46f)
        assertTrue("Left-facing collapsed-eye lady must stay steep negative profile (<= -46 deg), got $ladyYaw", ladyYaw <= -46f)

        // Normal 3/4 turn (eyeSpan >= 0.32 * vSpan) retains projective atan scale (~35..54 deg)
        val threeQuarterYaw = ScrfdFaceDecoder.estimateYawFromFivePoints(
            eyeA = Point2D(100f, 100f),
            eyeB = Point2D(126f, 100f),
            nose = Point2D(127f, 118f),
            mouthMid = Point2D(120f, 134f)
        )
        assertTrue("3/4 turn must stay in 32..54 deg, got $threeQuarterYaw", threeQuarterYaw in 32f..54f)
    }

    @Test
    fun downwardGazeSideProfilePassesNeuralGeometryWhileRejectingInvertedMouth() {
        // 84x98px face with collapsed eyes looking slightly downward (nose-to-mouth vertical gap = 0.045h)
        assertTrue(
            "Downward-gaze collapsed-eye foreground profile (dNM = 0.045h) must pass neural profile geometry",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 236f,
                bboxTop = 403f,
                bboxRight = 320f,
                bboxBottom = 501f,
                imageWidthPx = 1413f,
                imageHeightPx = 1890f,
                eulerY = 58f,
                eulerX = 0f,
                eyeA = Point2D(297.5f, 451.0f),
                eyeB = Point2D(299.0f, 453.0f),
                nose = Point2D(300.0f, 475.0f),
                mouth = Point2D(272.0f, 479.5f),
                hasClassification = true,
                minFacePx = 26f,
                allowPartialForegroundLandmarks = true,
                allowNeuralProfileGeometry = true
            )
        )
        // Inverted mouth (above nose) must still be rejected
        assertFalse(
            "Collapsed-eye candidate with mouth above nose must be rejected",
            FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = 236f,
                bboxTop = 403f,
                bboxRight = 320f,
                bboxBottom = 501f,
                imageWidthPx = 1413f,
                imageHeightPx = 1890f,
                eulerY = 58f,
                eulerX = 0f,
                eyeA = Point2D(297.5f, 451.0f),
                eyeB = Point2D(299.0f, 453.0f),
                nose = Point2D(300.0f, 475.0f),
                mouth = Point2D(272.0f, 470.0f),
                hasClassification = true,
                minFacePx = 26f,
                allowPartialForegroundLandmarks = true,
                allowNeuralProfileGeometry = true
            )
        )
    }

    @Test
    fun foregroundSubjectProfileRecoveryAcceptsMainSubjectsAndRejectsCrowdsAndLowNormBlobs() {
        assertTrue(
            "2-person studio subject leaning over table (matchedPersonHeight=0.23, norm=15.8) must recover cleanly",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58f,
                relWidth = 0.058f,
                minSidePx = 64f,
                scrfdConfidence = 0.78f,
                yoloPersonScore = 0.88f,
                matchedPersonHeight = 0.23f,
                juryRealHumanProb = 0.85f,
                aiSubjectSaliency = 0.72f,
                aiDepthScore = 0.65f,
                rawFeatureNorm = 15.8f,
                sharpnessScore = 14.0f,
                edgeAcuityScore = 26.0f,
                scenePersonCount = 2,
                isBackgroundPasserby = false,
                isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false,
                isFlagshipR50OrR100 = true
            )
        )
        // Sharp profile flagged `isUnclearBlurryOnly = true` by frontal norm floor (`14.0f`–`18.5f`) still recovers cleanly
        assertTrue(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58f, relWidth = 0.044f, minSidePx = 61f, scrfdConfidence = 0.76f,
                yoloPersonScore = 0.93f, matchedPersonHeight = 0.56f, juryRealHumanProb = 0.83f,
                aiSubjectSaliency = 0.68f, aiDepthScore = 0.60f, rawFeatureNorm = 14.0f,
                sharpnessScore = 14.0f, edgeAcuityScore = 26.0f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = true,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true
            )
        )
        // Table-occluded 2-person indoor subject (sal=0.00, dep=0.10, yolo=0.95, pH=0.31, norm=18.5) recovers cleanly
        assertTrue(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 61.2f, relWidth = 0.059f, minSidePx = 83f, scrfdConfidence = 0.79f,
                yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.88f,
                aiSubjectSaliency = 0.00f, aiDepthScore = 0.10f, rawFeatureNorm = 18.5f,
                sharpnessScore = 9.0f, edgeAcuityScore = 26.5f, scenePersonCount = 2,
                isBackgroundPasserby = true, isUnclearBlurryOnly = true,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.059f, hasCloserPrimaryFace = false
            )
        )
        // Standing studio subject (`isBackgroundPasserby = false`, `sal=0.04`, `dep=0.09`, `yolo=0.93`, `pH=0.56`, `norm=14.0`) ALSO recovers cleanly
        assertTrue(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 56.9f, relWidth = 0.044f, minSidePx = 61.9f, scrfdConfidence = 0.76f,
                yoloPersonScore = 0.93f, matchedPersonHeight = 0.56f, juryRealHumanProb = 0.83f,
                aiSubjectSaliency = 0.04f, aiDepthScore = 0.09f, rawFeatureNorm = 14.0f,
                sharpnessScore = 18.4f, edgeAcuityScore = 56.4f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = true,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.059f, hasCloserPrimaryFace = false
            )
        )
        // Background bystander behind a close-up portrait (`hasCloserPrimaryFace` or dwarfed width) stays rejected
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 61.2f, relWidth = 0.059f, minSidePx = 83f, scrfdConfidence = 0.79f,
                yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.88f,
                aiSubjectSaliency = 0.00f, aiDepthScore = 0.10f, rawFeatureNorm = 18.5f,
                sharpnessScore = 9.0f, edgeAcuityScore = 26.5f, scenePersonCount = 2,
                isBackgroundPasserby = true, isUnclearBlurryOnly = true,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.14f, hasCloserPrimaryFace = true
            )
        )
        // Optically blurry crop (`sharp = 6.0f`, `edge = 14.0f`) stays rejected
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58f, relWidth = 0.058f, minSidePx = 64f, scrfdConfidence = 0.78f,
                yoloPersonScore = 0.88f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.85f,
                aiSubjectSaliency = 0.72f, aiDepthScore = 0.65f, rawFeatureNorm = 15.8f,
                sharpnessScore = 6.0f, edgeAcuityScore = 14.0f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = true,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true
            )
        )
        // Rejects large street crowds (scenePersonCount >= 5)
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58f, relWidth = 0.058f, minSidePx = 64f, scrfdConfidence = 0.78f,
                yoloPersonScore = 0.88f, matchedPersonHeight = 0.23f, juryRealHumanProb = 0.85f,
                aiSubjectSaliency = 0.72f, aiDepthScore = 0.65f, rawFeatureNorm = 15.8f,
                sharpnessScore = 14.0f, edgeAcuityScore = 26.0f, scenePersonCount = 8,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true
            )
        )
        // Rejects landmark/scenic scenes and tiny distant passersby
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58f, relWidth = 0.058f, minSidePx = 64f, scrfdConfidence = 0.78f,
                yoloPersonScore = 0.88f, matchedPersonHeight = 0.23f, juryRealHumanProb = 0.85f,
                aiSubjectSaliency = 0.72f, aiDepthScore = 0.65f, rawFeatureNorm = 15.8f,
                sharpnessScore = 14.0f, edgeAcuityScore = 26.0f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = true, isFlagshipR50OrR100 = true
            )
        )
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58f, relWidth = 0.030f, minSidePx = 30f, scrfdConfidence = 0.78f,
                yoloPersonScore = 0.88f, matchedPersonHeight = 0.16f, juryRealHumanProb = 0.85f,
                aiSubjectSaliency = 0.00f, aiDepthScore = 0.10f, rawFeatureNorm = 15.8f,
                sharpnessScore = 14.0f, edgeAcuityScore = 26.0f, scenePersonCount = 2,
                isBackgroundPasserby = true, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true
            )
        )
        // Rejects low-norm ear-only blobs (norm = 12.5) and statues/posters (juryRealHumanProb = 0.45)
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58f, relWidth = 0.058f, minSidePx = 64f, scrfdConfidence = 0.78f,
                yoloPersonScore = 0.88f, matchedPersonHeight = 0.23f, juryRealHumanProb = 0.85f,
                aiSubjectSaliency = 0.72f, aiDepthScore = 0.65f, rawFeatureNorm = 12.5f,
                sharpnessScore = 14.0f, edgeAcuityScore = 26.0f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true
            )
        )
        assertFalse(
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 58f, relWidth = 0.058f, minSidePx = 64f, scrfdConfidence = 0.78f,
                yoloPersonScore = 0.88f, matchedPersonHeight = 0.23f, juryRealHumanProb = 0.45f,
                aiSubjectSaliency = 0.72f, aiDepthScore = 0.65f, rawFeatureNorm = 15.8f,
                sharpnessScore = 14.0f, edgeAcuityScore = 26.0f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true
            )
        )
    }

    @Test
    fun backlitForegroundSideProfileAndDriveThumbnailRecoverWithoutRelaxingBystanders() {
        // Soft backlit blond 60 deg profile (edge=15.5, sharp=14.3, norm=21.1, real=0.97, yolo=0.95, pH=0.31)
        for (passerby in listOf(false, true)) {
            assertTrue(
                "Strong backlit foreground profile (isBackgroundPasserby=$passerby) must recover cleanly",
                FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                    absEulerY = 60.1f, relWidth = 0.061f, minSidePx = 88f, scrfdConfidence = 0.79f,
                    yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.97f,
                    aiSubjectSaliency = 0.01f, aiDepthScore = 0.14f, rawFeatureNorm = 21.1f,
                    sharpnessScore = 14.3f, edgeAcuityScore = 15.5f, scenePersonCount = 2,
                    isBackgroundPasserby = passerby, isUnclearBlurryOnly = false,
                    isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                    maxRelWidth = 0.061f, hasCloserPrimaryFace = false
                )
            )
        }
        // Negative guards at edge=15.5f
        assertFalse(
            "Soft sharpness (8.0) must stay rejected at edge=15.5",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 60.1f, relWidth = 0.061f, minSidePx = 88f, scrfdConfidence = 0.79f,
                yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.97f,
                aiSubjectSaliency = 0.01f, aiDepthScore = 0.14f, rawFeatureNorm = 21.1f,
                sharpnessScore = 8.0f, edgeAcuityScore = 15.5f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.061f, hasCloserPrimaryFace = false
            )
        )
        assertFalse(
            "Low feature norm (15.0) must stay rejected at edge=15.5",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 60.1f, relWidth = 0.061f, minSidePx = 88f, scrfdConfidence = 0.79f,
                yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.97f,
                aiSubjectSaliency = 0.01f, aiDepthScore = 0.14f, rawFeatureNorm = 15.0f,
                sharpnessScore = 14.3f, edgeAcuityScore = 15.5f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.061f, hasCloserPrimaryFace = false
            )
        )
        assertFalse(
            "Lower SigLIP jury (0.72) must stay rejected at edge=15.5",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 60.1f, relWidth = 0.061f, minSidePx = 88f, scrfdConfidence = 0.79f,
                yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.72f,
                aiSubjectSaliency = 0.01f, aiDepthScore = 0.14f, rawFeatureNorm = 21.1f,
                sharpnessScore = 14.3f, edgeAcuityScore = 15.5f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.061f, hasCloserPrimaryFace = false
            )
        )
        assertFalse(
            "Closer primary face must block backlit edge relaxation",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 60.1f, relWidth = 0.061f, minSidePx = 88f, scrfdConfidence = 0.79f,
                yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.97f,
                aiSubjectSaliency = 0.01f, aiDepthScore = 0.14f, rawFeatureNorm = 21.1f,
                sharpnessScore = 14.3f, edgeAcuityScore = 15.5f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.14f, hasCloserPrimaryFace = true
            )
        )
        assertFalse(
            "isDistantBystander must block backlit edge relaxation",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 60.1f, relWidth = 0.061f, minSidePx = 88f, scrfdConfidence = 0.79f,
                yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.97f,
                aiSubjectSaliency = 0.01f, aiDepthScore = 0.14f, rawFeatureNorm = 21.1f,
                sharpnessScore = 14.3f, edgeAcuityScore = 15.5f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.061f, hasCloserPrimaryFace = false, isDistantBystander = true
            )
        )
        assertFalse(
            "Crowd count (scenePersonCount=6) must block backlit edge relaxation",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 60.1f, relWidth = 0.061f, minSidePx = 88f, scrfdConfidence = 0.79f,
                yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.97f,
                aiSubjectSaliency = 0.01f, aiDepthScore = 0.14f, rawFeatureNorm = 21.1f,
                sharpnessScore = 14.3f, edgeAcuityScore = 15.5f, scenePersonCount = 6,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.061f, hasCloserPrimaryFace = false
            )
        )
        assertFalse(
            "isCrowdOrStageScene must block backlit edge relaxation",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 60.1f, relWidth = 0.061f, minSidePx = 88f, scrfdConfidence = 0.79f,
                yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.97f,
                aiSubjectSaliency = 0.01f, aiDepthScore = 0.14f, rawFeatureNorm = 21.1f,
                sharpnessScore = 14.3f, edgeAcuityScore = 15.5f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.061f, hasCloserPrimaryFace = false, isCrowdOrStageScene = true
            )
        )
        assertFalse(
            "isLandmarkOrScenicNonPortraitScene must block backlit edge relaxation",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 60.1f, relWidth = 0.061f, minSidePx = 88f, scrfdConfidence = 0.79f,
                yoloPersonScore = 0.95f, matchedPersonHeight = 0.31f, juryRealHumanProb = 0.97f,
                aiSubjectSaliency = 0.01f, aiDepthScore = 0.14f, rawFeatureNorm = 21.1f,
                sharpnessScore = 14.3f, edgeAcuityScore = 15.5f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = true, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.061f, hasCloserPrimaryFace = false
            )
        )
        // Standing full-body profile on Drive thumbnail (minSidePx=40, pH=0.56, yolo=0.92, edge=46, relW=0.044)
        assertTrue(
            "Standing full-body profile on 1280px Drive thumbnail must recover cleanly",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 59.7f, relWidth = 0.044f, minSidePx = 40f, scrfdConfidence = 0.78f,
                yoloPersonScore = 0.92f, matchedPersonHeight = 0.56f, juryRealHumanProb = 0.85f,
                aiSubjectSaliency = 0.08f, aiDepthScore = 0.12f, rawFeatureNorm = 16.5f,
                sharpnessScore = 18.7f, edgeAcuityScore = 46.0f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.061f, hasCloserPrimaryFace = false
            )
        )
        // Tiny bystander stays blocked
        assertFalse(
            "Tiny bystander (minSidePx=30, pH=0.16) must stay rejected",
            FaceClusteringEngine.shouldShowForegroundSubjectProfile(
                absEulerY = 59.7f, relWidth = 0.044f, minSidePx = 30f, scrfdConfidence = 0.78f,
                yoloPersonScore = 0.92f, matchedPersonHeight = 0.16f, juryRealHumanProb = 0.85f,
                aiSubjectSaliency = 0.08f, aiDepthScore = 0.12f, rawFeatureNorm = 16.5f,
                sharpnessScore = 18.7f, edgeAcuityScore = 46.0f, scenePersonCount = 2,
                isBackgroundPasserby = false, isUnclearBlurryOnly = false,
                isLandmarkOrScenicNonPortraitScene = false, isFlagshipR50OrR100 = true,
                maxRelWidth = 0.061f, hasCloserPrimaryFace = false
            )
        )
    }

    @Test
    fun qwenRescuedSubjectStaysVisibleInViewerWhenDemotedFromTwoPersonPhoto() {
        val dummyEmb = FloatArray(512) { if (it == 0) 1f else 0f }
        val base = FaceClusteringEngine.SingleShotBystanderCandidate(
            personId = "p1",
            faceId = "item1_vlmr_0_abc123",
            itemId = "item1",
            embedding = dummyEmb,
            bboxLeft = 0.235f,
            bboxTop = 0.402f,
            bboxRight = 0.296f,
            bboxBottom = 0.456f,
            qualityScore = 0.50f,
            photoActiveFaceCount = 2,
            isCrowdOrStageOrVenueScene = false,
            isDegradedNoDrift = true,
            photoMaxFaceRelWidth = 0.061f,
            isVlmRescuedSubject = true
        )
        assertTrue(
            "Qwen-rescued subject in 2-person non-crowd photo must stay visible as _bg_unlinked",
            FaceClusteringEngine.shouldKeepDemotedGroupFaceVisibleInViewer(base)
        )
        assertFalse(
            "Non-VLM-rescued 2-person singleton must not be kept visible",
            FaceClusteringEngine.shouldKeepDemotedGroupFaceVisibleInViewer(base.copy(isVlmRescuedSubject = false))
        )
        assertFalse(
            "VLM-rescued face in crowd/stage/venue scene must not override crowd suppression",
            FaceClusteringEngine.shouldKeepDemotedGroupFaceVisibleInViewer(base.copy(isCrowdOrStageOrVenueScene = true))
        )
        assertFalse(
            "Tiny VLM-rescued speck (relW=0.018) must not be kept visible",
            FaceClusteringEngine.shouldKeepDemotedGroupFaceVisibleInViewer(base.copy(bboxRight = 0.253f))
        )
    }

    @Test
    fun backlitSoftBackRowMemberInCoherentGroupStaysPrimaryWhileFarRightWalkersRemainBystanders() {
        fun member(
            idx: Int,
            cx: Float,
            cy: Float,
            w: Float,
            h: Float,
            sal: Float,
            dep: Float,
            yolo: Float,
            pH: Float,
            norm: Float,
            sharp: Float,
            edge: Float
        ) = FaceSalienceInput(
            index = idx,
            box = FaceBox(cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f),
            sharpnessScore = sharp,
            edgeAcuityScore = edge,
            matchedPersonHeight = pH,
            absEulerY = 8f,
            aiSubjectSaliency = sal,
            relMaxDim = ((w * 2560f + h * 1440f) * 0.5f) / 2560f,
            scenePersonCount = 17,
            aiDepthScore = dep,
            rawFeatureNorm = norm,
            yoloPersonScore = yolo,
            maxScenePersonHeight = 0.60f,
            hasLargerNonFaceForegroundPerson = true,
            isLandmarkOrScenicNonPortraitScene = true
        )

        val hotelFaces = listOf(
            // Front row (6)
            member(0, 0.259f, 0.456f, 0.0429f, 0.0795f, 0.97f, 0.41f, 0.93f, 0.60f, 24.4f, 18f, 38f),
            member(1, 0.360f, 0.493f, 0.0308f, 0.0670f, 0.99f, 0.33f, 0.73f, 0.39f, 26.0f, 18f, 38f),
            member(2, 0.408f, 0.476f, 0.0250f, 0.0589f, 0.95f, 0.29f, 0.90f, 0.56f, 26.7f, 18f, 38f),
            member(3, 0.502f, 0.465f, 0.0277f, 0.0587f, 0.96f, 0.29f, 0.90f, 0.56f, 26.0f, 18f, 38f),
            member(4, 0.572f, 0.515f, 0.0229f, 0.0484f, 0.96f, 0.26f, 0.90f, 0.56f, 26.0f, 18f, 38f),
            member(5, 0.625f, 0.485f, 0.0248f, 0.0504f, 0.96f, 0.21f, 0.90f, 0.56f, 25.5f, 18f, 38f),
            // Mid row (5)
            member(6, 0.342f, 0.405f, 0.0235f, 0.0446f, 0.97f, 0.18f, 0.73f, 0.41f, 26.5f, 16f, 34f),
            member(7, 0.421f, 0.391f, 0.0206f, 0.0455f, 0.80f, 0.17f, 0.90f, 0.56f, 24.9f, 16f, 34f),
            member(8, 0.479f, 0.425f, 0.0186f, 0.0363f, 0.95f, 0.21f, 0.90f, 0.56f, 19.5f, 12f, 26f),
            member(9, 0.561f, 0.443f, 0.0185f, 0.0441f, 0.85f, 0.14f, 0.90f, 0.56f, 26.7f, 16f, 34f),
            member(10, 0.599f, 0.429f, 0.0163f, 0.0387f, 0.90f, 0.10f, 0.90f, 0.56f, 20.2f, 14f, 30f),
            // Back row (5, where #15 is the backlit softer striped-shirt member)
            member(11, 0.379f, 0.289f, 0.0150f, 0.0343f, 0.34f, 0.11f, 0.60f, 0.21f, 20.6f, 44.1f, 75.9f),
            member(12, 0.421f, 0.277f, 0.0169f, 0.0366f, 0.36f, 0.12f, 0.50f, 0.17f, 22.1f, 36.3f, 59.7f),
            member(13, 0.458f, 0.292f, 0.0163f, 0.0371f, 0.55f, 0.09f, 0.55f, 0.22f, 23.5f, 25.6f, 42.6f),
            member(14, 0.519f, 0.293f, 0.0167f, 0.0363f, 0.37f, 0.08f, 0.60f, 0.21f, 24.9f, 29.6f, 49.5f),
            member(15, 0.580f, 0.323f, 0.0170f, 0.0384f, 0.64f, 0.08f, 0.90f, 0.56f, 20.3f, 3.0f, 14.3f),
            // Two far-right un-huddled walking bystanders
            member(98, 0.821f, 0.374f, 0.0119f, 0.0274f, 0.00f, 0.03f, 0.77f, 0.21f, 23.6f, 18f, 34f),
            member(99, 0.877f, 0.354f, 0.0151f, 0.0288f, 0.00f, 0.02f, 0.77f, 0.23f, 25.1f, 18f, 34f)
        )

        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(hotelFaces)
        for (i in 0..15) {
            val d = decisions.getValue(i)
            assertEquals("Group photo must classify as COHERENT_GROUP", PhotoSceneType.COHERENT_GROUP, d.sceneType)
            assertEquals("Group member #$i must stay PRIMARY_SUBJECT", FaceSalienceTier.PRIMARY_SUBJECT, d.tier)
            assertTrue("Group member #$i must be posed group member", d.isPosedGroupMember)
            assertFalse("Group member #$i must not be flagged distant bystander", d.isDistantBystander)
        }
        for (bystanderId in listOf(98, 99)) {
            assertEquals(
                "Far-right walker #$bystanderId must stay BACKGROUND_PASSERBY",
                FaceSalienceTier.BACKGROUND_PASSERBY,
                decisions.getValue(bystanderId).tier
            )
        }

        // Backlit salient high-norm back-row member must NOT be downgraded to unclear-blurry attach-only,
        // while a low-saliency bystander or truly blurred low-norm face still is!
        assertFalse(
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 43.3f, faceHeightPx = 55.4f, imageWidthPx = 2560f,
                sharpnessScore = 3.0f, contrastScore = 12.4f, edgeAcuityScore = 14.3f,
                minAxisEdgeAcuity = 8.5f, maxAxisEdgeAcuity = 12.3f, meanLuma = 128f,
                rawFeatureNorm = 20.3f, isFlagshipR50OrR100 = true, isFlagshipR100 = true,
                scrfdConfidence = 0.769f, aiSubjectSaliency = 0.64f
            )
        )
        assertTrue(
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 43.3f, faceHeightPx = 55.4f, imageWidthPx = 2560f,
                sharpnessScore = 3.0f, contrastScore = 12.4f, edgeAcuityScore = 14.3f,
                minAxisEdgeAcuity = 8.5f, maxAxisEdgeAcuity = 12.3f, meanLuma = 128f,
                rawFeatureNorm = 20.3f, isFlagshipR50OrR100 = true, isFlagshipR100 = true,
                scrfdConfidence = 0.769f, aiSubjectSaliency = 0.05f
            )
        )
        assertTrue(
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 43.3f, faceHeightPx = 55.4f, imageWidthPx = 2560f,
                sharpnessScore = 3.0f, contrastScore = 12.4f, edgeAcuityScore = 14.3f,
                minAxisEdgeAcuity = 8.5f, maxAxisEdgeAcuity = 12.3f, meanLuma = 128f,
                rawFeatureNorm = 16.0f, isFlagshipR50OrR100 = true, isFlagshipR100 = true,
                scrfdConfidence = 0.769f, aiSubjectSaliency = 0.64f
            )
        )

        // Salient member inside COHERENT_GROUP is never vetoed by semantic role tie-breaker
        assertEquals(
            SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = hotelFaces[15],
                decision = decisions.getValue(15).copy(isPosedGroupMember = false),
                maxPhotoRelWidth = 0.0429f,
                roleMargin = -0.025f
            )
        )
    }

    @Test
    fun rescan2560pxAndOccludedYoloBackRowFaceSurvivesUnclearGateAndStaysPrimary() {
        // Exact shipped model readings measured on the back-right striped-shirt woman at 2560x1440 Rescan
        // (sharp=3.6, contrast=11.81, edge=12.26, minAx=7.05, maxAx=10.7, sal=0.736, norm=20.41/19.62):
        assertFalse(
            "2560px Rescan R100 camera photo must keep high-norm salient back-row member eligible",
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 43.4f, faceHeightPx = 55.4f, imageWidthPx = 2560f,
                sharpnessScore = 3.60f, contrastScore = 11.81f, edgeAcuityScore = 12.26f,
                minAxisEdgeAcuity = 7.05f, maxAxisEdgeAcuity = 10.70f, meanLuma = 128.1f,
                rawFeatureNorm = 20.41f, isFlagshipR50OrR100 = true, isFlagshipR100 = true,
                scrfdConfidence = 0.762f, isMessengerMedia = false, aiSubjectSaliency = 0.736f
            )
        )
        assertFalse(
            "WhatsApp/Messenger copy must also keep high-norm salient back-row member eligible",
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 43.4f, faceHeightPx = 55.4f, imageWidthPx = 2560f,
                sharpnessScore = 3.60f, contrastScore = 11.81f, edgeAcuityScore = 12.26f,
                minAxisEdgeAcuity = 7.05f, maxAxisEdgeAcuity = 10.70f, meanLuma = 128.1f,
                rawFeatureNorm = 20.41f, isFlagshipR50OrR100 = true, isFlagshipR100 = true,
                scrfdConfidence = 0.762f, isMessengerMedia = true, aiSubjectSaliency = 0.736f
            )
        )
        assertFalse(
            "Bundled R50 fallback at norm=19.62 must also keep salient back-row member eligible",
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 43.4f, faceHeightPx = 55.4f, imageWidthPx = 2560f,
                sharpnessScore = 3.60f, contrastScore = 11.81f, edgeAcuityScore = 12.26f,
                minAxisEdgeAcuity = 7.05f, maxAxisEdgeAcuity = 10.70f, meanLuma = 128.1f,
                rawFeatureNorm = 19.62f, isFlagshipR50OrR100 = true, isFlagshipR100 = false,
                scrfdConfidence = 0.762f, isMessengerMedia = false, aiSubjectSaliency = 0.736f
            )
        )
        // Low-saliency walker and genuinely low-norm blur must STILL be rejected/demoted
        assertTrue(
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 43.4f, faceHeightPx = 55.4f, imageWidthPx = 2560f,
                sharpnessScore = 3.60f, contrastScore = 11.81f, edgeAcuityScore = 12.26f,
                minAxisEdgeAcuity = 7.05f, maxAxisEdgeAcuity = 10.70f, meanLuma = 128.1f,
                rawFeatureNorm = 20.41f, isFlagshipR50OrR100 = true, isFlagshipR100 = true,
                scrfdConfidence = 0.762f, isMessengerMedia = false, aiSubjectSaliency = 0.001f
            )
        )
        assertTrue(
            FaceClusteringEngine.isUnclearBlurryAttachOnlyFace(
                faceWidthPx = 43.4f, faceHeightPx = 55.4f, imageWidthPx = 2560f,
                sharpnessScore = 3.60f, contrastScore = 11.81f, edgeAcuityScore = 12.26f,
                minAxisEdgeAcuity = 7.05f, maxAxisEdgeAcuity = 10.70f, meanLuma = 128.1f,
                rawFeatureNorm = 16.50f, isFlagshipR50OrR100 = true, isFlagshipR100 = true,
                scrfdConfidence = 0.762f, isMessengerMedia = false, aiSubjectSaliency = 0.736f
            )
        )

        // Salience check with exact occluded YOLO11s (0.340) & YOLO11m (0.551) scores and 2560px quality
        fun rescanInput(idx: Int, cx: Float, cy: Float, w: Float, h: Float, sal: Float, dep: Float, yolo: Float, pH: Float, norm: Float, sharp: Float, edge: Float) =
            FaceSalienceInput(
                index = idx,
                box = FaceBox(cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f),
                sharpnessScore = sharp, edgeAcuityScore = edge, matchedPersonHeight = pH, absEulerY = 2.2f,
                aiSubjectSaliency = sal, relMaxDim = ((w * 2560f + h * 1440f) * 0.5f) / 2560f,
                scenePersonCount = 16, aiDepthScore = dep, rawFeatureNorm = norm, yoloPersonScore = yolo,
                maxScenePersonHeight = 0.60f, hasLargerNonFaceForegroundPerson = true,
                isLandmarkOrScenicNonPortraitScene = true
            )

        for (occludedYolo in listOf(0.551f, 0.340f)) {
            val faces = listOf(
                rescanInput(0, 0.259f, 0.456f, 0.0429f, 0.0795f, 0.97f, 0.41f, 0.93f, 0.60f, 24.4f, 18f, 38f),
                rescanInput(1, 0.360f, 0.493f, 0.0308f, 0.0670f, 0.99f, 0.33f, 0.73f, 0.39f, 26.0f, 18f, 38f),
                rescanInput(2, 0.408f, 0.476f, 0.0250f, 0.0589f, 0.95f, 0.29f, 0.90f, 0.56f, 26.7f, 18f, 38f),
                rescanInput(3, 0.502f, 0.465f, 0.0277f, 0.0587f, 0.96f, 0.29f, 0.90f, 0.56f, 26.0f, 18f, 38f),
                rescanInput(4, 0.572f, 0.515f, 0.0229f, 0.0484f, 0.96f, 0.26f, 0.90f, 0.56f, 26.0f, 18f, 38f),
                rescanInput(5, 0.625f, 0.485f, 0.0248f, 0.0504f, 0.96f, 0.21f, 0.90f, 0.56f, 25.5f, 18f, 38f),
                rescanInput(6, 0.342f, 0.405f, 0.0235f, 0.0446f, 0.97f, 0.18f, 0.73f, 0.41f, 26.5f, 16f, 34f),
                rescanInput(7, 0.421f, 0.391f, 0.0206f, 0.0455f, 0.85f, 0.17f, 0.90f, 0.56f, 24.9f, 16f, 34f),
                rescanInput(8, 0.479f, 0.425f, 0.0186f, 0.0363f, 0.93f, 0.21f, 0.90f, 0.56f, 23.6f, 12f, 26f),
                rescanInput(9, 0.561f, 0.443f, 0.0185f, 0.0441f, 0.85f, 0.14f, 0.90f, 0.56f, 26.7f, 16f, 34f),
                rescanInput(10, 0.599f, 0.429f, 0.0163f, 0.0387f, 0.90f, 0.10f, 0.90f, 0.56f, 20.2f, 14f, 30f),
                rescanInput(11, 0.379f, 0.289f, 0.0150f, 0.0343f, 0.63f, 0.11f, 0.60f, 0.21f, 20.6f, 28f, 48f),
                rescanInput(12, 0.421f, 0.277f, 0.0169f, 0.0366f, 0.59f, 0.12f, 0.50f, 0.17f, 22.1f, 24f, 42f),
                rescanInput(13, 0.458f, 0.292f, 0.0163f, 0.0371f, 0.80f, 0.09f, 0.55f, 0.22f, 23.5f, 22f, 38f),
                rescanInput(14, 0.519f, 0.293f, 0.0167f, 0.0363f, 0.52f, 0.08f, 0.60f, 0.21f, 24.9f, 24f, 40f),
                rescanInput(15, 0.580f, 0.323f, 0.0170f, 0.0384f, 0.736f, 0.08f, occludedYolo, 0.182f, 20.41f, 3.60f, 12.26f),
                rescanInput(98, 0.821f, 0.374f, 0.0119f, 0.0274f, 0.001f, 0.02f, 0.77f, 0.21f, 24.1f, 18f, 34f),
                rescanInput(99, 0.877f, 0.354f, 0.0151f, 0.0288f, 0.001f, 0.01f, 0.77f, 0.23f, 25.1f, 18f, 34f)
            )
            val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
            for (i in 0..15) {
                assertEquals("Member #$i (yolo=$occludedYolo) must stay PRIMARY_SUBJECT", FaceSalienceTier.PRIMARY_SUBJECT, decisions.getValue(i).tier)
            }
            assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decisions.getValue(98).tier)
            assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decisions.getValue(99).tier)
        }
    }
}
