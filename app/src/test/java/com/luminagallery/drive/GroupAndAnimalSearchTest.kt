package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary.SearchTerm
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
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
}
