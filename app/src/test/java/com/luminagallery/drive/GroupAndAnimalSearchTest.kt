package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.SemanticEmbeddingCodec
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary.SearchTerm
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
}
