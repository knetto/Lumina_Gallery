package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression & verification suite for v2.10.32:
 *  1. Merged wide-angle couple selfie partner YOLO sharing (prevents 1-to-1 exclusivity from
 *     dropping Guy #2 to `yoloPersonScore = 0f` -> `verifyIsolatedFace` rejection).
 *  2. Strict face verification on "Tap anywhere to scan missed" (both Stages 1–6 SigLIP-2 Face
 *     Jury gate and Stage 7 Person-Head fallback reject non-face walls/speakers/shirts/shoulders/
 *     chests/beer-glasses/jackets/hair/backs-of-head while keeping real missed faces linkable).
 *  3. Surgical purple-stage concert audience bystander suppression (`20251219_214850.jpg` steep
 *     side-profile spectator & `20251219_214854.jpg` bottom-edge-sliced spectator) with zero
 *     regressions on concert selfies, frontal portraits, known friends, or non-concert scenes.
 */
class V21032CoupleTapAndStageFixesTest {

    @Test
    fun mergedCoupleSelfieSharesWideYoloBodyWithSecondForegroundPartnerOnly() {
        // Exact YOLO11m-seg person & SCRFD/YuNet boxes measured on media_1798805609740_d2e7cd00.jpg
        val mergedPerson = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.005f, 0.204f, 0.994f, 0.995f),
            score = 0.945f
        )
        val guy1Face = PersonMemoryEngine.FaceBox(0.003f, 0.217f, 0.493f, 0.520f)
        val guy2Face = PersonMemoryEngine.FaceBox(0.373f, 0.386f, 0.797f, 0.613f)

        // Strict 1-to-1 matching assigns the single person ONLY to Guy #1
        val strictMatches = SemanticSegmentationEngine.matchFacesToScenePersons(
            faceBoxes = mapOf(0 to guy1Face, 1 to guy2Face),
            persons = listOf(mergedPerson)
        )
        assertEquals(1, strictMatches.size)
        assertNotNull("Guy #1 wins primary 1-to-1 person ownership", strictMatches[0])
        assertNull("Strict 1-to-1 leaves Guy #2 unmatched", strictMatches[1])

        // Merged-couple sharing gives Guy #2 the shared 0.945 YOLO person corroboration!
        val combinedMatches = SemanticSegmentationEngine.matchFacesToScenePersonsWithMergedCouples(
            faceBoxes = mapOf(0 to guy1Face, 1 to guy2Face),
            persons = listOf(mergedPerson)
        )
        assertEquals(2, combinedMatches.size)
        assertEquals(0.945f, combinedMatches[0]?.person?.score ?: 0f, 1e-4f)
        assertEquals(0.945f, combinedMatches[1]?.person?.score ?: 0f, 1e-4f)

        // Negative control 1: Tiny distant bystander peeking over a foreground subject's shoulder
        // MUST NOT inherit the foreground subject's YOLO body!
        val tinyShoulderBystander = PersonMemoryEngine.FaceBox(0.68f, 0.24f, 0.73f, 0.31f)
        val withBystander = SemanticSegmentationEngine.matchFacesToScenePersonsWithMergedCouples(
            faceBoxes = mapOf(0 to guy1Face, 1 to tinyShoulderBystander),
            persons = listOf(mergedPerson)
        )
        assertNotNull(withBystander[0])
        assertNull(
            "Tiny distant shoulder-peeking bystander must NEVER inherit foreground couple body",
            withBystander[1]
        )

        // Negative control 2: Overlapping duplicate box on the same person must NOT share
        val overlappingDup = PersonMemoryEngine.FaceBox(0.05f, 0.24f, 0.48f, 0.50f)
        val withDup = SemanticSegmentationEngine.matchFacesToScenePersonsWithMergedCouples(
            faceBoxes = mapOf(0 to guy1Face, 1 to overlappingDup),
            persons = listOf(mergedPerson)
        )
        assertNull("Overlapping duplicate box must NOT share merged couple body", withDup[1])

        // Negative control 3: Narrow solo standing person (`pw = 0.38 < 0.50`) must NOT share
        val narrowSolo = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.10f, 0.15f, 0.48f, 0.92f),
            score = 0.92f
        )
        val soloFace = PersonMemoryEngine.FaceBox(0.16f, 0.18f, 0.34f, 0.36f)
        val adjacentFace = PersonMemoryEngine.FaceBox(0.36f, 0.22f, 0.50f, 0.38f)
        val narrowMatches = SemanticSegmentationEngine.matchFacesToScenePersonsWithMergedCouples(
            faceBoxes = mapOf(0 to soloFace, 1 to adjacentFace),
            persons = listOf(narrowSolo)
        )
        assertNull("Narrow solo person box must NOT share body with adjacent face", narrowMatches[1])
    }

    @Test
    fun tapStage7RejectsAllNonFaceMistapsWhileAllowingConfirmedRealFaces() {
        // Real SigLIP-2 measurements from all 11 non-face negative tap points tested on real photos:
        data class NegTap(
            val name: String,
            val realP: Float,
            val reject: Boolean,
            val boh: Boolean,
            val tReal: Float,
            val nfo: Float
        )
        val realNegTaps = listOf(
            NegTap("speaker", 0.559f, false, true, 0.0966f, 0.1097f),
            NegTap("dark_ceiling", 0.329f, true, true, 0.0727f, 0.0945f),
            NegTap("hair_crown", 0.690f, false, true, 0.0875f, 0.1000f),
            NegTap("white_shirt_chest", 0.370f, true, true, 0.0719f, 0.0877f),
            NegTap("beer_glass", 0.581f, false, true, 0.0934f, 0.0988f),
            NegTap("dark_jacket", 0.558f, false, true, 0.0838f, 0.0822f),
            NegTap("neck_shoulder_gap", 0.653f, false, true, 0.0880f, 0.0970f),
            NegTap("back_of_head", 0.146f, true, true, 0.0466f, 0.0463f),
            NegTap("jacket_torso", 0.044f, true, true, 0.0380f, 0.0507f),
            NegTap("purple_wall", 0.245f, true, true, 0.0790f, 0.0911f),
            NegTap("dark_audience", 0.511f, false, true, 0.0870f, 0.0975f)
        )
        for (neg in realNegTaps) {
            assertFalse(
                "Stage 7 must reject non-face tap on ${neg.name}",
                FaceClusteringEngine.isTapStage7PersonHeadFallbackAllowed(
                    juryAvailable = true,
                    verdictReject = neg.reject,
                    realHumanProb = neg.realP,
                    isBackOfHeadHair = neg.boh,
                    nonFaceObjectScore = neg.nfo,
                    tightRealHumanScore = neg.tReal,
                    clearFaceOccProb = 0.20f,
                    isSigLip2 = true,
                    faceMeshConfirmed = false,
                    hasExplicitFacialFeatureLabel = false,
                    distinctFacialAnatomyCount = 0
                )
            )
            // Even if ML Kit happened to fire noisy labels on a shoulder/shirt, SigLIP-2 STILL blocks it!
            assertFalse(
                "Stage 7 must reject ${neg.name} via SigLIP-2 even with noisy ML Kit labels",
                FaceClusteringEngine.isTapStage7PersonHeadFallbackAllowed(
                    juryAvailable = true,
                    verdictReject = neg.reject,
                    realHumanProb = neg.realP,
                    isBackOfHeadHair = neg.boh,
                    nonFaceObjectScore = neg.nfo,
                    tightRealHumanScore = neg.tReal,
                    clearFaceOccProb = 0.50f,
                    isSigLip2 = true,
                    faceMeshConfirmed = false,
                    hasExplicitFacialFeatureLabel = true,
                    distinctFacialAnatomyCount = 2
                )
            )
        }

        // Skin-only / Hair-only tap without explicit facial feature (Eye/Mouth/Nose/Beard/Face) must be rejected
        assertFalse(
            "Stage 7 must reject skin/hair-only tap lacking explicit facial anatomy",
            FaceClusteringEngine.isTapStage7PersonHeadFallbackAllowed(
                juryAvailable = true,
                verdictReject = false,
                realHumanProb = 0.78f,
                isBackOfHeadHair = false,
                nonFaceObjectScore = 0.082f,
                tightRealHumanScore = 0.105f,
                clearFaceOccProb = 0.70f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                hasExplicitFacialFeatureLabel = false,
                distinctFacialAnatomyCount = 1
            )
        )

        // Positive control: Genuine occluded/bearded human face (e.g. Sinterklaas) corroborated by
        // BOTH SigLIP-2 real-face signals AND explicit facial anatomy (Eye/Beard/Skin) passes Stage 7!
        assertTrue(
            "Stage 7 must allow genuine bearded/costumed face confirmed by SigLIP-2 + facial anatomy",
            FaceClusteringEngine.isTapStage7PersonHeadFallbackAllowed(
                juryAvailable = true,
                verdictReject = false,
                realHumanProb = 0.84f,
                isBackOfHeadHair = false,
                nonFaceObjectScore = 0.091f,
                tightRealHumanScore = 0.108f,
                clearFaceOccProb = 0.62f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                hasExplicitFacialFeatureLabel = true,
                distinctFacialAnatomyCount = 3
            )
        )
    }

    @Test
    fun tapStage1To6JuryAcceptsRealMissedFacesAndRejectsBackOfHeadOrObjects() {
        // Positive 1: Guy #2 sideways leaning face (YuNet 0.807, upright roll +69.5°, SigLIP realP=0.835)
        assertTrue(
            "Sideways YuNet face on tap must pass Stage 1-6 SigLIP-2 Jury",
            FaceClusteringEngine.isTapDetectedHumanFaceJuryAllowed(
                verdictReject = false,
                realHumanProb = 0.835f,
                topNonHuman = SubjectVerificationJury.FaceConcept.ILLUSTRATION,
                isBackOfHeadHair = false,
                isStrongBackOfHeadHair = false,
                nonFaceObjectScore = 0.0893f,
                tightRealHumanScore = 0.1059f,
                clearFaceOccProb = 0.76f,
                isMaskedOrHeavilyOccluded = false,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                strongNeuralScore = 0.807f,
                landmarkCompletenessCount = 4,
                absEulerY = 2.4f,
                yoloPersonScore = 0.945f,
                allowBeardedOrOccludedBypass = false,
                distinctFacialAnatomyCount = 2
            )
        )

        // Positive 2: Heavily bearded/costumed Sinterklaas (SCRFD 0.48 + 4 landmarks + 3 anatomy cues)
        assertTrue(
            "Bearded/costumed face (Sinterklaas) with 3 anatomy cues must pass tap Jury",
            FaceClusteringEngine.isTapDetectedHumanFaceJuryAllowed(
                verdictReject = true,
                realHumanProb = 0.42f,
                topNonHuman = SubjectVerificationJury.FaceConcept.DOLL_MANNEQUIN,
                isBackOfHeadHair = false,
                isStrongBackOfHeadHair = false,
                nonFaceObjectScore = 0.095f,
                tightRealHumanScore = 0.098f,
                clearFaceOccProb = 0.50f,
                isMaskedOrHeavilyOccluded = false,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                strongNeuralScore = 0.48f,
                landmarkCompletenessCount = 4,
                absEulerY = 12f,
                yoloPersonScore = 0.80f,
                allowBeardedOrOccludedBypass = true,
                distinctFacialAnatomyCount = 3
            )
        )

        // Negative 1: Back-of-head hallucination from BlazeFace/low-SCRFD must be rejected on tap
        assertFalse(
            "Back-of-head tap hallucination must be rejected by Tap Jury",
            FaceClusteringEngine.isTapDetectedHumanFaceJuryAllowed(
                verdictReject = false,
                realHumanProb = 0.55f,
                topNonHuman = SubjectVerificationJury.FaceConcept.CARTOON,
                isBackOfHeadHair = true,
                isStrongBackOfHeadHair = false,
                nonFaceObjectScore = 0.099f,
                tightRealHumanScore = 0.088f,
                clearFaceOccProb = 0.25f,
                isMaskedOrHeavilyOccluded = false,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                strongNeuralScore = 0.54f,
                landmarkCompletenessCount = 4,
                absEulerY = 30f,
                yoloPersonScore = 0.85f,
                allowBeardedOrOccludedBypass = false,
                distinctFacialAnatomyCount = 0
            )
        )

        // Negative 2: Patterned shirt / wall / speaker non-face object pareidolia must be rejected
        assertFalse(
            "Non-face clothing/wall pareidolia must be rejected by Tap Jury",
            FaceClusteringEngine.isTapDetectedHumanFaceJuryAllowed(
                verdictReject = false,
                realHumanProb = 0.56f,
                topNonHuman = SubjectVerificationJury.FaceConcept.SCREEN,
                isBackOfHeadHair = false,
                isStrongBackOfHeadHair = false,
                nonFaceObjectScore = 0.1097f,
                tightRealHumanScore = 0.0966f,
                clearFaceOccProb = 0.30f,
                isMaskedOrHeavilyOccluded = false,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                strongNeuralScore = 0.50f,
                landmarkCompletenessCount = 4,
                absEulerY = 18f,
                yoloPersonScore = 0.0f,
                allowBeardedOrOccludedBypass = false,
                distinctFacialAnatomyCount = 0
            )
        )

        // Negative 3: Hard poster/screen/cartoon/animal depiction must ALWAYS be rejected
        assertFalse(
            "Poster print must be rejected by Tap Jury even with bypass flag",
            FaceClusteringEngine.isTapDetectedHumanFaceJuryAllowed(
                verdictReject = true,
                realHumanProb = 0.22f,
                topNonHuman = SubjectVerificationJury.FaceConcept.POSTER_PRINT,
                isBackOfHeadHair = false,
                isStrongBackOfHeadHair = false,
                nonFaceObjectScore = 0.080f,
                tightRealHumanScore = 0.095f,
                clearFaceOccProb = 0.65f,
                isMaskedOrHeavilyOccluded = false,
                isSigLip2 = true,
                faceMeshConfirmed = true,
                strongNeuralScore = 0.82f,
                landmarkCompletenessCount = 4,
                absEulerY = 5f,
                yoloPersonScore = 0.50f,
                allowBeardedOrOccludedBypass = true,
                distinctFacialAnatomyCount = 3
            )
        )
    }

    @Test
    fun purpleStageConcertAudienceBystanderSuppressedWithoutBreakingRealSubjects() {
        // Case A: Exact 20251219_214850.jpg idx=2 (steep 58.8° side-profile woman in front of purple stage)
        assertTrue(
            "Purple-stage steep side-profile spectator (20251219_214850.jpg) must be suppressed",
            FaceClusteringEngine.shouldSuppressConcertStageAudienceBystander(
                isStagePerformerSceneCue = true,
                hasStrongConcertMlCue = true,
                stageSceneMargin = 0.0058f,
                scenePersonCount = 4,
                hasUpperStageFace = true,
                isFrontCameraSelfie = false,
                isPosedGroupMember = false,
                isUserAssigned = false,
                knownCompanionPrior = 0f,
                box = PersonMemoryEngine.FaceBox(0.649f, 0.643f, 0.712f, 0.823f),
                absEulerY = 58.8f,
                roleProb = 0.726f
            )
        )

        // Case B: Exact 20251219_214854.jpg idx=2 (bottom-edge-sliced woman peeking at bottom of purple concert)
        assertTrue(
            "Purple-stage bottom-edge-sliced spectator (20251219_214854.jpg) must be suppressed",
            FaceClusteringEngine.shouldSuppressConcertStageAudienceBystander(
                isStagePerformerSceneCue = false,
                hasStrongConcertMlCue = true,
                stageSceneMargin = -0.0100f,
                scenePersonCount = 6,
                hasUpperStageFace = true,
                isFrontCameraSelfie = false,
                isPosedGroupMember = false,
                isUserAssigned = false,
                knownCompanionPrior = 0f,
                box = PersonMemoryEngine.FaceBox(0.471f, 0.794f, 0.585f, 0.999f),
                absEulerY = 28.5f,
                roleProb = 0.611f
            )
        )

        // Zero-regression controls:
        // 1. Selfie at a concert MUST stay kept
        assertFalse(
            "Front-camera concert selfie must NOT be suppressed",
            FaceClusteringEngine.shouldSuppressConcertStageAudienceBystander(
                isStagePerformerSceneCue = false,
                hasStrongConcertMlCue = true,
                stageSceneMargin = 0.01f,
                scenePersonCount = 6,
                hasUpperStageFace = true,
                isFrontCameraSelfie = true,
                isPosedGroupMember = false,
                isUserAssigned = false,
                knownCompanionPrior = 0f,
                box = PersonMemoryEngine.FaceBox(0.40f, 0.72f, 0.62f, 0.995f),
                absEulerY = 18f,
                roleProb = 0.65f
            )
        )
        // 2. Known/recurring companion at a concert MUST stay kept
        assertFalse(
            "Known companion at a concert must NOT be suppressed",
            FaceClusteringEngine.shouldSuppressConcertStageAudienceBystander(
                isStagePerformerSceneCue = true,
                hasStrongConcertMlCue = true,
                stageSceneMargin = 0.02f,
                scenePersonCount = 6,
                hasUpperStageFace = true,
                isFrontCameraSelfie = false,
                isPosedGroupMember = false,
                isUserAssigned = false,
                knownCompanionPrior = 0.85f,
                box = PersonMemoryEngine.FaceBox(0.65f, 0.64f, 0.71f, 0.82f),
                absEulerY = 58f,
                roleProb = 0.60f
            )
        )
        // 3. Normal non-concert 2-person side profile (e.g. painting scene) MUST stay kept
        assertFalse(
            "Non-concert foreground side-profile subject must NOT be suppressed",
            FaceClusteringEngine.shouldSuppressConcertStageAudienceBystander(
                isStagePerformerSceneCue = false,
                hasStrongConcertMlCue = false,
                stageSceneMargin = -0.04f,
                scenePersonCount = 2,
                hasUpperStageFace = true,
                isFrontCameraSelfie = false,
                isPosedGroupMember = false,
                isUserAssigned = false,
                knownCompanionPrior = 0f,
                box = PersonMemoryEngine.FaceBox(0.25f, 0.40f, 0.31f, 0.54f),
                absEulerY = 58f,
                roleProb = 0.60f
            )
        )
        // 4. Posed frontal friend in a concert photo (not bottom-sliced, low yaw) MUST stay kept
        assertFalse(
            "Frontal non-edge portrait subject at a concert must NOT be suppressed",
            FaceClusteringEngine.shouldSuppressConcertStageAudienceBystander(
                isStagePerformerSceneCue = true,
                hasStrongConcertMlCue = true,
                stageSceneMargin = 0.01f,
                scenePersonCount = 5,
                hasUpperStageFace = true,
                isFrontCameraSelfie = false,
                isPosedGroupMember = false,
                isUserAssigned = false,
                knownCompanionPrior = 0f,
                box = PersonMemoryEngine.FaceBox(0.42f, 0.48f, 0.54f, 0.66f),
                absEulerY = 12f,
                roleProb = 0.82f
            )
        )
    }
}
