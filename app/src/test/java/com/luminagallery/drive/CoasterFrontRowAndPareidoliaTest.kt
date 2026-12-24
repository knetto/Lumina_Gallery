package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.Companion.SalientSoftGroupBlurRescueTier
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CoasterFrontRowAndPareidoliaTest {

    @Test
    fun vogelRokFrontRowRiders_notVetoedAsNonFaceObjectPareidolia() {
        // Front-left woman in white shirt (20230501_182648.jpg):
        // SCRFD=0.829, 5 landmarks, YOLO=0.449, h=0.320, real=0.906, topNon=0.035,
        // tightReal=0.1061, nonFaceCos=0.1080 ("blurry texture"), clearFace=0.740, occ=0.180.
        val frontLeftCorroborated = SubjectVerificationJury.isStrongClearFaceCorroborated(
            isMaskedOrHeavilyOccluded = false,
            scrfdConfidence = 0.829f,
            landmarkCompletenessCount = 5,
            yoloPersonScore = 0.449f,
            matchedPersonHeight = 0.320f,
            confirmedHumanGroupScene = true,
            realHumanProb = 0.906f,
            topNonHumanProb = 0.035f,
            clearFaceOccProb = 0.740f,
            dominantOccProb = 0.180f,
            tightRealHumanScore = 0.1061f
        )
        assertTrue("Front-left rider must satisfy isStrongClearFaceCorroborated", frontLeftCorroborated)
        assertFalse(
            "Front-left rider must not be vetoed as non-face object pareidolia",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.1061f,
                nonFaceObjectCos = 0.1080f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = false,
                strongClearFaceCorroborated = frontLeftCorroborated
            )
        )

        // Front-center woman in dark cardigan (20230501_182648.jpg):
        // SCRFD=0.810, 5 landmarks, YOLO=0.500, h=0.354, real=0.790, topNon=0.057,
        // tightReal=0.0966, nonFaceCos=0.1085 ("blurry texture"), clearFace=0.719, occ=0.173.
        val frontCenterCorroborated = SubjectVerificationJury.isStrongClearFaceCorroborated(
            isMaskedOrHeavilyOccluded = false,
            scrfdConfidence = 0.810f,
            landmarkCompletenessCount = 5,
            yoloPersonScore = 0.500f,
            matchedPersonHeight = 0.354f,
            confirmedHumanGroupScene = true,
            realHumanProb = 0.790f,
            topNonHumanProb = 0.057f,
            clearFaceOccProb = 0.719f,
            dominantOccProb = 0.173f,
            tightRealHumanScore = 0.0966f
        )
        assertTrue("Front-center rider must satisfy isStrongClearFaceCorroborated", frontCenterCorroborated)
        assertFalse(
            "Front-center rider must not be vetoed as non-face object pareidolia",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.0966f,
                nonFaceObjectCos = 0.1085f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = false,
                strongClearFaceCorroborated = frontCenterCorroborated
            )
        )
    }

    @Test
    fun truePareidoliaAndMaskedFaces_stillBlockedByStrongClearFaceCorroborated() {
        // Blue jacket hood pareidolia (SCRFD=0.608)
        assertFalse(
            "Blue jacket hood (SCRFD=0.608) must stay rejected",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.608f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.85f,
                matchedPersonHeight = 0.45f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.88f,
                topNonHumanProb = 0.05f,
                clearFaceOccProb = 0.72f,
                dominantOccProb = 0.15f,
                tightRealHumanScore = 0.095f
            )
        )
        // Bare ear sliver (SCRFD=0.557)
        assertFalse(
            "Bare ear sliver (SCRFD=0.557) must stay rejected",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.557f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.90f,
                matchedPersonHeight = 0.50f,
                confirmedHumanGroupScene = false,
                realHumanProb = 0.82f,
                topNonHumanProb = 0.06f,
                clearFaceOccProb = 0.72f,
                dominantOccProb = 0.16f,
                tightRealHumanScore = 0.078f
            )
        )
        // Blurry thumb blob (SCRFD=0.61)
        assertFalse(
            "Blurry thumb blob (SCRFD=0.61) must stay rejected",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.61f,
                landmarkCompletenessCount = 4,
                yoloPersonScore = 0.70f,
                matchedPersonHeight = 0.40f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.81f,
                topNonHumanProb = 0.08f,
                clearFaceOccProb = 0.75f,
                dominantOccProb = 0.12f,
                tightRealHumanScore = 0.100f
            )
        )
        // Masked / goggles face
        assertFalse(
            "Masked or goggles-occluded face must never satisfy strongClearFaceCorroborated",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = true,
                scrfdConfidence = 0.90f,
                landmarkCompletenessCount = 5,
                yoloPersonScore = 0.92f,
                matchedPersonHeight = 0.55f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.94f,
                topNonHumanProb = 0.02f,
                clearFaceOccProb = 0.85f,
                dominantOccProb = 0.10f,
                tightRealHumanScore = 0.115f
            )
        )
        // Non-human-leaning jury (topNonHuman=0.20)
        assertFalse(
            "Candidate with topNonHumanProb=0.20 must fail Branch 2",
            SubjectVerificationJury.isStrongClearFaceCorroborated(
                isMaskedOrHeavilyOccluded = false,
                scrfdConfidence = 0.84f,
                landmarkCompletenessCount = 5,
                yoloPersonScore = 0.50f,
                matchedPersonHeight = 0.35f,
                confirmedHumanGroupScene = true,
                realHumanProb = 0.76f,
                topNonHumanProb = 0.20f,
                clearFaceOccProb = 0.74f,
                dominantOccProb = 0.17f,
                tightRealHumanScore = 0.102f
            )
        )
    }

    @Test
    fun vogelRokFrontRowRiders_passSalientSoftGroupBlurRescue_withOrWithoutFlatOrScreenCue() {
        assertFalse(
            "Television + Vehicle alone are incidental labels, not explicit poster/print media",
            SmartObjectVocabulary.hasExplicitPosterOrPrintMediaSceneCue(
                listOf("Television" to 0.72f, "Vehicle" to 0.68f)
            )
        )
        assertTrue(
            "Poster label must count as explicit poster/print media",
            SmartObjectVocabulary.hasExplicitPosterOrPrintMediaSceneCue(listOf("Poster" to 0.65f))
        )
        assertTrue(
            "Book label must count as explicit poster/print media",
            SmartObjectVocabulary.hasExplicitPosterOrPrintMediaSceneCue(listOf("Book" to 0.58f))
        )
        assertTrue(
            "Painting label must count as explicit poster/print media",
            SmartObjectVocabulary.hasExplicitPosterOrPrintMediaSceneCue(listOf("Painting" to 0.62f))
        )

        // Front-left rider with incidental Television/Screen/Vehicle print cue and flat display depth
        val frontLeftFlatTier = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
            confirmedHumanGroupScene = true,
            confirmedFace = true,
            isConfirmedForegroundSubject = true,
            faceIsOnFlatSurface = true,
            hasPrintCue = true,
            hasExplicitPosterOrPrintSceneCue = false,
            deferredDepictedVeto = false,
            hasToyCue = false,
            isHairOnlyCrop = false,
            yoloPersonScore = 0.449f,
            matchedPersonHeight = 0.320f,
            aiSubjectSaliency = 1.0f,
            juryRealHumanProb = 0.906f,
            juryTopNonHumanProb = 0.035f,
            landmarkCompletenessCount = 5,
            scrfdConfidence = 0.829f,
            absEulerY = 12f,
            minSidePx = 62f,
            sharpnessScore = 4.86f,
            contrastScore = 19.40f,
            edgeAcuityScore = 17.53f,
            minAxisEdgeAcuity = 12.33f,
            maxAxisEdgeAcuity = 13.92f
        )
        assertEquals(SalientSoftGroupBlurRescueTier.FLAT_OR_PRINT_SALIENT_GROUP, frontLeftFlatTier)

        // Front-center rider turned 3/4 (38 deg yaw), flat=true, hasPrintCue=true
        val frontCenterFlatTier = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
            confirmedHumanGroupScene = true,
            confirmedFace = true,
            isConfirmedForegroundSubject = true,
            faceIsOnFlatSurface = true,
            hasPrintCue = true,
            hasExplicitPosterOrPrintSceneCue = false,
            deferredDepictedVeto = false,
            hasToyCue = false,
            isHairOnlyCrop = false,
            yoloPersonScore = 0.500f,
            matchedPersonHeight = 0.354f,
            aiSubjectSaliency = 1.0f,
            juryRealHumanProb = 0.790f,
            juryTopNonHumanProb = 0.057f,
            landmarkCompletenessCount = 5,
            scrfdConfidence = 0.810f,
            absEulerY = 38f,
            minSidePx = 64f,
            sharpnessScore = 4.98f,
            contrastScore = 32.79f,
            edgeAcuityScore = 25.18f,
            minAxisEdgeAcuity = 14.68f,
            maxAxisEdgeAcuity = 21.90f
        )
        assertEquals(SalientSoftGroupBlurRescueTier.FLAT_OR_PRINT_SALIENT_GROUP, frontCenterFlatTier)

        // Front-center rider without flat/print cue (38 deg 3/4 yaw) hits STANDARD_SALIENT_GROUP
        val frontCenterStdTier = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
            confirmedHumanGroupScene = true,
            confirmedFace = true,
            isConfirmedForegroundSubject = true,
            faceIsOnFlatSurface = false,
            hasPrintCue = false,
            hasExplicitPosterOrPrintSceneCue = false,
            deferredDepictedVeto = false,
            hasToyCue = false,
            isHairOnlyCrop = false,
            yoloPersonScore = 0.500f,
            matchedPersonHeight = 0.354f,
            aiSubjectSaliency = 1.0f,
            juryRealHumanProb = 0.790f,
            juryTopNonHumanProb = 0.057f,
            landmarkCompletenessCount = 5,
            scrfdConfidence = 0.810f,
            absEulerY = 38f,
            minSidePx = 64f,
            sharpnessScore = 4.98f,
            contrastScore = 32.79f,
            edgeAcuityScore = 25.18f,
            minAxisEdgeAcuity = 14.68f,
            maxAxisEdgeAcuity = 21.90f
        )
        assertEquals(SalientSoftGroupBlurRescueTier.STANDARD_SALIENT_GROUP, frontCenterStdTier)
    }

    @Test
    fun postersDepictedScreensCrowdsAndMotionSmear_stayBlockedFromSoftGroupBlurRescue() {
        fun eval(
            faceIsOnFlatSurface: Boolean = true,
            hasPrintCue: Boolean = true,
            hasExplicitPosterOrPrintSceneCue: Boolean = false,
            deferredDepictedVeto: Boolean = false,
            aiSubjectSaliency: Float = 0.90f,
            juryRealHumanProb: Float = 0.85f,
            juryTopNonHumanProb: Float = 0.05f,
            absEulerY: Float = 20f,
            minAxisEdgeAcuity: Float = 12f,
            maxAxisEdgeAcuity: Float = 15f
        ) = SmartRecognitionManager.evaluateSalientSoftGroupBlurRescue(
            confirmedHumanGroupScene = true,
            confirmedFace = true,
            isConfirmedForegroundSubject = true,
            faceIsOnFlatSurface = faceIsOnFlatSurface,
            hasPrintCue = hasPrintCue,
            hasExplicitPosterOrPrintSceneCue = hasExplicitPosterOrPrintSceneCue,
            deferredDepictedVeto = deferredDepictedVeto,
            hasToyCue = false,
            isHairOnlyCrop = false,
            yoloPersonScore = 0.55f,
            matchedPersonHeight = 0.34f,
            aiSubjectSaliency = aiSubjectSaliency,
            juryRealHumanProb = juryRealHumanProb,
            juryTopNonHumanProb = juryTopNonHumanProb,
            landmarkCompletenessCount = 5,
            scrfdConfidence = 0.82f,
            absEulerY = absEulerY,
            minSidePx = 60f,
            sharpnessScore = 4.8f,
            contrastScore = 20f,
            edgeAcuityScore = 18f,
            minAxisEdgeAcuity = minAxisEdgeAcuity,
            maxAxisEdgeAcuity = maxAxisEdgeAcuity
        )

        assertEquals(
            "Movie poster must stay blocked",
            SalientSoftGroupBlurRescueTier.NONE,
            eval(hasExplicitPosterOrPrintSceneCue = true)
        )
        assertEquals(
            "YOLO TV-wrapped face must stay blocked",
            SalientSoftGroupBlurRescueTier.NONE,
            eval(deferredDepictedVeto = true)
        )
        assertEquals(
            "Screen/poster jury conflict (topNonHuman=0.22) must stay blocked",
            SalientSoftGroupBlurRescueTier.NONE,
            eval(juryTopNonHumanProb = 0.22f)
        )
        assertEquals(
            "Weak real-human jury verdict (0.68) must stay blocked on flat/print cue",
            SalientSoftGroupBlurRescueTier.NONE,
            eval(juryRealHumanProb = 0.68f)
        )
        assertEquals(
            "Low-saliency crowd passerby (0.25) must stay blocked",
            SalientSoftGroupBlurRescueTier.NONE,
            eval(faceIsOnFlatSurface = false, hasPrintCue = false, aiSubjectSaliency = 0.25f)
        )
        assertEquals(
            "Directional walking motion-smear (5/22) must stay blocked",
            SalientSoftGroupBlurRescueTier.NONE,
            eval(minAxisEdgeAcuity = 5f, maxAxisEdgeAcuity = 22f)
        )
        assertEquals(
            "Steep side profile (56 deg) must stay blocked",
            SalientSoftGroupBlurRescueTier.NONE,
            eval(absEulerY = 56f)
        )
    }
}
