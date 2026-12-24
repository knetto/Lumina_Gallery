package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceAgeBand
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceDecision
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceInput
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.FaceSalienceTier
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.PhotoSceneType
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine.SemanticGroupRoleAction
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.WildRivalEvidence
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ZooPetAndLandmarkBystanderTest {

    private fun probs(vararg entries: Pair<Int, Float>): FloatArray {
        val out = FloatArray(1000)
        for ((idx, v) in entries) out[idx] = v
        return out
    }

    private fun petScores(vararg entries: Pair<PetConcept, Float>): FloatArray {
        val out = FloatArray(PetConcept.entries.size) { 0.02f }
        for ((concept, v) in entries) out[concept.ordinal] = v
        return out
    }

    @Test
    fun `zoo non-mimic animals are strictly rejected against cat and dog claims`() {
        val zooRivals = listOf(
            "Lemur" to PetConcept.MONKEY,
            "Monkey" to PetConcept.MONKEY,
            "Red Panda" to PetConcept.WILD_ZOO_ANIMAL,
            "Raccoon" to PetConcept.WILD_ZOO_ANIMAL,
            "Meerkat" to PetConcept.WILD_ZOO_ANIMAL,
            "Otter" to PetConcept.WILD_ZOO_ANIMAL,
            "Capybara" to PetConcept.WILD_ZOO_ANIMAL,
            "Koala" to PetConcept.WILD_ZOO_ANIMAL,
            "Kangaroo" to PetConcept.WILD_ZOO_ANIMAL
        )
        for ((label, expectedTop) in zooRivals) {
            val verdict = SubjectVerificationJury.judgePet(
                tightScores = petScores(PetConcept.CAT to 0.140f),
                wideScores = petScores(PetConcept.CAT to 0.130f),
                claimed = PetConcept.CAT,
                temperature = 112.8f,
                wildRival = WildRivalEvidence(
                    tightRivalLabel = label,
                    tightRivalCos = 0.118f,
                    tightClaimedCos = 0.105f,
                    wideRivalLabel = label,
                    wideRivalCos = 0.125f,
                    wideClaimedCos = 0.095f,
                    isSigLip2 = true
                )
            )
            assertTrue("Expected $label to be rejected as CAT", verdict.reject)
            assertEquals("wild-rival-$label", verdict.reason)
            assertEquals(expectedTop, verdict.topNonPet)
            assertFalse("Wild rival veto must never be clutter-only eligible", verdict.isClutterOnlyRejection)
            assertTrue(SubjectVerificationJury.isNonPetWildRejectionReason(verdict.reason))
        }
    }

    @Test
    fun `white sleeping monkey on zoo hammock is rejected via wide view and primate-zoo split veto`() {
        // Tight crop looks cat-like, wide crop reveals zoo hammock/mesh cage -> Monkey wins wide
        val wideRival = WildRivalEvidence(
            tightRivalLabel = "Monkey",
            tightRivalCos = 0.096f,
            tightClaimedCos = 0.102f, // close enough to force wide crop!
            wideRivalLabel = "Monkey",
            wideRivalCos = 0.118f,
            wideClaimedCos = 0.092f,
            isSigLip2 = true
        )
        assertTrue(SubjectVerificationJury.shouldForceWideCropForWildRival(wideRival))
        val wideVerdict = SubjectVerificationJury.judgePet(
            tightScores = petScores(PetConcept.CAT to 0.135f, PetConcept.MONKEY to 0.095f),
            wideScores = petScores(PetConcept.CAT to 0.110f, PetConcept.MONKEY to 0.120f),
            claimed = PetConcept.CAT,
            temperature = 112.8f,
            wildRival = wideRival
        )
        assertTrue(wideVerdict.reject)
        assertEquals("wild-rival-wide-Monkey", wideVerdict.reason)

        // Split primate + wild-zoo mass veto (neither single concept hits 0.30 alone, yet combined >= 0.26)
        val splitVerdict = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                PetConcept.CAT to 0.120f,
                PetConcept.MONKEY to 0.113f,
                PetConcept.WILD_ZOO_ANIMAL to 0.111f
            ),
            wideScores = petScores(
                PetConcept.CAT to 0.118f,
                PetConcept.MONKEY to 0.114f,
                PetConcept.WILD_ZOO_ANIMAL to 0.110f
            ),
            claimed = PetConcept.CAT,
            temperature = 112.8f
        )
        assertTrue(splitVerdict.reject)
        assertTrue(splitVerdict.reason == "wild-MONKEY" || splitVerdict.reason == "wild-WILD_ZOO_ANIMAL")
    }

    @Test
    fun `breed-mimic wildcats and wild canines require decisive dual-view wins so real pets stay safe`() {
        // Real Tuxedo Cat (no strong wild rival) -> accepted
        val tuxedo = SubjectVerificationJury.judgePet(
            tightScores = petScores(PetConcept.CAT to 0.145f),
            wideScores = petScores(PetConcept.CAT to 0.140f),
            claimed = PetConcept.CAT,
            temperature = 112.8f,
            wildRival = WildRivalEvidence(
                tightRivalLabel = "Lynx",
                tightRivalCos = 0.070f,
                tightClaimedCos = 0.145f,
                wideRivalLabel = "Lynx",
                wideRivalCos = 0.068f,
                wideClaimedCos = 0.140f,
                isSigLip2 = true
            )
        )
        assertFalse(tuxedo.reject)

        // Real Bengal / Tabby Cat with mild Leopard/Lynx bleed in tight view only -> accepted
        val bengal = SubjectVerificationJury.judgePet(
            tightScores = petScores(PetConcept.CAT to 0.135f),
            wideScores = petScores(PetConcept.CAT to 0.138f),
            claimed = PetConcept.CAT,
            temperature = 112.8f,
            wildRival = WildRivalEvidence(
                tightRivalLabel = "Leopard",
                tightRivalCos = 0.142f,
                tightClaimedCos = 0.135f,
                wideRivalLabel = "Leopard",
                wideRivalCos = 0.112f,
                wideClaimedCos = 0.138f,
                isSigLip2 = true
            )
        )
        assertFalse("Real Bengal cat with mild Leopard bleed must stay accepted", bengal.reject)

        // Real Husky/Shiba with mild Wolf/Fox bleed -> accepted
        val husky = SubjectVerificationJury.judgePet(
            tightScores = petScores(PetConcept.DOG to 0.132f),
            wideScores = petScores(PetConcept.DOG to 0.135f),
            claimed = PetConcept.DOG,
            temperature = 112.8f,
            wildRival = WildRivalEvidence(
                tightRivalLabel = "Wolf",
                tightRivalCos = 0.138f,
                tightClaimedCos = 0.132f,
                wideRivalLabel = "Wolf",
                wideRivalCos = 0.118f,
                wideClaimedCos = 0.135f,
                isSigLip2 = true
            )
        )
        assertFalse("Real Husky with mild Wolf bleed must stay accepted", husky.reject)

        // Real zoo Lynx / Wolf with decisive dual-view win -> rejected
        val realLynx = SubjectVerificationJury.evaluateWildAnimalRivalVeto(
            PetConcept.CAT,
            WildRivalEvidence("Lynx", 0.142f, 0.115f, "Lynx", 0.138f, 0.110f, isSigLip2 = true)
        )
        assertEquals("wild-rival-Lynx", realLynx)

        val realWolf = SubjectVerificationJury.evaluateWildAnimalRivalVeto(
            PetConcept.DOG,
            WildRivalEvidence("Wolf", 0.145f, 0.118f, "Wolf", 0.140f, 0.112f, isSigLip2 = true)
        )
        assertEquals("wild-rival-Wolf", realWolf)

        // Real Rabbit with mild Squirrel bleed -> accepted
        val rabbit = SubjectVerificationJury.evaluateWildAnimalRivalVeto(
            PetConcept.RABBIT,
            WildRivalEvidence("Squirrel", 0.112f, 0.106f, "Squirrel", 0.095f, 0.120f, isSigLip2 = true)
        )
        assertNull("Real rabbit with mild squirrel bleed must stay accepted", rabbit)
    }

    @Test
    fun `detectDomesticPet blocks lemur mass and non-human primate mass while allowing held cat`() {
        // Ring-tailed lemur (ImageNet 383 = 0.07) disguised as YOLO CAT -> hard vetoed
        val lemurProbs = probs(281 to 0.55f, 383 to 0.07f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = lemurProbs,
                analysis = AnimalTaxonomy.analyze(lemurProbs),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.78f,
                deferWildToJury = true
            )
        )

        // White monkey without human cues (primateMass = 0.12 >= 0.08) -> hard vetoed
        val monkeyProbs = probs(281 to 0.45f, 373 to 0.12f)
        assertNull(
            PetRecognitionEngine.detectDomesticPet(
                probs = monkeyProbs,
                analysis = AnimalTaxonomy.analyze(monkeyProbs),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.75f,
                deferWildToJury = true
            )
        )

        // Real held domestic cat with human hands/arms (`humanCueMass >= 0.12` -> e.g. denim/jersey)
        // and minor primate bleed (`0.15 < 0.22`) -> deferred cleanly to SigLIP 2 Jury!
        val heldCatProbs = probs(281 to 0.52f, 373 to 0.15f, 608 to 0.18f /* jean/human cue */)
        val heldCat = PetRecognitionEngine.detectDomesticPet(
            probs = heldCatProbs,
            analysis = AnimalTaxonomy.analyze(heldCatProbs),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.78f,
            deferWildToJury = true
        )
        assertNotNull("Real held cat with human cue should defer to SigLIP 2 Jury", heldCat)
        assertEquals(PetSpecies.CAT, heldCat?.species)
    }

    @Test
    fun `sagrada familia bottom-right photobomber is filtered as bystander even at close depth`() {
        // Mirrors DSCF5593.JPG: cathedral fills the scene, lone tourist clipped in bottom-right
        // corner (centerX=0.81, centerY=0.86, relW=0.065, pH=0.20, close depth=0.90, sal=0.35).
        val tourist = FaceSalienceInput(
            index = 0,
            box = FaceBox(0.7775f, 0.815f, 0.8425f, 0.905f),
            sharpnessScore = 18f,
            aiSubjectSaliency = 0.35f,
            aiDepthScore = 0.90f,
            matchedPersonHeight = 0.20f,
            scenePersonCount = 3,
            maxScenePersonHeight = 0.22f,
            isLandmarkOrScenicNonPortraitScene = true
        )
        val decision = FaceClusteringEngine.classifyFaceSalienceDetailed(listOf(tourist)).getValue(0)
        assertEquals(FaceSalienceTier.BACKGROUND_PASSERBY, decision.tier)
        assertTrue(decision.isDistantBystander)

        // Even if U2-Net-P saliency bleeds high (0.78f) on that corner tourist, the SigLIP 2
        // role tie-breaker MUST evaluate him (width 0.065 < 0.085 landmark-edge gate) and veto!
        val bledTourist = tourist.copy(aiSubjectSaliency = 0.78f)
        val primaryDecision = FaceSalienceDecision(
            tier = FaceSalienceTier.PRIMARY_SUBJECT,
            isPosedGroupMember = false,
            sceneType = PhotoSceneType.STANDARD_OR_CROWD
        )
        assertEquals(
            SemanticGroupRoleAction.VETO_AS_BYSTANDER,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = bledTourist,
                decision = primaryDecision,
                maxPhotoRelWidth = 0.065f,
                roleMargin = -0.005f
            )
        )
        // Positive SigLIP role margin keeps genuine edge subjects as PRIMARY_SUBJECT!
        assertEquals(
            SemanticGroupRoleAction.NONE,
            FaceClusteringEngine.evaluateSemanticGroupRoleTieBreaker(
                face = bledTourist,
                decision = primaryDecision,
                maxPhotoRelWidth = 0.065f,
                roleMargin = 0.010f
            )
        )
    }

    @Test
    fun `real subjects in front of landmarks remain PRIMARY_SUBJECT`() {
        val cases = listOf(
            // Couple posing centrally in front of cathedral
            listOf(
                FaceSalienceInput(
                    0, FaceBox(0.32f, 0.38f, 0.40f, 0.50f), sharpnessScore = 22f,
                    aiSubjectSaliency = 0.90f, aiDepthScore = 0.85f, matchedPersonHeight = 0.48f,
                    isLandmarkOrScenicNonPortraitScene = true
                ),
                FaceSalienceInput(
                    1, FaceBox(0.54f, 0.39f, 0.62f, 0.51f), sharpnessScore = 22f,
                    aiSubjectSaliency = 0.88f, aiDepthScore = 0.84f, matchedPersonHeight = 0.47f,
                    isLandmarkOrScenicNonPortraitScene = true
                )
            ),
            // Solo traveler standing in front of monument
            listOf(
                FaceSalienceInput(
                    0, FaceBox(0.446f, 0.34f, 0.514f, 0.46f), sharpnessScore = 20f,
                    aiSubjectSaliency = 0.86f, aiDepthScore = 0.80f, matchedPersonHeight = 0.36f,
                    isLandmarkOrScenicNonPortraitScene = true
                )
            ),
            // Front-camera selfie near bottom-right corner
            listOf(
                FaceSalienceInput(
                    0, FaceBox(0.77f, 0.81f, 0.835f, 0.90f), sharpnessScore = 20f,
                    aiSubjectSaliency = 0.45f, aiDepthScore = 0.92f, matchedPersonHeight = 0.22f,
                    isLandmarkOrScenicNonPortraitScene = true,
                    isFrontCameraSelfie = true
                )
            ),
            // Camera-focused subject (EXIF subject area)
            listOf(
                FaceSalienceInput(
                    0, FaceBox(0.77f, 0.81f, 0.835f, 0.90f), sharpnessScore = 20f,
                    aiSubjectSaliency = 0.45f, aiDepthScore = 0.92f, matchedPersonHeight = 0.22f,
                    isLandmarkOrScenicNonPortraitScene = true,
                    inCameraSubjectArea = true
                )
            ),
            // Young child near bottom edge of scenic photo
            listOf(
                FaceSalienceInput(
                    0, FaceBox(0.77f, 0.81f, 0.835f, 0.90f), sharpnessScore = 20f,
                    ageBand = FaceAgeBand.YOUNG_CHILD,
                    aiSubjectSaliency = 0.45f, aiDepthScore = 0.92f, matchedPersonHeight = 0.22f,
                    isLandmarkOrScenicNonPortraitScene = true
                )
            )
        )
        for ((idx, faces) in cases.withIndex()) {
            val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
            for (f in faces) {
                val d = decisions.getValue(f.index)
                assertEquals("Case #$idx face ${f.index} must stay PRIMARY_SUBJECT", FaceSalienceTier.PRIMARY_SUBJECT, d.tier)
                assertFalse("Case #$idx face ${f.index} must not be distantBystander", d.isDistantBystander)
            }
        }
    }
}
