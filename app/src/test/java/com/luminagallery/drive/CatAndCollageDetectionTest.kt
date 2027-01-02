package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.local.entity.PhotoSmartIndexEntity
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine.PetSpecies
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury.PetConcept
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sqrt

/**
 * End-to-end JVM unit verification for:
 *  1. Person-carved YOLO-masked SigLIP 2 Pet Jury second opinion (missed cats next to Sara).
 *  2. Tabby-stripe minor `BIG_CAT` spillover deferral on close-up domestic cats.
 *  3. Collage overlapping zoom tiles + `MAX_PETS_PER_COLLAGE = 12` + independent multi-cutout
 *     matching (all 6 cutouts in Picsart_25-07-26_15-16-17-654.png: 4 Muis + 2 Oreo).
 *  4. Attach-only established household pet rescue (clutter-occluded & dark backlit cats; never
 *     attaches feet/towels/werewolves or spawns new clusters).
 *  5. Surgical v12 auto-heal backfill targeting only collages + cached pet-cue photos.
 */
class CatAndCollageDetectionTest {

    private fun probs(vararg entries: Pair<Int, Float>): FloatArray {
        val arr = FloatArray(1000)
        for ((idx, v) in entries) arr[idx] = v
        return arr
    }

    private fun petScores(vararg entries: Pair<PetConcept, Float>): FloatArray {
        val arr = FloatArray(PetConcept.entries.size) { 0.020f }
        for ((c, v) in entries) arr[c.ordinal] = v
        return arr
    }

    /** Builds a normalized 1,760-d Pet V2 Hybrid embedding with distinct visual & coat/spatial subspaces. */
    private fun petV2HybridVec(
        visualAxis: Int,
        visualPurity: Float = 1f,
        altAxis: Int = visualAxis + 1,
        coatAxis: Int = 0
    ): FloatArray {
        val dim = PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM // 1760
        val out = FloatArray(dim)
        // Visual slice: OpenNoodle-B + MegaDescriptor-B occupy indices 118..1653
        val visStart = 118
        out[visStart + visualAxis] = 0.90f * visualPurity
        if (visualPurity < 1f) {
            out[visStart + altAxis] = 0.90f * sqrt((1f - visualPurity * visualPurity).coerceAtLeast(0f))
        }
        // Coat + spatial slices occupy the tail [dim - 106 .. dim)
        val coatStart = dim - 106
        out[coatStart + coatAxis] = 0.30f
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun makePetCluster(
        id: String,
        name: String,
        vec: FloatArray,
        sampleCount: Int = 10,
        species: PetRecognitionEngine.PetSpecies = PetRecognitionEngine.PetSpecies.CAT
    ): FaceClusteringEngine.ClusterCandidate = FaceClusteringEngine.ClusterCandidate(
        personId = id,
        centroid = vec,
        sampleCount = sampleCount,
        entityKind = species.entityKind,
        isNamed = name.isNotBlank(),
        prototypes = listOf(FaceClusteringEngine.FacePrototype(vec, FaceClusteringEngine.FaceAgeBand.STANDARD))
    )

    // -------------------------------------------------------------------------
    // 1. Person-carved YOLO-masked SigLIP 2 Pet Jury second opinion
    // -------------------------------------------------------------------------

    @Test
    fun maskedPetJury_recoversSaraHeldCatsWhileKeepingHardNegativesRejected() {
        // Case A: Sara + Muis close-up (20260105_184003 / 20250929_142804) — raw killed by PERSON!
        val rawRejectedPerson = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                PetConcept.CAT to 0.055f,
                PetConcept.PERSON to 0.088f,
                PetConcept.NO_ANIMAL to 0.060f
            ),
            wideScores = petScores(
                PetConcept.CAT to 0.045f,
                PetConcept.PERSON to 0.098f
            ),
            claimed = PetConcept.CAT,
            temperature = 100f,
            strongDualDetectorConfirmation = true
        )
        assertTrue("Raw rectangular crop must reject on PERSON clutter", rawRejectedPerson.reject)
        assertTrue("Raw verdict must be clutter-only rejection", rawRejectedPerson.isClutterOnlyRejection)

        val maskedAccepted = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = petScores(
                PetConcept.CAT to 0.084f,
                PetConcept.DOG to 0.055f,
                PetConcept.PERSON to 0.065f,
                PetConcept.NO_ANIMAL to 0.055f
            ),
            claimed = PetConcept.CAT,
            rawVerdict = rawRejectedPerson,
            temperature = 100f,
            strongDualDetectorConfirmation = true
        )
        assertNotNull(maskedAccepted)
        assertFalse("Person-carved masked Muis crop must pass!", maskedAccepted!!.reject)
        assertEquals("accept-masked", maskedAccepted.reason)

        // Case B: Tabby forehead close-up (20260313_125403) — studio-gray mask nudges TOY_OR_STATUE
        // mildly (~0.10) & BEAR_WILD (~0.066) while raw crop had zero wild/toy threat and dual-detector confirmed CAT!
        val maskedTabbyCloseUp = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = petScores(
                PetConcept.CAT to 0.067f,
                PetConcept.DOG to 0.057f,
                PetConcept.RABBIT to 0.057f,
                PetConcept.SMALL_PET to 0.056f,
                PetConcept.BEAR_WILD to 0.061f,
                PetConcept.TOY_OR_STATUE to 0.065f,
                PetConcept.PERSON to 0.072f,
                PetConcept.NO_ANIMAL to 0.073f
            ),
            claimed = PetConcept.CAT,
            rawVerdict = rawRejectedPerson,
            temperature = 100f,
            strongDualDetectorConfirmation = true
        )
        assertNotNull(maskedTabbyCloseUp)
        assertFalse("Dual-detector confirmed tabby close-up must pass masked clutter guard!", maskedTabbyCloseUp!!.reject)
        assertEquals("accept-dual-clutter-masked", maskedTabbyCloseUp.reason)

        // Negative Control 1: Bare human feet (20230610_183702) — masked PERSON still dominates (~0.89)!
        val maskedFeet = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = petScores(
                PetConcept.DOG to 0.052f,
                PetConcept.PERSON to 0.095f,
                PetConcept.NO_ANIMAL to 0.065f
            ),
            claimed = PetConcept.DOG,
            rawVerdict = rawRejectedPerson,
            temperature = 100f,
            strongDualDetectorConfirmation = false
        )
        assertNotNull(maskedFeet)
        assertTrue("Bare human feet must STAY rejected after masking!", maskedFeet!!.reject)

        // Negative Control 2: Werewolf mask / Plush alpaca — raw crop had TOY_OR_STATUE threat!
        val rawRejectedToy = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                PetConcept.CAT to 0.058f,
                PetConcept.TOY_OR_STATUE to 0.088f,
                PetConcept.PERSON to 0.070f
            ),
            wideScores = petScores(
                PetConcept.TOY_OR_STATUE to 0.090f,
                PetConcept.PERSON to 0.075f
            ),
            claimed = PetConcept.CAT,
            temperature = 100f
        )
        assertFalse("Toy/statue veto must NOT qualify as clutter-only", rawRejectedToy.isClutterOnlyRejection)
        assertNull(
            "Masked second opinion must refuse to run on toy/statue vetoes",
            SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
                maskedScores = petScores(PetConcept.CAT to 0.090f),
                claimed = PetConcept.CAT,
                rawVerdict = rawRejectedToy,
                temperature = 100f
            )
        )

        // Negative Control 3: Printed poster / laptop screen (`isDepthFlatPlane = true`) must NEVER run masked rescue!
        assertNull(
            "Depth-flat printed/screen depictions must never run masked rescue",
            SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
                maskedScores = petScores(PetConcept.CAT to 0.095f),
                claimed = PetConcept.CAT,
                rawVerdict = rawRejectedPerson,
                temperature = 100f,
                isDepthFlatPlane = true
            )
        )
    }

    // -------------------------------------------------------------------------
    // 2. Tabby-stripe minor BIG_CAT spillover deferral vs real tiger rejection
    // -------------------------------------------------------------------------

    @Test
    fun tabbyCloseUpCat_allowsMinorBigCatStripeBleedWhileRejectingRealTiger() {
        // Close-up striped tabby forehead (20260313_125403): cat=0.633, lynx(287)=0.055, tiger(292)=0.054
        val tabbyProbs = FloatArray(1000)
        tabbyProbs[281] = 0.633f // tabby cat
        tabbyProbs[287] = 0.055f // lynx
        tabbyProbs[292] = 0.054f // tiger stripe bleed (< 22% of 0.633 and < 0.14)
        val tabbyDet = PetRecognitionEngine.detectDomesticPet(
            probs = tabbyProbs,
            analysis = AnimalTaxonomy.analyze(tabbyProbs),
            mlKitLabels = listOf("Cat" to 0.70f),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.88f,
            deferWildToJury = true
        )
        assertNotNull("Striped tabby forehead close-up must pass to SigLIP 2 Jury!", tabbyDet)
        assertEquals(PetRecognitionEngine.PetSpecies.CAT, tabbyDet!!.species)

        // Real tiger: big_cat=0.72, cat=0.05 -> MUST STAY REJECTED!
        val tigerProbs = FloatArray(1000)
        tigerProbs[292] = 0.72f
        tigerProbs[281] = 0.05f
        val tigerDet = PetRecognitionEngine.detectDomesticPet(
            probs = tigerProbs,
            analysis = AnimalTaxonomy.analyze(tigerProbs),
            mlKitLabels = emptyList(),
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.80f,
            deferWildToJury = true
        )
        assertNull("Real tiger must remain strictly rejected!", tigerDet)
    }

    // -------------------------------------------------------------------------
    // 3. Collage zoom tiles + 6-cutout Muis+Oreo independent multi-cutout match
    // -------------------------------------------------------------------------

    @Test
    fun collageZoomTilesAndMultiCutoutAssignment_recoverAllSixMuisAndOreoCutouts() {
        assertEquals(5, PetRecognitionEngine.MAX_PETS_PER_PHOTO)
        assertEquals(12, PetRecognitionEngine.MAX_PETS_PER_COLLAGE)
        assertTrue(FaceClusteringEngine.isLikelyCollageOrCompositeFilename("Picsart_25-07-26_15-16-17-654.png"))

        // Tall 1080x2112 Picsart collage -> 2 overlapping vertical halves covering bottom-left lap Muis!
        val tallTiles = SemanticSegmentationEngine.computeCollageZoomTiles(1080, 2112)
        assertEquals(2, tallTiles.size)
        val botLeftMuis = FaceBox(0.089f, 0.793f, 0.301f, 0.910f)
        assertTrue(
            "Bottom-left lap Muis cutout must lie strictly inside tile #2",
            tallTiles[1].left <= botLeftMuis.left &&
                tallTiles[1].top <= botLeftMuis.top &&
                tallTiles[1].right >= botLeftMuis.right &&
                tallTiles[1].bottom >= botLeftMuis.bottom
        )
        assertEquals(2, SemanticSegmentationEngine.computeCollageZoomTiles(2112, 1080).size)
        assertEquals(4, SemanticSegmentationEngine.computeCollageZoomTiles(1080, 1080).size)

        // Independent multi-cutout matching: 4 non-overlapping Muis cutouts + 2 non-overlapping Oreo cutouts!
        val muisVec = petV2HybridVec(visualAxis = 0, coatAxis = 0)
        val oreoVec = petV2HybridVec(visualAxis = 20, coatAxis = 10)
        val candidates = listOf(
            makePetCluster("muis", "Muis", muisVec, sampleCount = 24),
            makePetCluster("oreo", "Oreo", oreoVec, sampleCount = 19)
        )
        val boxes = mapOf(
            0 to FaceBox(0.32f, 0.64f, 0.90f, 1.00f), // Oreo #1 (bottom-center)
            1 to FaceBox(0.63f, 0.11f, 1.00f, 0.34f), // Oreo #2 (top-right)
            2 to FaceBox(0.70f, 0.51f, 1.00f, 0.74f), // Muis #1 (mid-right)
            3 to FaceBox(0.15f, 0.08f, 0.39f, 0.29f), // Muis #2 (top-left)
            4 to FaceBox(0.00f, 0.38f, 0.36f, 0.68f), // Muis #3 (mid-left)
            5 to FaceBox(0.09f, 0.79f, 0.29f, 0.92f)  // Muis #4 (bottom-left lap)
        )
        val cutouts = listOf(
            PetRecognitionEngine.PhotoPetForAssignment(0, PetRecognitionEngine.PetSpecies.CAT, petV2HybridVec(20, 0.85f, 21, 10), 0.92f),
            PetRecognitionEngine.PhotoPetForAssignment(1, PetRecognitionEngine.PetSpecies.CAT, petV2HybridVec(20, 0.88f, 22, 10), 0.90f),
            PetRecognitionEngine.PhotoPetForAssignment(2, PetRecognitionEngine.PetSpecies.CAT, petV2HybridVec(0, 0.82f, 1, 0), 0.86f),
            PetRecognitionEngine.PhotoPetForAssignment(3, PetRecognitionEngine.PetSpecies.CAT, petV2HybridVec(0, 0.84f, 2, 0), 0.84f),
            PetRecognitionEngine.PhotoPetForAssignment(4, PetRecognitionEngine.PetSpecies.CAT, petV2HybridVec(0, 0.78f, 3, 0), 0.78f),
            PetRecognitionEngine.PhotoPetForAssignment(5, PetRecognitionEngine.PetSpecies.CAT, petV2HybridVec(0, 0.76f, 4, 0), 0.75f)
        )

        val assigned = PetRecognitionEngine.assignCollagePetsIndependently(
            pets = cutouts,
            boxByPetIndex = boxes,
            candidates = candidates
        )
        assertEquals("All 6 collage cutouts must be matched!", 6, assigned.size)
        assertEquals("oreo", assigned[0]?.personId)
        assertEquals("oreo", assigned[1]?.personId)
        assertEquals("muis", assigned[2]?.personId)
        assertEquals("muis", assigned[3]?.personId)
        assertEquals("muis", assigned[4]?.personId)
        assertEquals("muis", assigned[5]?.personId)

        // Verify overlapping duplicate box on the SAME cutout is still blocked from double-attaching!
        val dupBox = mapOf(6 to FaceBox(0.16f, 0.09f, 0.38f, 0.28f)) // IoU > 0.7 with Muis #2
        val dupAssigned = PetRecognitionEngine.assignCollagePetsIndependently(
            pets = listOf(PetRecognitionEngine.PhotoPetForAssignment(6, PetRecognitionEngine.PetSpecies.CAT, muisVec, 0.80f)),
            boxByPetIndex = dupBox,
            candidates = candidates,
            existingBoxesByPersonId = mapOf("muis" to listOf(boxes.getValue(3)))
        )
        assertTrue("Overlapping same-cutout box must NOT double-attach to Muis!", dupAssigned.isEmpty())
    }

    // -------------------------------------------------------------------------
    // 4. Attach-only established household pet rescue
    // -------------------------------------------------------------------------

    @Test
    fun attachOnlyEstablishedPetRescue_attachesKnownCatAndRejectsNonPetsAndUnknownClusters() {
        val muisVec = petV2HybridVec(visualAxis = 0, coatAxis = 0)
        val oreoVec = petV2HybridVec(visualAxis = 20, coatAxis = 10)
        val unestablishedVec = petV2HybridVec(visualAxis = 40, coatAxis = 20)
        val candidates = listOf(
            makePetCluster("muis", "Muis", muisVec, sampleCount = 24),
            makePetCluster("oreo", "Oreo", oreoVec, sampleCount = 19),
            makePetCluster("stranger_1", "", unestablishedVec, sampleCount = 1)
        )

        // Clutter-rejected Muis (e.g. 20251016_165521 / Picsart mid-left): ~0.55 cosine -> ATTACHES!
        val heldMuis = petV2HybridVec(visualAxis = 0, visualPurity = 0.55f, altAxis = 50, coatAxis = 0)
        val rescue = PetRecognitionEngine.findEstablishedHouseholdPetAttachRescue(
            species = PetRecognitionEngine.PetSpecies.CAT,
            embedding = heldMuis,
            candidates = candidates
        )
        assertNotNull("Confident visual match to established Muis must attach!", rescue)
        assertEquals("muis", rescue!!.personId)

        // Non-pet clutter (bare feet / embroidered towel / werewolf mask, sim ~ 0.15) -> REJECTED!
        val nonPetNoise = petV2HybridVec(visualAxis = 100, visualPurity = 1f, coatAxis = 30)
        assertNull(
            "Non-pet noise must NEVER attach to an established pet!",
            PetRecognitionEngine.findEstablishedHouseholdPetAttachRescue(
                species = PetRecognitionEngine.PetSpecies.CAT,
                embedding = nonPetNoise,
                candidates = candidates
            )
        )

        // Unestablished 1-photo unnamed cluster must NEVER be a rescue target!
        assertNull(
            "Attach-only rescue must ignore unestablished 1-photo unnamed clusters",
            PetRecognitionEngine.findEstablishedHouseholdPetAttachRescue(
                species = PetRecognitionEngine.PetSpecies.CAT,
                embedding = unestablishedVec,
                candidates = candidates
            )
        )
    }

    // -------------------------------------------------------------------------
    // 5. Surgical v12 auto-heal backfill (collages + cached pet-cue photos only)
    // -------------------------------------------------------------------------

    @Test
    fun v12AutoHealBackfill_targetsOnlyCollagesAndCachedPetPhotosWithoutFullRescan() {
        fun item(id: String, name: String, isVideo: Boolean = false) = MediaItem(
            id = id,
            parentId = "alb1",
            name = name,
            mimeType = if (isVideo) "video/mp4" else "image/jpeg",
            mediaType = if (isVideo) MediaType.VIDEO else MediaType.PHOTO,
            sizeBytes = 1024L,
            createdTimeEpochMs = 1000L,
            monthYearLabel = "Jan 2026",
            fullDateLabel = "Jan 5, 2026",
            thumbnailLink = null,
            width = 1080,
            height = 1920,
            rotation = 0,
            durationMillis = null,
            exif = ExifMetadata(null, null, null, null, null, null, null, null),
            isLocal = true
        )

        fun idx(id: String, faceCount: Int, labels: String) = PhotoSmartIndexEntity(
            itemId = id,
            isDriveItem = false,
            dateModifiedMs = 1000L,
            indexedAtEpochMs = 500L,
            faceCount = faceCount,
            labelsCsv = labels,
            labelSearchTokens = labels,
            faceScanRevision = 10
        )

        val eligible = listOf(
            item("collage_1", "Picsart_25-07-26_15-16-17-654.png"),
            item("sara_cat", "20260105_184003.jpg"),
            item("sara_selfie", "IMG-20260921-WA0005.jpg"),
            item("landscape", "DSC01000.jpg"),
            item("doc_1", "Screenshot_20260101.png"),
            item("vid_1", "VID_20260101.mp4", isVideo = true)
        )
        val entries = listOf(
            idx("collage_1", faceCount = 4, labels = "Person, Smile"),
            idx("sara_cat", faceCount = 1, labels = "Person, Glasses"),
            idx("sara_selfie", faceCount = 1, labels = "Person, Glasses"),
            idx("landscape", faceCount = 0, labels = "Mountain, Sky"),
            idx("doc_1", faceCount = 0, labels = "Screenshot, Text"),
            idx("vid_1", faceCount = 1, labels = "Cat")
        )

        val plan = SmartRecognitionManager.planFaceDetectionUpgrade(
            eligible = eligible,
            entries = entries,
            previousCutoff = 0L,
            cutoff = 0L,
            familyCutoff = 0L,
            failedDecodeCutoff = 0L,
            petAndVetoCutoff = 2000L,
            onlyMissedPetsAndCollages = true,
            petAndCollageBackfillItemIds = setOf("collage_1", "sara_cat")
        )
        val selectedIds = plan.photosToRecheck.map { it.first.id }.toSet()
        assertEquals(setOf("collage_1", "sara_cat"), selectedIds)
        assertEquals(4, plan.upToDateCount)

        // Collage with "Text, Font" watermark labels must NOT be skipped by !document!
        val textCollage = listOf(item("collage_txt", "Picsart_25-07-26_15-16-17-654.png"))
        val textEntries = listOf(idx("collage_txt", faceCount = 4, labels = "Person, Text, Font"))
        val planTxt = SmartRecognitionManager.planFaceDetectionUpgrade(
            eligible = textCollage,
            entries = textEntries,
            previousCutoff = 0L,
            cutoff = 0L,
            familyCutoff = 0L,
            failedDecodeCutoff = 0L,
            petAndVetoCutoff = 2000L,
            onlyMissedPetsAndCollages = true
        )
        assertEquals(setOf("collage_txt"), planTxt.photosToRecheck.map { it.first.id }.toSet())
    }

    @Test
    fun auditSwarmRegressions_fluffyBedCatsMaskedCapsNegativeRepulsionCollageProvenanceAndUnitNormGroup() {
        // 1. Curled-up cat on fluffy duvet (7fac20d7 / WA0010 bed / WA0011 lap): TOY=0.17, wild=0.00
        val fluffyBedVerdict = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                PetConcept.PERSON to 0.088f,
                PetConcept.CAT to 0.082f,
                PetConcept.TOY_OR_STATUE to 0.078f
            ),
            wideScores = petScores(
                PetConcept.PERSON to 0.095f,
                PetConcept.TOY_OR_STATUE to 0.076f
            ),
            claimed = PetConcept.CAT,
            temperature = 100f
        )
        assertTrue("Fluffy duvet cat must qualify for strict attach-only rescue", fluffyBedVerdict.isFluffyBedClutterAttachEligible)
        assertFalse("Fluffy duvet cat with TOY ~0.17 stays out of unrestricted masked Jury", fluffyBedVerdict.isClutterOnlyRejection)

        // 2. Masked Jury NaN safety & direct TOY_OR_STATUE / WILD cap (no CAT=0.40, TOY=0.38 leak!)
        val rawClutter = SubjectVerificationJury.judgePet(
            tightScores = petScores(PetConcept.CAT to 0.055f, PetConcept.PERSON to 0.090f),
            wideScores = petScores(PetConcept.PERSON to 0.095f),
            claimed = PetConcept.CAT,
            temperature = 100f
        )
        val nanScores = FloatArray(PetConcept.entries.size) { Float.NaN }
        assertNull("NaN masked scores must return null", SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(nanScores, PetConcept.CAT, rawClutter, temperature = 100f))
        val toyHeavyMasked = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = petScores(PetConcept.CAT to 0.080f, PetConcept.TOY_OR_STATUE to 0.079f),
            claimed = PetConcept.CAT,
            rawVerdict = rawClutter,
            temperature = 100f
        )
        assertNotNull(toyHeavyMasked)
        assertTrue("Masked crop with CAT~0.40 and TOY~0.38 must reject!", toyHeavyMasked!!.reject)

        // 3. Hard-negative repulsion & non-established rival guard in findEstablishedHouseholdPetAttachRescue
        val muisVec = petV2HybridVec(visualAxis = 0, coatAxis = 0)
        val queryVec = petV2HybridVec(visualAxis = 0, visualPurity = 0.60f, altAxis = 50, coatAxis = 0)
        val muisWithHardNeg = makePetCluster("muis", "Muis", muisVec, sampleCount = 20).copy(
            negativePrototypes = listOf(queryVec)
        )
        assertNull(
            "Hard-negative prototype must veto attach-only rescue even when raw similarity is high!",
            PetRecognitionEngine.findEstablishedHouseholdPetAttachRescue(
                species = PetRecognitionEngine.PetSpecies.CAT,
                embedding = queryVec,
                candidates = listOf(muisWithHardNeg)
            )
        )
        val unnamedStrongerRival = makePetCluster("stranger_2", "", queryVec, sampleCount = 2)
        assertNull(
            "Unnamed better-matching rival must block established pet from stealing attach-only rescue!",
            PetRecognitionEngine.findEstablishedHouseholdPetAttachRescue(
                species = PetRecognitionEngine.PetSpecies.CAT,
                embedding = queryVec,
                candidates = listOf(makePetCluster("muis", "Muis", muisVec, sampleCount = 20), unnamedStrongerRival)
            )
        )

        // 4. Tall Picsart PNG collage wallpaper must NOT be classified as NON_CAMERA_CLUTTER screenshot!
        assertEquals(
            FaceClusteringEngine.MediaProvenance.MESSENGER_SHARED,
            FaceClusteringEngine.classifyMediaProvenance(
                fileName = "Picsart_25-07-26_15-16-17-654.png",
                relativePath = "Pictures/Picsart",
                mimeType = "image/png",
                width = 1080,
                height = 2340,
                hasCameraExif = false
            )
        )

        // 5. Unit-norm AdaFace IR101 (rawFeatureNorm == 0f) must NOT hide Confirmed Large Posed Group members!
        assertTrue(
            "Unit-norm AdaFace (rawFeatureNorm=0f) posed group member must stay visible in Viewer",
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                sceneType = FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP,
                isBackgroundPasserby = false,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = true,
                isDegradedNoDrift = false,
                isViewerOnlyRecovery = false,
                aiSubjectSaliency = 0.25f,
                aiDepthScore = 0.50f,
                absEulerY = 55f,
                rawFeatureNorm = 0f,
                isPosedGroupMember = true,
                scrfdConfidence = 0.72f,
                juryRealHumanProb = 0.75f
            )
        )
    }

    @Test
    fun overheadPettedTuxedoCatPassesPersonRemovedNaturalBgAnd180OrientationWhilePlushToysStayBlocked() {
        // Exact measured SigLIP-2 Pet Jury raw cosine vectors on the overhead tuxedo cat on a fluffy
        // cream rug while being petted (YOLO11m-seg CAT=0.945, PERSON=0.648 overlapping 20.7% of ROI):
        // Raw tight + wide rejects on PERSON clutter (`clear-PERSON`) with mild rug TOY (~0.14).
        val rawTight = petScores(
            PetConcept.CAT to 0.0812f,
            PetConcept.DOG to 0.0775f,
            PetConcept.MONKEY to 0.0703f,
            PetConcept.TOY_OR_STATUE to 0.0787f,
            PetConcept.PERSON to 0.0865f,
            PetConcept.NO_ANIMAL to 0.0799f
        )
        val rawWide = petScores(
            PetConcept.CAT to 0.0792f,
            PetConcept.DOG to 0.0873f,
            PetConcept.TOY_OR_STATUE to 0.0880f,
            PetConcept.PERSON to 0.0973f,
            PetConcept.NO_ANIMAL to 0.0687f
        )
        val rawVerdict = SubjectVerificationJury.judgePet(
            tightScores = rawTight,
            wideScores = rawWide,
            claimed = PetConcept.CAT,
            temperature = 112.8f,
            strongDualDetectorConfirmation = false
        )
        assertTrue("Raw overhead petting crop rejects on PERSON clutter", rawVerdict.reject)
        assertEquals("clear-PERSON", rawVerdict.reason)
        assertFalse("Raw TOY~0.14 stays excluded from unrestricted studio-gray masked Jury", rawVerdict.isClutterOnlyRejection)
        assertTrue("Raw verdict qualifies for strict person-removed natural-bg check", rawVerdict.isFluffyBedClutterAttachEligible)

        // Default (unrestricted) masked Jury still returns null when allowMildFluffyBedToyClutter=false
        assertNull(
            SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
                maskedScores = petScores(PetConcept.CAT to 0.0975f),
                claimed = PetConcept.CAT,
                rawVerdict = rawVerdict,
                temperature = 112.8f,
                allowMildFluffyBedToyClutter = false
            )
        )

        // Person-removed natural-bg crop at 0 deg (exact full-vector SigLIP-2 probabilities:
        // CAT=0.252, DOG=0.224, RABBIT+GUINEA_PIG+SMALL_PET=0.089 -> DOM=0.565, MONKEY=0.149, TOY=0.032, PERSON=0.093):
        // passes strict check AND triggers 180 deg refinement because claimedP (0.252) < 0.35!
        val carved0Scores = petScores(
            PetConcept.CAT to 0.0854f,
            PetConcept.DOG to 0.0844f,
            PetConcept.RABBIT to 0.0730f,
            PetConcept.GUINEA_PIG to 0.0680f,
            PetConcept.SMALL_PET to 0.0660f,
            PetConcept.MONKEY to 0.0807f,
            PetConcept.TOY_OR_STATUE to 0.0672f,
            PetConcept.PERSON to 0.0766f,
            PetConcept.NO_ANIMAL to 0.0700f
        )
        val v0 = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = carved0Scores,
            claimed = PetConcept.CAT,
            rawVerdict = rawVerdict,
            temperature = 112.8f,
            allowMildFluffyBedToyClutter = true
        )
        assertNotNull(v0)
        assertFalse("Person-removed natural-bg 0 deg crop must pass strict check (reason=${v0!!.reason})", v0.reject)
        assertTrue("Low-margin 0 deg verdict should allow 180 deg upside-down confirmation", SubjectVerificationJury.shouldRetryMaskedPetAt180Degrees(v0))

        // Even if an upside-down tuxedo cat's 0 deg tail nudges MONKEY slightly over 0.18 (~0.19)
        // while CAT still leads DOM > 0.55 and raw crop had < 0.08 wildlife, 180 deg retry is allowed!
        val carved0MildTail = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = petScores(
                PetConcept.CAT to 0.0854f,
                PetConcept.DOG to 0.0844f,
                PetConcept.MONKEY to 0.0807f,
                PetConcept.TOY_OR_STATUE to 0.0672f,
                PetConcept.PERSON to 0.0766f,
                PetConcept.NO_ANIMAL to 0.0700f
            ),
            claimed = PetConcept.CAT,
            rawVerdict = rawVerdict,
            temperature = 112.8f,
            allowMildFluffyBedToyClutter = true
        )
        assertNotNull(carved0MildTail)
        assertTrue("Mild 0.19 MONKEY at 0 deg rejects at 0 deg but permits 180 deg check", carved0MildTail!!.reject)
        assertTrue(SubjectVerificationJury.shouldRetryMaskedPetAt180Degrees(carved0MildTail))

        // Person-removed natural-bg crop rotated 180 deg: overwhelming CAT victory (DOM ~0.80, CAT ~0.62, TOY ~0.03)!
        val carved180Scores = petScores(
            PetConcept.CAT to 0.0975f,
            PetConcept.DOG to 0.0822f,
            PetConcept.MONKEY to 0.0785f,
            PetConcept.TOY_OR_STATUE to 0.0702f,
            PetConcept.PERSON to 0.0714f,
            PetConcept.NO_ANIMAL to 0.0650f
        )
        val v180 = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = carved180Scores,
            claimed = PetConcept.CAT,
            rawVerdict = rawVerdict,
            temperature = 112.8f,
            allowMildFluffyBedToyClutter = true
        )
        assertNotNull(v180)
        assertFalse("Person-removed 180 deg cat crop must pass cleanly", v180!!.reject)
        assertEquals("accept-masked", v180.reason)
        assertTrue("180 deg CAT prob (${v180.claimedSpeciesProb}) should exceed 0.55", v180.claimedSpeciesProb >= 0.55f)
        assertTrue("180 deg domestic prob (${v180.domesticPetProb}) should exceed 0.75", v180.domesticPetProb >= 0.75f)

        // Negative Control 1: Real plush toy next to a person — even after person removal, TOY stays >= 0.12 -> VETO + NO 180 retry!
        val plushCarved = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = petScores(
                PetConcept.CAT to 0.088f,
                PetConcept.TOY_OR_STATUE to 0.079f,
                PetConcept.PERSON to 0.060f
            ),
            claimed = PetConcept.CAT,
            rawVerdict = rawVerdict,
            temperature = 112.8f,
            allowMildFluffyBedToyClutter = true
        )
        assertNotNull(plushCarved)
        assertTrue("Plush toy retaining TOY >= 0.12 after person carving must reject", plushCarved!!.reject)
        assertEquals("masked-wild-TOY_OR_STATUE", plushCarved.reason)
        assertFalse("Real toy veto must NEVER retry at 180 deg", SubjectVerificationJury.shouldRetryMaskedPetAt180Degrees(plushCarved))

        // Negative Control 2: Monkey/lemur after person removal -> VETO + NO 180 retry!
        val monkeyCarved = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = petScores(
                PetConcept.CAT to 0.085f,
                PetConcept.MONKEY to 0.083f,
                PetConcept.PERSON to 0.055f
            ),
            claimed = PetConcept.CAT,
            rawVerdict = rawVerdict,
            temperature = 112.8f,
            allowMildFluffyBedToyClutter = true
        )
        assertNotNull(monkeyCarved)
        assertTrue("Monkey/lemur after person carving must reject", monkeyCarved!!.reject)
        assertFalse("Wildlife veto must NEVER retry at 180 deg", SubjectVerificationJury.shouldRetryMaskedPetAt180Degrees(monkeyCarved))

        // Negative Control 3: ContrastToy & printed vetoes must be recognized as non-pet wild vetoes and block 180 deg retry!
        assertTrue(SubjectVerificationJury.isNonPetWildRejectionReason("masked-tagger-statue-or-toy"))
        assertFalse(
            SubjectVerificationJury.shouldRetryMaskedPetAt180Degrees(
                SubjectVerificationJury.PetVerdict(0f, 0f, PetConcept.TOY_OR_STATUE, 1f, reject = true, reason = "masked-tagger-statue-or-toy")
            )
        )
        assertFalse(
            SubjectVerificationJury.shouldRetryMaskedPetAt180Degrees(
                SubjectVerificationJury.PetVerdict(0f, 0f, PetConcept.TOY_OR_STATUE, 1f, reject = true, reason = "masked-wild-printed-or-screen")
            )
        )
    }

    @Test
    fun `overhead petted cat survives noisy ML Kit Horn-Goat-Toy labels, person-occluded wild-rival blips, and weak raw accepts while wildlife stays blocked`() {
        // 1. Exact 20260731_122552.jpg EfficientNet-Lite2 distribution (CAT=0.09, DOG=0.29, PRIM=0.023,
        //    HOOF=0, PIG=0, BEAR=0, TED=0) + YOLO11m-seg CAT=0.945 + noisy ML Kit Horn/Goat/Toy tags:
        //    must defer cleanly to SigLIP-2 Pet Jury (never return null pre-Jury!).
        val overheadCatProbs = probs(
            285 to 0.05f, // Egyptian cat
            284 to 0.04f, // Siamese cat
            232 to 0.14f, // Border collie tail bleed on black-and-white tuxedo coat
            240 to 0.15f, // Appenzeller tail bleed
            384 to 0.008f // tiny indri bleed (< 0.05)
        )
        val noisyMlLabels = listOf(
            "Ear" to 0.82f,
            "Dog" to 0.77f,
            "Horn" to 0.72f,
            "Fun" to 0.68f,
            "Goat" to 0.62f,
            "Toy" to 0.52f
        )
        val det = PetRecognitionEngine.detectDomesticPet(
            probs = overheadCatProbs,
            analysis = AnimalTaxonomy.analyze(overheadCatProbs),
            mlKitLabels = noisyMlLabels,
            isLocalizedCrop = true,
            semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
            semanticScore = 0.945f,
            deferWildToJury = true
        )
        assertNotNull("Strong YOLO CAT=0.945 with clean EffNet wildlife must defer noisy ML Kit labels to SigLIP-2", det)
        assertEquals(PetSpecies.CAT, det!!.species)

        // Negative Control 1A: Unmistakable swine/zoo ML Kit labels (Pig, Monkey, Elephant) STAY strictly vetoed!
        for (zooLbl in listOf("Pig", "Monkey", "Elephant", "Giraffe", "Zebra")) {
            assertNull(
                "Unmistakable zoo/swine label '$zooLbl' must stay blocked even at YOLO 0.945",
                PetRecognitionEngine.detectDomesticPet(
                    probs = overheadCatProbs,
                    analysis = AnimalTaxonomy.analyze(overheadCatProbs),
                    mlKitLabels = listOf(zooLbl to 0.65f, "Dog" to 0.77f),
                    isLocalizedCrop = true,
                    semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                    semanticScore = 0.945f,
                    deferWildToJury = true
                )
            )
        }
        // Negative Control 1B: Real hoofed/teddy EfficientNet mass STAY blocked even at YOLO 0.945!
        val realGoatProbs = probs(285 to 0.12f, 232 to 0.16f, 350 to 0.08f /* ibex/goat */)
        assertNull(
            "Crop with real hoofed EfficientNet mass must stay blocked",
            PetRecognitionEngine.detectDomesticPet(
                probs = realGoatProbs,
                analysis = AnimalTaxonomy.analyze(realGoatProbs),
                mlKitLabels = listOf("Goat" to 0.62f, "Horn" to 0.72f),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.945f,
                deferWildToJury = true
            )
        )
        val realPlushProbs = probs(285 to 0.12f, 232 to 0.16f, 850 to 0.20f /* teddy */)
        assertNull(
            "Crop with teddy EfficientNet mass + ML Kit Toy must stay blocked",
            PetRecognitionEngine.detectDomesticPet(
                probs = realPlushProbs,
                analysis = AnimalTaxonomy.analyze(realPlushProbs),
                mlKitLabels = listOf("Toy" to 0.65f, "Plush" to 0.60f),
                isLocalizedCrop = true,
                semanticCocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.945f,
                deferWildToJury = true
            )
        )

        // 2. Person-occluded raw wild-rival retry: Bear/Panda/Swan/Sloth blip on cluttered crop
        //    is retry-eligible ONLY via strict natural-bg person carving; Monkey/Lemur/Pig/Cow/Wolf STAY blocked!
        val rawBearBlip = SubjectVerificationJury.PetVerdict(
            domesticPetProb = 0f,
            claimedSpeciesProb = 0f,
            topNonPet = PetConcept.WILD_ZOO_ANIMAL,
            topNonPetProb = 1f,
            reject = true,
            reason = "wild-rival-Bear",
            rawTightMaxWildProb = 1f
        )
        assertTrue(rawBearBlip.isPersonOccludedWildRivalRetryEligible)
        assertFalse("Must NOT open studio-gray clutter path", rawBearBlip.isClutterOnlyRejection)
        for (blocked in listOf("Monkey", "Lemur", "Gorilla", "Pig", "Boar", "Cow", "Sheep", "Horse", "Wolf", "Lion", "Elephant")) {
            val blockedV = rawBearBlip.copy(reason = "wild-rival-$blocked")
            assertFalse("Unmistakable zoo/livestock rival '$blocked' must NEVER retry", blockedV.isPersonOccludedWildRivalRetryEligible)
        }

        // After person carving + 180 deg, real tuxedo cat passes strictly (DOM=0.96, CAT=0.88, clean rival)
        val carved180 = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = petScores(
                PetConcept.CAT to 0.114f,
                PetConcept.DOG to 0.088f,
                PetConcept.TOY_OR_STATUE to 0.065f,
                PetConcept.PERSON to 0.064f
            ),
            claimed = PetConcept.CAT,
            rawVerdict = rawBearBlip,
            temperature = 112.8f,
            wildRival = SubjectVerificationJury.WildRivalEvidence(
                tightRivalLabel = "Swan",
                tightRivalCos = 0.082f,
                tightClaimedCos = 0.115f,
                isSigLip2 = true
            ),
            allowPersonOccludedConfirmation = true
        )
        assertNotNull(carved180)
        assertFalse("Person-carved 180 deg tuxedo cat must pass strictly after Bear blip", carved180!!.reject)
        assertTrue(carved180.domesticPetProb >= 0.85f && carved180.claimedSpeciesProb >= 0.75f)

        // Negative Control 2: Real bear next to a person stays rejected after person carving!
        val realBearAfterCarve = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = petScores(PetConcept.CAT to 0.095f, PetConcept.BEAR_WILD to 0.085f),
            claimed = PetConcept.CAT,
            rawVerdict = rawBearBlip,
            temperature = 112.8f,
            wildRival = SubjectVerificationJury.WildRivalEvidence(
                tightRivalLabel = "Bear",
                tightRivalCos = 0.115f,
                tightClaimedCos = 0.090f,
                isSigLip2 = true
            ),
            allowPersonOccludedConfirmation = true
        )
        assertNotNull(realBearAfterCarve)
        assertTrue("Real bear must STILL be rejected after person carving", realBearAfterCarve!!.reject)

        // 3. Weak raw acceptance (watch11 seq=324: dom=0.66, DOG=0.32, CAT=0.19 < 0.45) upgrades
        //    cleanly via allowPersonOccludedConfirmation!
        val weakRawAccept = SubjectVerificationJury.PetVerdict(
            domesticPetProb = 0.66f,
            claimedSpeciesProb = 0.19f,
            topNonPet = PetConcept.PERSON,
            topNonPetProb = 0.31f,
            reject = false,
            reason = "accept",
            resolvedDomesticConcept = PetConcept.DOG,
            resolvedDomesticProb = 0.32f
        )
        val upgradedWeak = SubjectVerificationJury.judgeMaskedPetClutterSecondOpinion(
            maskedScores = petScores(PetConcept.CAT to 0.112f, PetConcept.DOG to 0.086f, PetConcept.PERSON to 0.062f),
            claimed = PetConcept.CAT,
            rawVerdict = weakRawAccept,
            temperature = 112.8f,
            allowPersonOccludedConfirmation = true
        )
        assertNotNull(upgradedWeak)
        assertFalse(upgradedWeak!!.reject)
        assertTrue("Upgraded verdict must boost CAT probability decisively", upgradedWeak.claimedSpeciesProb >= 0.70f)

        // 4. Proposal gate promotion & monotonicity:
        //    4A: Pre-fallback overhead cat confirmed by natural-bg person carving promotes to standardPass
        //        even with ZERO prior established clusters (`canAttachToEstablishedCluster = false`)!
        val promoted = PetRecognitionEngine.evaluatePetProposalGate(
            isPreFallbackAttachOnly = true,
            hasLocalizedOrMaskedDetection = false,
            acceptedByMaskedJury = true,
            acceptedByNaturalBgPersonCarve = true,
            portraitConfirmed = false,
            vetoedByVlm = false,
            resolvedMatchesClaimed = true,
            resolvedDomesticProb = 0.96f,
            resolvedClaimedProb = 0.85f,
            resolvedReason = "accept-masked",
            yoloScore = 0.945f,
            cropWildCleanForAttachRescue = true,
            canAttachToEstablishedCluster = false,
            rawClutterOrFluffyBedEligible = false
        )
        assertTrue("Natural-bg person-carved high-margin verdict must promote to verifiedProposal", promoted.verifiedProposal)
        assertFalse(promoted.attachOnlyRescuePass)

        //    4B: Monotonicity — dualConfirmedIndoorPet that passed raw Jury with low claimed prob (0.19)
        //        falls cleanly into attachOnlyRescuePass instead of vanishing with both false!
        val monotonicAttach = PetRecognitionEngine.evaluatePetProposalGate(
            isPreFallbackAttachOnly = false,
            hasLocalizedOrMaskedDetection = false,
            acceptedByMaskedJury = false,
            acceptedByNaturalBgPersonCarve = false,
            portraitConfirmed = false,
            vetoedByVlm = false,
            resolvedMatchesClaimed = true,
            resolvedDomesticProb = 0.66f,
            resolvedClaimedProb = 0.19f,
            resolvedReason = "accept",
            yoloScore = 0.93f,
            cropWildCleanForAttachRescue = true,
            canAttachToEstablishedCluster = true,
            rawClutterOrFluffyBedEligible = false
        )
        assertFalse(monotonicAttach.verifiedProposal)
        assertTrue("Jury-accepted low-margin proposal must not vanish when established cluster exists", monotonicAttach.attachOnlyRescuePass)

        //    4C: Negative control — vetoed plush toy / wild animal must return BOTH false!
        val rejectedControl = PetRecognitionEngine.evaluatePetProposalGate(
            isPreFallbackAttachOnly = true,
            hasLocalizedOrMaskedDetection = false,
            acceptedByMaskedJury = false,
            acceptedByNaturalBgPersonCarve = false,
            portraitConfirmed = false,
            vetoedByVlm = true,
            resolvedMatchesClaimed = true,
            resolvedDomesticProb = 0.10f,
            resolvedClaimedProb = 0.08f,
            resolvedReason = "wild-TOY_OR_STATUE",
            yoloScore = 0.88f,
            cropWildCleanForAttachRescue = true,
            canAttachToEstablishedCluster = true,
            rawClutterOrFluffyBedEligible = false
        )
        assertFalse(rejectedControl.verifiedProposal)
        assertFalse(rejectedControl.attachOnlyRescuePass)
    }

    // -------------------------------------------------------------------------
    // 9. Top-down eating & curled basket tabby cats vs real wildlife rivals
    // -------------------------------------------------------------------------

    @Test
    fun topDownEatingAndBasketTabbyCats_getDualDetectorMimicProtectionWhileWildlifeStaysRejected() {
        // 1. Dual-detector confirmation for high-YOLO zero-wildlife dominant indoor cats/dogs:
        //    Eating tabby cat (watch11 seq=866): YOLO=0.934, EffNet CAT=0.379, runnerUp=0.012 (31x lead, zero wildlife)
        val eatingCatProbs = probs(281 to 0.250f, 285 to 0.129f, 232 to 0.012f)
        assertTrue(
            "High-YOLO zero-wildlife dominant top-down eating cat (EffNet=0.379) must earn dual-detector confirmation",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.934f,
                probs = eatingCatProbs,
                analysis = AnimalTaxonomy.analyze(eatingCatProbs)
            )
        )

        //    Basket tabby cat #1 (20260508_182221.jpg, seq=868): YOLO=0.902, EffNet CAT=0.316, zero wildlife
        val basketCatProbs = probs(281 to 0.216f, 282 to 0.100f, 285 to 0.000f)
        assertTrue(
            "High-YOLO zero-wildlife dominant basket cat (EffNet=0.316) must earn dual-detector confirmation",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.902f,
                probs = basketCatProbs,
                analysis = AnimalTaxonomy.analyze(basketCatProbs)
            )
        )

        //    Basket tabby cat #2 (20260508_182217.jpg, seq=869): white perforated laundry basket soaks
        //    up ~28% ImageNet softmax (washer=897, hamper=588, strainer=828), leaving catMass=0.102–0.129
        //    which is still >8x runner-up (dog=0.012–0.016) & ~87% of all animal mass with zero wildlife!
        val basketCat2Probs = probs(
            281 to 0.065f, 282 to 0.037f, /* cat = 0.102 */
            232 to 0.012f, /* dog runner-up */
            360 to 0.004f, /* tiny sm noise */
            897 to 0.109f, 588 to 0.094f, 828 to 0.070f /* laundry basket classes */
        )
        assertTrue(
            "Container-diluted zero-wildlife dominant basket cat #2 (@1920 YOLO=0.770, cat=0.102) must earn dual confirmation",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.770f,
                probs = basketCat2Probs,
                analysis = AnimalTaxonomy.analyze(basketCat2Probs)
            )
        )
        assertTrue(
            "Container-diluted basket cat #2 (@2560 Rescan YOLO=0.902) must earn dual confirmation",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.902f,
                probs = basketCat2Probs,
                analysis = AnimalTaxonomy.analyze(basketCat2Probs)
            )
        )

        //    Negative Control 1E: Real Koala (ImageNet 105 in SMALL_MAMMAL) must NEVER earn dual confirmation!
        val realKoalaBleedProbs = probs(281 to 0.12f, 105 to 0.03f /* koala */)
        assertFalse(
            "Crop with Koala (SMALL_MAMMAL >= 0.025) must NOT earn container-diluted dual confirmation",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.90f,
                probs = realKoalaBleedProbs,
                analysis = AnimalTaxonomy.analyze(realKoalaBleedProbs)
            )
        )

        //    Negative Control 1F: Diluted crop with < 75% animal share or weak YOLO (< 0.75) stays dual=false!
        val mixedDilutedProbs = probs(281 to 0.11f, 232 to 0.045f, 897 to 0.15f)
        assertFalse(
            "Container-diluted crop below 75% animal share / 4x lead must stay dual=false",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.90f,
                probs = mixedDilutedProbs,
                analysis = AnimalTaxonomy.analyze(mixedDilutedProbs)
            )
        )
        assertFalse(
            "Container-diluted crop with YOLO < 0.75 must stay dual=false",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.70f,
                probs = basketCat2Probs,
                analysis = AnimalTaxonomy.analyze(basketCat2Probs)
            )
        )

        //    Negative Control 1A: Small-mammal / wildlife bleed (e.g. hedgehog/raccoon/otter) MUST stay dual=false!
        val wildlifeBleedProbs = probs(281 to 0.34f, 334 to 0.06f /* porcupine/hedgehog SM */)
        assertFalse(
            "Crop with SMALL_MAMMAL EfficientNet mass >= 0.03 must NOT get high-YOLO dual confirmation",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.92f,
                probs = wildlifeBleedProbs,
                analysis = AnimalTaxonomy.analyze(wildlifeBleedProbs)
            )
        )

        //    Negative Control 1B: Owl / bird bleed MUST stay dual=false!
        val owlBleedProbs = probs(281 to 0.34f, 24 to 0.05f /* great grey owl */)
        assertFalse(
            "Crop with BIRD EfficientNet mass >= 0.03 must NOT get high-YOLO dual confirmation",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.92f,
                probs = owlBleedProbs,
                analysis = AnimalTaxonomy.analyze(owlBleedProbs)
            )
        )

        //    Negative Control 1C: Weak YOLO (< 0.80) with EffNet < 0.42 MUST stay dual=false!
        assertFalse(
            "Low-YOLO crop below 0.42 catMass must stay dual=false",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.65f,
                probs = eatingCatProbs,
                analysis = AnimalTaxonomy.analyze(eatingCatProbs)
            )
        )

        //    Negative Control 1D: Non-dominant runner-up (< 4x lead) MUST stay dual=false!
        val closeRunnerUpProbs = probs(281 to 0.32f, 207 to 0.12f /* golden retriever */)
        assertFalse(
            "Ambiguous cat/dog split (< 4x runner-up lead) must stay dual=false below 0.42",
            PetRecognitionEngine.hasStrongDualDetectorPetConfirmation(
                species = PetSpecies.CAT,
                cocoClassId = SemanticSegmentationEngine.COCO_CLASS_CAT,
                semanticScore = 0.90f,
                probs = closeRunnerUpProbs,
                analysis = AnimalTaxonomy.analyze(closeRunnerUpProbs)
            )
        )

        // 2. Wild-animal rival veto for dual-confirmed top-down/curled indoor cats:
        //    2A: Top-down eating tabby cat @1920 & @2560 (ringed tail + pointy ears -> Owl tight, Coati/Raccoon wide)
        val eatingCat2560 = SubjectVerificationJury.WildRivalEvidence(
            tightRivalLabel = "Owl",
            tightRivalCos = 0.105f,
            tightClaimedCos = 0.088f,
            wideRivalLabel = "Coati",
            wideRivalCos = 0.095f,
            wideClaimedCos = 0.085f,
            isSigLip2 = true
        )
        assertNull(
            "Dual-confirmed top-down eating tabby cat (Owl/Coati mild blip) must NOT be vetoed",
            SubjectVerificationJury.evaluateWildAnimalRivalVeto(
                claimed = PetConcept.CAT,
                evidence = eatingCat2560,
                strongDualDetectorConfirmation = true,
                hasLivestockOrZooInScene = false
            )
        )

        //    2B: Basket tabby cat @1920 & @2560 (curled gray-brown fur -> Hedgehog/Coati)
        val basketCat = SubjectVerificationJury.WildRivalEvidence(
            tightRivalLabel = "Hedgehog",
            tightRivalCos = 0.099f,
            tightClaimedCos = 0.085f,
            wideRivalLabel = "Hedgehog",
            wideRivalCos = 0.098f,
            wideClaimedCos = 0.084f,
            isSigLip2 = true
        )
        assertNull(
            "Dual-confirmed curled basket tabby cat (Hedgehog mild blip) must NOT be vetoed",
            SubjectVerificationJury.evaluateWildAnimalRivalVeto(
                claimed = PetConcept.CAT,
                evidence = basketCat,
                strongDualDetectorConfirmation = true,
                hasLivestockOrZooInScene = false
            )
        )

        //    2C: Mixed-view bug fix — losing non-mimic on tight (Bear=0.075 < Cat=0.092) must NEVER
        //        strip indoor curled-fur mimic protection from wide (Hedgehog/Raccoon/Sloth)!
        val mixedLosingNonMimic = SubjectVerificationJury.WildRivalEvidence(
            tightRivalLabel = "Bear",
            tightRivalCos = 0.075f,
            tightClaimedCos = 0.092f,
            wideRivalLabel = "Hedgehog",
            wideRivalCos = 0.101f,
            wideClaimedCos = 0.082f,
            isSigLip2 = true
        )
        assertNull(
            "Losing non-mimic tight rival must NOT strip indoor mimic protection from wide view",
            SubjectVerificationJury.evaluateWildAnimalRivalVeto(
                claimed = PetConcept.CAT,
                evidence = mixedLosingNonMimic,
                strongDualDetectorConfirmation = true,
                hasLivestockOrZooInScene = false
            )
        )

        //    2D: Tight non-primate Bear blip (0.091 vs 0.085) when wide overwhelmingly confirms indoor cat!
        val tightBearBlipWideCat = SubjectVerificationJury.WildRivalEvidence(
            tightRivalLabel = "Bear",
            tightRivalCos = 0.091f,
            tightClaimedCos = 0.085f,
            wideRivalLabel = "Raccoon",
            wideRivalCos = 0.080f,
            wideClaimedCos = 0.104f,
            isSigLip2 = true
        )
        assertNull(
            "Mild tight Bear blip (<0.105) overridden by overwhelming wide indoor cat (+0.024) must pass",
            SubjectVerificationJury.evaluateWildAnimalRivalVeto(
                claimed = PetConcept.CAT,
                evidence = tightBearBlipWideCat,
                strongDualDetectorConfirmation = true,
                hasLivestockOrZooInScene = false
            )
        )

        //    2E: Basket cat #2 (20260508_182217.jpg) @1920 & @2560 (Hedgehog tight, Owl/Coati wide)
        val basketCat2Veto = SubjectVerificationJury.WildRivalEvidence(
            tightRivalLabel = "Hedgehog",
            tightRivalCos = 0.089f,
            tightClaimedCos = 0.069f,
            wideRivalLabel = "Owl",
            wideRivalCos = 0.092f,
            wideClaimedCos = 0.079f,
            isSigLip2 = true
        )
        assertNull(
            "Dual-confirmed basket cat #2 (Hedgehog/Owl mild blip) must NOT be vetoed",
            SubjectVerificationJury.evaluateWildAnimalRivalVeto(
                claimed = PetConcept.CAT,
                evidence = basketCat2Veto,
                strongDualDetectorConfirmation = true,
                hasLivestockOrZooInScene = false
            )
        )

        //    2F: Top-down tabby cat in grey plush bed (20250926_101835.jpg) -> mild Koala/Coati blip
        val greyBedCat = SubjectVerificationJury.WildRivalEvidence(
            tightRivalLabel = "Koala",
            tightRivalCos = 0.090f,
            tightClaimedCos = 0.071f,
            wideRivalLabel = "Coati",
            wideRivalCos = 0.087f,
            wideClaimedCos = 0.069f,
            isSigLip2 = true
        )
        assertNull(
            "Dual-confirmed top-down tabby in grey plush bed (Koala/Coati mild blip) must NOT be vetoed",
            SubjectVerificationJury.evaluateWildAnimalRivalVeto(
                claimed = PetConcept.CAT,
                evidence = greyBedCat,
                strongDualDetectorConfirmation = true,
                hasLivestockOrZooInScene = false
            )
        )

        // 3. Strict wildlife negative controls — real wild animals MUST stay rejected!
        //    3A: Real Owl / Coati / Raccoon / Hedgehog / Koala without dual confirmation (or in a zoo/outdoor scene)
        assertNotNull(
            "Eating-cat-level Owl/Coati scores WITHOUT dual confirmation must STILL be rejected",
            SubjectVerificationJury.evaluateWildAnimalRivalVeto(
                claimed = PetConcept.CAT,
                evidence = eatingCat2560,
                strongDualDetectorConfirmation = false,
                hasLivestockOrZooInScene = false
            )
        )
        assertNotNull(
            "Owl/Coati scores in a zoo/livestock scene must STILL be rejected even if dual=true",
            SubjectVerificationJury.evaluateWildAnimalRivalVeto(
                claimed = PetConcept.CAT,
                evidence = eatingCat2560,
                strongDualDetectorConfirmation = true,
                hasLivestockOrZooInScene = true
            )
        )

        //    3B: Real Raccoon / Coati / Owl / Hedgehog / Sloth / Koala with decisive dual-view SigLIP-2 margin
        //        MUST STILL be rejected EVEN if dual=true!
        for (wildSpecies in listOf("Raccoon", "Coati", "Owl", "Hedgehog", "Sloth", "Koala")) {
            val realWild = SubjectVerificationJury.WildRivalEvidence(
                tightRivalLabel = wildSpecies,
                tightRivalCos = 0.118f,
                tightClaimedCos = 0.090f,
                wideRivalLabel = wildSpecies,
                wideRivalCos = 0.112f,
                wideClaimedCos = 0.088f,
                isSigLip2 = true
            )
            assertNotNull(
                "Real $wildSpecies with decisive dual-view margin must STAY rejected even with dual=true",
                SubjectVerificationJury.evaluateWildAnimalRivalVeto(
                    claimed = PetConcept.CAT,
                    evidence = realWild,
                    strongDualDetectorConfirmation = true,
                    hasLivestockOrZooInScene = false
                )
            )
        }

        //    3C: Unmistakable zoo primates (Monkey/Lemur) MUST NEVER get tight-blip forgiveness!
        for (primate in listOf("Monkey", "Lemur")) {
            val tightPrimate = SubjectVerificationJury.WildRivalEvidence(
                tightRivalLabel = primate,
                tightRivalCos = 0.094f,
                tightClaimedCos = 0.086f,
                wideRivalLabel = "Raccoon",
                wideRivalCos = 0.075f,
                wideClaimedCos = 0.105f,
                isSigLip2 = true
            )
            assertNotNull(
                "Zoo primate '$primate' must NEVER be forgiven by wide indoor cat confirmation",
                SubjectVerificationJury.evaluateWildAnimalRivalVeto(
                    claimed = PetConcept.CAT,
                    evidence = tightPrimate,
                    strongDualDetectorConfirmation = true,
                    hasLivestockOrZooInScene = false
                )
            )
        }
    }
}
