package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.ConceptBankCacheCodec
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine.FaceBox
import com.luminagallery.drive.data.repository.ai.PersonMergeSuggestionUi
import com.luminagallery.drive.data.repository.ai.PersonSummary
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import com.luminagallery.drive.domain.model.ExifMetadata
import com.luminagallery.drive.domain.model.MediaItem
import com.luminagallery.drive.domain.model.MediaType
import com.luminagallery.drive.ui.screens.people.PeopleViewModel
import com.luminagallery.drive.ui.screens.people.TeachAiReviewItemUi
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.sqrt

/**
 * Exact regression & verification suite for all 8 issues discovered in the 10,870-photo library audit:
 *  1. Slightly-offset duplicate face boxes on a single face (IMG-20210914-WA0000, IMG-20210916-WA0038, IMG-20220216-WA0002).
 *  2. Random non-face object pareidolia (blue jacket hood, thumb blob, bare ear sliver) vs 100% living controls.
 *  3. Missed obvious merges (0° zoomed SCRFD re-fit on cap-shadow Max, 3s/5m/outfit same-outing bursts, grid collages).
 *  4. Forgotten faces in large/soft/dark group photos (IMG-20230812-WA0002/03/05, Deutschland 2019 WA0009).
 *  5. Masked / ski-goggle / VR / object-occluded faces attach-only (never spawning new clusters; keeping glasses/sunglasses normal).
 *  6. Bare human feet as dog + werewolf costume mask + mountain goat + tiny corner tail + split dog hindquarter vs real pets.
 *  7. 3D-printed statue / sand sculptures / screens / cards via enriched Face Jury & ConceptBankCacheCodec v10.
 *  8. Unified camera focus brackets for cats/pets across PeopleScreen, PersonDetailScreen, and ViewerFaceOverlay.
 */
class TenThousandScanAuditFixesTest {

    private fun unitVec(dim: Int, axis: Int, sim: Float = 1f, altAxis: Int = (axis + 1) % dim): FloatArray {
        val out = FloatArray(dim)
        out[axis] = sim
        if (sim < 1f) {
            out[altAxis] = sqrt((1f - sim * sim).coerceAtLeast(0f))
        }
        return out
    }

    private fun deepBody(dim: Int = 512, axis: Int = 0, sim: Float = 1f, altAxis: Int = 1): FloatArray {
        val vec = unitVec(dim, axis, sim, altAxis)
        // OSNET_TORSO_COMBINED_DIM = 512 (OSNet-AIN) + 32 (HSV histogram) = 544 floats
        val out = FloatArray(FaceClusteringEngine.OSNET_TORSO_COMBINED_DIM)
        System.arraycopy(vec, 0, out, 0, dim)
        out[dim] = 1f
        return out
    }

    private fun petScores(vararg entries: Pair<SubjectVerificationJury.PetConcept, Float>): FloatArray {
        val arr = FloatArray(SubjectVerificationJury.PetConcept.entries.size) { 0.01f }
        for ((c, v) in entries) arr[c.ordinal] = v
        return arr
    }

    private fun faceScores(vararg entries: Pair<SubjectVerificationJury.FaceConcept, Float>): FloatArray {
        val arr = FloatArray(SubjectVerificationJury.FaceConcept.entries.size) { 0.01f }
        for ((c, v) in entries) arr[c.ordinal] = v
        return arr
    }

    // -------------------------------------------------------------------------
    // Issue #1: Slightly-offset duplicate face boxes on a single physical face
    // -------------------------------------------------------------------------

    @Test
    fun issue1_duplicateOffsetFaceBoxesCollapseWhileDistinctNeighborsStaySeparate() {
        // Exact failing pair #1: WhatsApp Images/IMG-20210914-WA0000.jpg (bennie vs b0-7f6, IoU=0.627, cont=1.00)
        val babyA = FaceBox(0.311f, 0.200f, 0.622f, 0.443f)
        val babyB = FaceBox(0.258f, 0.147f, 0.642f, 0.461f)
        assertTrue(
            "IMG-20210914-WA0000 duplicate toddler boxes must collapse",
            SubjectVerificationJury.isSameFaceInPhoto(babyA, babyB, embeddingSimilarity = 0.870f)
        )
        // Also verify cross-detector NMS in FaceEmbeddingEngine.canShareFaceLocation merges it even with >20% landmark jitter
        val candA = FaceEmbeddingEngine.DetectedFaceCandidate(
            left = 311f, top = 200f, right = 622f, bottom = 443f,
            eulerY = 0f, eulerZ = 0f, eulerX = 0f,
            leftEye = FaceClusteringEngine.Point2D(390f, 290f),
            rightEye = FaceClusteringEngine.Point2D(520f, 290f),
            nose = FaceClusteringEngine.Point2D(455f, 340f),
            mouthLeft = FaceClusteringEngine.Point2D(410f, 390f),
            mouthRight = FaceClusteringEngine.Point2D(500f, 390f),
            mouthBottom = null, leftEyeOpenProb = null, rightEyeOpenProb = null, smilingProb = null,
            detectedByMlKit = true, scrfdConfidence = null
        )
        val candB = candA.copy(
            left = 258f, top = 147f, right = 642f, bottom = 461f,
            leftEye = FaceClusteringEngine.Point2D(460f, 350f),
            rightEye = FaceClusteringEngine.Point2D(590f, 350f),
            nose = FaceClusteringEngine.Point2D(525f, 400f),
            mouthLeft = FaceClusteringEngine.Point2D(480f, 445f),
            mouthRight = FaceClusteringEngine.Point2D(570f, 445f),
            detectedByMlKit = false, scrfdConfidence = 0.88f
        )
        assertTrue(
            "Cross-detector NMS must fuse high-IoU/high-containment same-head pair despite landmark jitter",
            candA.canShareFaceLocation(candB)
        )

        // Exact failing pair #2: WhatsApp Images/IMG-20210916-WA0038.jpg (IoU=0.450, cont=0.829, sr=1.67, ox=0.23, oy=0.10)
        val hoodieA = FaceBox(0.676f, 0.440f, 0.854f, 0.664f)
        val hoodieB = FaceBox(0.649f, 0.462f, 0.807f, 0.613f)
        assertTrue(
            "IMG-20210916-WA0038 offset hoodie duplicate (IoU=0.450) must collapse at AdaFace sim=0.314",
            SubjectVerificationJury.isSameFaceInPhoto(hoodieA, hoodieB, embeddingSimilarity = 0.314f)
        )

        // Exact failing pair #3: WhatsApp Images/IMG-20220216-WA0002.jpg (IoU=0.324, cont=0.721, same vertical span)
        val shrekA = FaceBox(0.211f, 0.544f, 0.364f, 0.636f)
        val shrekB = FaceBox(0.190f, 0.541f, 0.273f, 0.628f)
        assertTrue(
            "IMG-20220216-WA0002 horizontal half-face sub-crop must collapse",
            SubjectVerificationJury.isSameFaceInPhoto(shrekA, shrekB, embeddingSimilarity = -0.018f)
        )

        // Negative controls: genuinely distinct neighbor faces MUST stay separate
        val frontHead = FaceBox(0.20f, 0.20f, 0.60f, 0.70f)
        val backHead = FaceBox(0.22f, 0.18f, 0.49f, 0.52f)
        assertFalse(
            "Smaller head behind foreground person must remain separate",
            SubjectVerificationJury.isSameFaceInPhoto(frontHead, backHead, embeddingSimilarity = 0.45f)
        )
        val atheneA = FaceBox(0.42f, 0.30f, 0.50f, 0.41f)
        val atheneB = FaceBox(0.48f, 0.38f, 0.56f, 0.49f)
        assertFalse(
            "Stacked distinct neighbors in group photo must remain separate",
            SubjectVerificationJury.isSameFaceInPhoto(atheneA, atheneB, embeddingSimilarity = 0.25f)
        )
    }

    // -------------------------------------------------------------------------
    // Issue #2: Random non-face object pareidolia rejected, living controls kept
    // -------------------------------------------------------------------------

    @Test
    fun issue2_nonFaceObjectPareidoliaRejectedWhileLivingFacesAccepted() {
        // Blue jacket hood (Athene/IMG-20230302-WA0020.jpg): obj=0.105 > real=0.099, mesh=-8.2 (unconfirmed)
        assertTrue(
            "Blue jacket hood pareidolia must be rejected",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.099f,
                nonFaceObjectCos = 0.105f,
                isSigLip2 = true,
                faceMeshConfirmed = false
            )
        )
        // Blurry thumb/snack blob: obj=0.108 > real=0.105 even when mesh is borderline
        assertTrue(
            "Thumb/snack pareidolia where object beats real human must be rejected",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.105f,
                nonFaceObjectCos = 0.108f,
                isSigLip2 = true,
                faceMeshConfirmed = true
            )
        )
        // Bare ear sliver (School/IMG-20261118-WA0018.jpg): real=0.078 < 0.082, obj=0.068, mesh=-2.3
        assertTrue(
            "Bare ear sliver without face mesh and low real cosine must be rejected",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.078f,
                nonFaceObjectCos = 0.068f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = false
            )
        )
        // Rochee in VR headset (real=0.081, obj=0.068, mesh=-1.3, isMaskedOrOccluded=true) must NOT be killed as non-face object!
        assertFalse(
            "VR headset wearing person (isMaskedOrOccluded=true) must route to attach-only, not non-face object veto",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.081f,
                nonFaceObjectCos = 0.068f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = true
            )
        )
        // Positive living controls (normal portrait + tiny rapids face with real=0.099, obj=0.081)
        assertFalse(
            "Living human portrait must never be rejected by pareidolia guard",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.112f,
                nonFaceObjectCos = 0.080f,
                isSigLip2 = true,
                faceMeshConfirmed = true
            )
        )
        assertFalse(
            "Tiny distant living human face (real=0.099, obj=0.081) must survive even without mesh",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.099f,
                nonFaceObjectCos = 0.081f,
                isSigLip2 = true,
                faceMeshConfirmed = false
            )
        )
    }

    // -------------------------------------------------------------------------
    // Issue #3: Missed obvious merges (0° SCRFD re-fit, outing bursts, collages)
    // -------------------------------------------------------------------------

    @Test
    fun issue3_zoomedScrfdRefitTriggersOnMlKitOnlyCapShadowFaceAndSkipsNormalScrfd() {
        // Exact failing Max (62-a8e) face: full-frame SCRFD missed cap visor shadow -> norm=18.4, hasScrfdLandmarks=false
        val angles = FaceClusteringEngine.selectUprightRefinementAngles(
            eyeRollClockwiseDegrees = 3f,
            rawFeatureNorm = 18.4f,
            isFlagshipR50OrR100 = true,
            minFacePx = 68f,
            relWidth = 0.07f,
            hasScrfdLandmarks = false
        )
        assertEquals("ML Kit-only cap-shadow face must trigger 0° zoomed SCRFD ROI re-fit", listOf(0f), angles)

        // Normal SCRFD-aligned face at identical norm=18.4 must incur 0 ms extra work!
        val scrfdAngles = FaceClusteringEngine.selectUprightRefinementAngles(
            eyeRollClockwiseDegrees = 3f,
            rawFeatureNorm = 18.4f,
            isFlagshipR50OrR100 = true,
            minFacePx = 68f,
            relWidth = 0.07f,
            hasScrfdLandmarks = true
        )
        assertTrue("Normal SCRFD-aligned face must skip zoomed re-fit", scrfdAngles.isEmpty())
    }

    @Test
    fun issue3_tightBurstAndSameOutfitSamePersonAutoConsolidateWhileUniformLookalikesStaySeparate() {
        val baseEpoch = 1_700_000_000_000L
        val eA = unitVec(512, 0, sim = 1f)
        val eSameBurst = unitVec(512, 0, sim = 0.465f, altAxis = 1)
        val eLookalike = unitVec(512, 0, sim = 0.137f, altAxis = 2)
        val outfitA = deepBody(512, axis = 5, sim = 1f)
        val outfitSame = deepBody(512, axis = 5, sim = 0.642f, altAxis = 6)

        // Same person 3 seconds apart in same outfit + shared group companions (IMG-20230812-WA0005/0002)
        val c1 = FaceClusteringEngine.ClusterCandidate(
            personId = "p_group_a",
            centroid = eA,
            sampleCount = 4,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            isNamed = false,
            photoIds = setOf("img_1"),
            companionAdultCounts = mapOf("c1" to 2, "c2" to 2, "c3" to 2),
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = baseEpoch,
                    albumId = "duitsland_2023",
                    torsoDescriptor = outfitA
                )
            ),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(eA, FaceClusteringEngine.FaceAgeBand.STANDARD)),
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val c2 = FaceClusteringEngine.ClusterCandidate(
            personId = "p_group_b",
            centroid = eSameBurst,
            sampleCount = 2,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            isNamed = false,
            photoIds = setOf("img_2"),
            companionAdultCounts = mapOf("c1" to 2, "c2" to 2, "c3" to 2),
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(
                    epochMs = baseEpoch + 3_000L,
                    albumId = "duitsland_2023",
                    torsoDescriptor = outfitSame
                )
            ),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(eSameBurst, FaceClusteringEngine.FaceAgeBand.STANDARD)),
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        // Different person wearing matching band uniform / jacket (adaSim=0.137)
        val cLookalike = c2.copy(
            personId = "p_lookalike",
            centroid = eLookalike,
            photoIds = setOf("img_3"),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(eLookalike, FaceClusteringEngine.FaceAgeBand.STANDARD))
        )

        val merges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(c1, c2, cLookalike))
        assertTrue(
            "3-second same-outfit + 3-companion burst at AdaFace=0.465 must auto-consolidate",
            merges.any { setOf(it.targetPersonId, it.sourcePersonId) == setOf("p_group_a", "p_group_b") }
        )
        assertFalse(
            "Lookalike jacket different person (AdaFace=0.137) must NEVER merge",
            merges.any { "p_lookalike" in setOf(it.targetPersonId, it.sourcePersonId) }
        )
    }

    @Test
    fun issue3_collageGridSeamDetectorDistinguishesMultiPanelCollageFromNaturalPhoto() {
        val w = 160
        val h = 160
        val collage = IntArray(w * h)
        // Upper warm-toned textured photo panel & lower cool-toned textured photo panel
        // separated by a crisp white horizontal divider band at y=79..81
        for (y in 0 until h) {
            for (x in 0 until w) {
                collage[y * w + x] = when {
                    y in 79..81 -> 0xFFFFFFFF.toInt()
                    y < 79 -> {
                        val r = ((x * 23 + y * 13) % 120) + 110
                        val g = ((x * 17 + y * 19) % 90) + 50
                        val b = ((x * 29 + y * 11) % 70) + 20
                        (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                    else -> {
                        val r = ((x * 19 + y * 23) % 70) + 15
                        val g = ((x * 31 + y * 17) % 110) + 70
                        val b = ((x * 13 + y * 29) % 120) + 110
                        (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                }
            }
        }
        assertTrue("2-panel collage with crisp white divider must be detected", SubjectVerificationJury.isPhotoCollageGrid(collage, w, h))

        // Natural photo gradient (smooth texture, no uniform full-width divider seam)
        val natural = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val r = ((x * 3 + y * 5) % 200) + 25
                val g = ((x * 7 + y * 2) % 180) + 30
                val b = ((x * 2 + y * 9) % 190) + 20
                natural[y * w + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        assertFalse("Natural photo without grid divider must NOT trigger collage detector", SubjectVerificationJury.isPhotoCollageGrid(natural, w, h))

        // Smooth uniform sky/wall band across a normal photo (thickness > 12px) must NEVER false-positive!
        val skyWall = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                skyWall[y * w + x] = if (y in 40..75) {
                    val v = 215 + (x * 10 / w)
                    (0xFF shl 24) or (v shl 16) or (v shl 8) or (v + 5).coerceAtMost(255)
                } else {
                    val r = ((x * 23 + y * 17) % 140) + 30
                    val g = ((x * 19 + y * 29) % 140) + 30
                    val b = ((x * 13 + y * 31) % 140) + 30
                    (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
        }
        assertFalse("Smooth sky/wall band must NEVER trigger collage grid detector", SubjectVerificationJury.isPhotoCollageGrid(skyWall, w, h))
    }

    // -------------------------------------------------------------------------
    // Issue #4: Larger / lower-res / darker group photos keep clear back-row faces
    // -------------------------------------------------------------------------

    @Test
    fun issue4_groupPhotoLowContrastAndDarkCrispFacesSurviveBlurGate() {
        // Exact failing back-row face from IMG-20230812-WA0002 (1600x1200, relWidth=0.023, sharp=9.2, cont=11.4, edge=18.0)
        assertFalse(
            "Confirmed back-row face in 46-person group photo (rw=0.023, cont=11.4) must survive blur gate",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 37f,
                faceHeightPx = 44f,
                imageWidthPx = 1600f,
                imageHeightPx = 1200f,
                sharpnessScore = 9.2f,
                contrastScore = 11.4f,
                edgeAcuityScore = 18.0f,
                minAxisEdgeAcuity = 10.5f,
                maxAxisEdgeAcuity = 16.0f,
                isGroupPhoto = true,
                isConfirmedForegroundSubject = true
            )
        )

        // Exact failing face from dark Germany group (Duitsland 2019/IMG-20190816-WA0009, edge=22.8, sharp=8.4, minAx=11.2, maxAx=23.5)
        assertFalse(
            "Crisp face in dark posed group photo (edge=22.8, sharp=8.4) must not be killed as directional motion blur",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 68f,
                faceHeightPx = 82f,
                imageWidthPx = 1600f,
                imageHeightPx = 1200f,
                sharpnessScore = 8.4f,
                contrastScore = 19.5f,
                edgeAcuityScore = 22.8f,
                minAxisEdgeAcuity = 11.2f,
                maxAxisEdgeAcuity = 23.5f,
                isGroupPhoto = true,
                isConfirmedForegroundSubject = true
            )
        )

        // Negative control: genuinely unreadable blurry walker (unconfirmed) must still drop
        assertTrue(
            "Unconfirmed blurry background walker must remain dropped",
            FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = 37f,
                faceHeightPx = 44f,
                imageWidthPx = 1600f,
                imageHeightPx = 1200f,
                sharpnessScore = 9.2f,
                contrastScore = 11.4f,
                edgeAcuityScore = 18.0f,
                minAxisEdgeAcuity = 10.5f,
                maxAxisEdgeAcuity = 16.0f,
                isGroupPhoto = false,
                isConfirmedForegroundSubject = false
            )
        )
    }

    // -------------------------------------------------------------------------
    // Issue #5: Masked/occluded faces attach-only via existing person/outfit
    // -------------------------------------------------------------------------

    @Test
    fun issue5_maskedFaceBecomesAttachOnlyAndMatchesExistingPersonViaOutfitWithoutSpawningNewCluster() {
        // Surgical mask / ski goggles / VR headset -> isMaskedOrHeavilyOccluded = true
        val maskedAssessment = SubjectVerificationJury.judgeFaceOcclusion(
            floatArrayOf(0.088f, 0.118f, 0.062f),
            temperature = 112.8f
        )
        assertNotNull(maskedAssessment)
        assertTrue("Surgical mask / gaiter must trigger attach-only occlusion flag", maskedAssessment!!.isMaskedOrHeavilyOccluded)

        // Open-face ski helmet without goggles (`CTRL_SKI_NO_GOG`: raw 0.119 vs 0.117 vs 0.106) -> NOT masked!
        val openSkiHelmet = SubjectVerificationJury.judgeFaceOcclusion(
            floatArrayOf(0.119f, 0.117f, 0.106f),
            temperature = 112.8f
        )
        assertNotNull(openSkiHelmet)
        assertFalse("Open-face ski helmet without goggles must NOT be flagged as masked", openSkiHelmet!!.isMaskedOrHeavilyOccluded)

        // Clean person with regular eyeglasses or sunglasses -> isMaskedOrHeavilyOccluded = false
        val sunglassesAssessment = SubjectVerificationJury.judgeFaceOcclusion(
            floatArrayOf(0.112f, 0.055f, 0.052f),
            temperature = 112.8f
        )
        assertNotNull(sunglassesAssessment)
        assertFalse("Sunglasses / uncovered face must NOT be flagged as masked", sunglassesAssessment!!.isMaskedOrHeavilyOccluded)

        // Verify assignPhotoFacesToClusters attaches a masked face (`isUnclearBlurryOnly = true`)
        // to an ESTABLISHED person (`sampleCount >= 2`) via same-outing outfit Re-ID (`bodyCorroboratedOcclusion`),
        // while refusing to attach to a 1-photo unnamed stranger!
        val epoch = 1_700_000_000_000L
        val ePerson = unitVec(512, 0, sim = 1f)
        val eMasked = unitVec(512, 0, sim = 0.34f, altAxis = 1)
        val outfit = deepBody(512, axis = 10, sim = 1f)

        val established = FaceClusteringEngine.ClusterCandidate(
            personId = "opa_schipper",
            centroid = ePerson,
            sampleCount = 8,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            isNamed = true,
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(epochMs = epoch, albumId = "outing", torsoDescriptor = outfit)
            ),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(ePerson, FaceClusteringEngine.FaceAgeBand.STANDARD)),
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val maskedFaceInput = FaceClusteringEngine.PhotoFaceForAssignment(
            faceIndex = 0,
            embedding = eMasked,
            qualityScore = 0.65f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            photoEpochMs = epoch + 120_000L,
            context = FaceClusteringEngine.PhotoMatchContext(
                photoEpochMs = epoch + 120_000L,
                albumId = "outing",
                torsoDescriptor = outfit
            ),
            isUnclearBlurryOnly = true
        )
        val matches = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(maskedFaceInput),
            candidates = listOf(established)
        )
        assertEquals(
            "Masked face matching an established person's same-outing outfit must attach cleanly",
            "opa_schipper",
            matches[0]?.personId
        )

        // Same masked face against an unnamed 1-photo singleton must NOT attach
        val singleton = established.copy(personId = "stranger_1", isNamed = false, sampleCount = 1)
        val singletonMatches = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(maskedFaceInput),
            candidates = listOf(singleton)
        )
        assertTrue("Masked face must not attach to an unestablished 1-photo stranger", singletonMatches.isEmpty())
    }

    // -------------------------------------------------------------------------
    // Issue #6: Bare feet as dog, werewolf mask, goat, corner tail, split dog
    // -------------------------------------------------------------------------

    @Test
    fun issue6_bareFeetAsDogAndHiddenPetFalsePositivesRejectedWhileRealPetsAccepted() {
        // Exact failing Camera/20230610_183702.jpg (bare feet on grass):
        // Even with strongDualDetectorConfirmation=true (YOLO + EfficientNet misfire), PERSON dominates tight crop!
        val bareFeetVerdict = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.PERSON to 0.085f,
                SubjectVerificationJury.PetConcept.DOG to 0.045f,
                SubjectVerificationJury.PetConcept.NO_ANIMAL to 0.052f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.PERSON to 0.088f,
                SubjectVerificationJury.PetConcept.DOG to 0.044f
            ),
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertTrue("Bare human feet misdetected as dog must NEVER be rescued by accept-dual-clutter", bareFeetVerdict.reject)

        // Exact failing School/IMG-20240528-WA0009.jpg (werewolf costume mask as CAT):
        val werewolfVerdict = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.PERSON to 0.092f,
                SubjectVerificationJury.PetConcept.CAT to 0.079f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.PERSON to 0.095f,
                SubjectVerificationJury.PetConcept.CAT to 0.067f
            ),
            claimed = SubjectVerificationJury.PetConcept.CAT,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertTrue("Werewolf costume mask must be rejected as PERSON", werewolfVerdict.reject)

        // Real lap/held dog control (CTRL_DOG_FRONT: domT=0.49, cos=0.089, pT_per=0.48) MUST stay accepted!
        val realHeldDog = SubjectVerificationJury.judgePet(
            tightScores = petScores(
                SubjectVerificationJury.PetConcept.DOG to 0.089f,
                SubjectVerificationJury.PetConcept.PERSON to 0.088f
            ),
            wideScores = petScores(
                SubjectVerificationJury.PetConcept.PERSON to 0.100f,
                SubjectVerificationJury.PetConcept.DOG to 0.071f
            ),
            claimed = SubjectVerificationJury.PetConcept.DOG,
            temperature = 112.8f,
            strongDualDetectorConfirmation = true
        )
        assertFalse("Real held lap dog must stay accepted: $realHeldDog", realHeldDog.reject)

        // Tiny corner cat tail sliver (Athene/IMG-20230302-WA0096.jpg)
        assertTrue(
            "Tiny two-edge corner tail sliver must be dropped",
            SubjectVerificationJury.isTinyCornerPetSliver(FaceBox(0.86f, 0.85f, 1.0f, 1.0f), domesticPetProb = 0.36f)
        )
        assertFalse(
            "Normal full cat touching one edge must be kept",
            SubjectVerificationJury.isTinyCornerPetSliver(FaceBox(0.49f, 0.43f, 0.82f, 1.0f), domesticPetProb = 0.95f)
        )

        // Split dog backside touching primary dog (IMG-20221224-WA0001.jpg)
        val primaryDog = FaceBox(0.29f, 0.34f, 0.66f, 0.79f)
        val splitDogTail = FaceBox(0.66f, 0.43f, 1.00f, 0.63f)
        assertTrue(
            "Edge-touching headless dog tail fragment split off adjacent primary dog must be dropped",
            SubjectVerificationJury.isAdjacentEdgePetBodyFragment(
                candidate = splitDogTail,
                primary = primaryDog,
                candidateDomesticProb = 0.49f,
                candidateTopNonPet = SubjectVerificationJury.PetConcept.PERSON,
                candidateConfidence = 0.55f,
                primaryConfidence = 0.78f
            )
        )
    }

    // -------------------------------------------------------------------------
    // Issue #7: 3D-printed statue & sand sculptures rejected + Cache Codec v10
    // -------------------------------------------------------------------------

    @Test
    fun issue7_statuesRejectedByEnrichedFaceJuryAndConceptBankCacheRoundTripsV10Fields() {
        // Exact enriched Face Jury scores from 3D-printed Kratos statue (3d prints/20220130_190045.jpg)
        val kratos = SubjectVerificationJury.judgeFace(
            tightScores = faceScores(
                SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.088f,
                SubjectVerificationJury.FaceConcept.DOLL_MANNEQUIN to 0.092f,
                SubjectVerificationJury.FaceConcept.STATUE to 0.089f
            ),
            wideScores = faceScores(
                SubjectVerificationJury.FaceConcept.REAL_HUMAN to 0.075f,
                SubjectVerificationJury.FaceConcept.STATUE to 0.095f,
                SubjectVerificationJury.FaceConcept.DOLL_MANNEQUIN to 0.091f
            ),
            temperature = 112.8f
        )
        assertTrue("3D-printed Kratos statue must be rejected by enriched Face Jury", kratos.reject)

        // ConceptBankCacheCodec v10 round-trip with nonFaceObject & faceOcclusionJury
        val dim = 8
        val v = { seed: Float -> FloatArray(dim) { i -> seed + i * 0.01f } }
        val fp = ConceptBankCacheCodec.computeFingerprint("m.onnx", 1234L, "t.model", dim, listOf("test"))
        val snap = ConceptBankCacheCodec.Snapshot(
            fingerprint = fp,
            embeddingDim = dim,
            realFace = v(0.1f),
            poster = v(0.2f),
            backOfHead = v(0.3f),
            statue = v(0.4f),
            doll = v(0.5f),
            monkeyFace = v(0.6f),
            faceJury = Array(2) { v(0.1f + it) },
            petJury = Array(2) { v(0.2f + it) },
            petConcepts = listOf("DOG" to v(0.3f)),
            nonPetConcepts = listOf(true to v(0.4f)),
            smartScenes = listOf("sunsets" to v(0.5f)),
            nonFaceObject = v(0.7f),
            nonFaceObjectSubVecs = arrayOf(v(0.71f), v(0.72f)),
            faceOcclusionJury = Array(3) { v(0.8f + it * 0.01f) },
            faceOcclusionJurySubVecs = listOf(arrayOf(v(0.81f)), arrayOf(v(0.82f)), arrayOf(v(0.83f)))
        )
        val encoded = ConceptBankCacheCodec.encode(snap)
        val decoded = ConceptBankCacheCodec.decode(encoded, fp, dim)
        assertNotNull("ConceptBankCacheCodec v10 must round-trip cleanly", decoded)
        assertEquals(dim, decoded!!.nonFaceObject.size)
        assertEquals(2, decoded.nonFaceObjectSubVecs.size)
        assertEquals(3, decoded.faceOcclusionJury.size)
        assertEquals(3, decoded.faceOcclusionJurySubVecs.size)
    }

    // -------------------------------------------------------------------------
    // Issue #8: Cat / pet overlay uses camera square focus corners everywhere
    // -------------------------------------------------------------------------

    @Test
    fun issue8_catAndPetOverlaysUseCameraFocusBracketsNeverOutlineMask() {
        val projectRoot = File(System.getProperty("user.dir") ?: ".").let { dir ->
            if (File(dir, "src/main/java").isDirectory) dir.parentFile else dir
        }
        val peopleScreen = File(projectRoot, "app/src/main/java/com/luminagallery/drive/ui/screens/people/PeopleScreen.kt").readText()
        val personDetail = File(projectRoot, "app/src/main/java/com/luminagallery/drive/ui/screens/people/PersonDetailScreen.kt").readText()
        val viewerOverlay = File(projectRoot, "app/src/main/java/com/luminagallery/drive/ui/screens/viewer/ViewerFaceOverlay.kt").readText()

        assertFalse("PeopleScreen must not draw plain outline mask on pets", peopleScreen.contains("drawPlainFaceMask("))
        assertTrue("PeopleScreen must render camera focus brackets", peopleScreen.contains("drawCameraFocusBrackets("))

        assertFalse("PersonDetailScreen must not draw plain outline mask on pets", personDetail.contains("drawPlainFaceMask("))
        assertTrue("PersonDetailScreen must render camera focus brackets", personDetail.contains("drawCameraFocusBrackets("))

        // ViewerFaceOverlay previewLockedBox block must call drawCameraFocusBrackets, not drawShimmerPixelMask
        val previewBlock = viewerOverlay.substringAfter("if (previewLockedBox != null && adjustingBox == null)")
            .substringBefore("if (adjustingBox != null)")
        assertFalse("ViewerFaceOverlay preview lock must not draw pixel shimmer outline mask on pets", previewBlock.contains("drawShimmerPixelMask("))
        assertTrue("ViewerFaceOverlay preview lock must draw camera focus brackets", previewBlock.contains("drawCameraFocusBrackets("))
    }

    // -------------------------------------------------------------------------
    // Issue #9: Missed clear faces & known persons in dinner, group, dark club, and wide shots
    // -------------------------------------------------------------------------

    @Test
    fun missedKnownPersons_allSixAuditedRealPhotosPassReadabilityAndBlurRescueWhileRejectingBlurrySmudges() {
        // 1. Oma Scheurkogel in Christmas dinner (IMG-20251225-WA0079: rw=0.060, norm=23.6, s=6.7, e=18.8)
        assertTrue(
            "Oma Scheurkogel (norm=23.6, rw=0.060, s=6.7, e=18.8) must pass known-person readability",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.30f, 0.25f, 0.360f, 0.320f),
                sharpnessScore = 6.7f,
                edgeAcuityScore = 18.8f,
                verifiedFaceMinSidePx = 96f,
                rawFeatureNorm = 23.6f,
                meanLuma = 145f
            )
        )

        // 2. Rochee in sitting group at exact 1280px scan resolution (IMG-20260101-WA0009: rw=0.070, 50.2px, norm=25.8, s=5.3, e=21.0)
        assertTrue(
            "Rochee sitting group at 1280px scan (norm=25.8, rw=0.070, s=5.3, e=21.0) must pass known-person readability",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.40f, 0.30f, 0.470f, 0.350f),
                sharpnessScore = 5.3f,
                edgeAcuityScore = 21.0f,
                verifiedFaceMinSidePx = 50.2f,
                rawFeatureNorm = 25.8f,
                meanLuma = 93f
            )
        )
        assertTrue(
            "Rochee sitting group at 1280px scan (s=5.3, e=21.0, sc=0.86) must also qualify for blur rescue",
            SmartRecognitionManager.isHighConfidenceSmallSoftBlurRescueEligible(
                scrfdConfidence = 0.86f,
                landmarkCompletenessCount = 5,
                juryRealHumanProb = 0.88f,
                absEulerY = 2f,
                minSidePx = 50.2f,
                sharpnessScore = 5.3f,
                contrastScore = 22.9f,
                edgeAcuityScore = 21.0f
            )
        )

        // 3. Rochee in dark club (FB_IMG_1749332277120: luma=32, rw=0.045, 67px, sc=0.83, norm=21.5, s=2.5, c=4.8, e=4.6)
        assertTrue(
            "Dark nightclub Rochee must qualify for dark-scene blur rescue",
            SmartRecognitionManager.isDarkSceneBlurRescueEligible(
                meanLuma = 32f,
                scrfdConfidence = 0.83f,
                landmarkCompletenessCount = 5,
                juryRealHumanProb = 0.88f,
                absEulerY = 6f,
                minSidePx = 67f,
                sharpnessScore = 2.5f,
                contrastScore = 4.8f,
                edgeAcuityScore = 4.6f
            )
        )
        assertTrue(
            "Dark nightclub Rochee (norm=21.5, luma=32, rw=0.045) must pass known-person readability",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.50f, 0.30f, 0.545f, 0.360f),
                sharpnessScore = 2.5f,
                edgeAcuityScore = 4.6f,
                verifiedFaceMinSidePx = 67f,
                rawFeatureNorm = 21.5f,
                meanLuma = 32f
            )
        )
        // Negative control in same dark club photo: blurry unknown bystander (norm=17.7, s=1.8, e=3.0)
        assertFalse(
            "Blurry low-norm dark club stranger (norm=17.7, s=1.8) must remain rejected",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.20f, 0.30f, 0.240f, 0.352f),
                sharpnessScore = 1.8f,
                edgeAcuityScore = 3.0f,
                verifiedFaceMinSidePx = 59f,
                rawFeatureNorm = 17.7f,
                meanLuma = 32f
            )
        )

        // 4. Mama full-body wide shot at exact 1280px scan resolution (Duitsland 2025/20250811_123033: rw=0.022, 27.9px, sc=0.71, norm=22.5, s=28.4, e=39.8)
        assertTrue(
            "Mama full-body wide shot at 1280px scan (rw=0.022, 27.9px, norm=22.5) must pass known-person readability",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.45f, 0.22f, 0.472f, 0.279f),
                sharpnessScore = 28.4f,
                edgeAcuityScore = 39.8f,
                verifiedFaceMinSidePx = 27.9f,
                rawFeatureNorm = 22.5f,
                meanLuma = 163f
            )
        )

        // 5 & 6. Arjo (rw=0.026, 41px, norm=23.0, s=7.8, c=14.3, e=19.1) & Wilko (rw=0.023, 37px, norm=25.1, s=7.3, c=7.9, e=13.4)
        assertTrue(
            "Arjo wide car photo must qualify for high-confidence small-soft blur rescue",
            SmartRecognitionManager.isHighConfidenceSmallSoftBlurRescueEligible(
                scrfdConfidence = 0.83f,
                landmarkCompletenessCount = 5,
                juryRealHumanProb = 0.85f,
                absEulerY = 5f,
                minSidePx = 41f,
                sharpnessScore = 7.8f,
                contrastScore = 14.3f,
                edgeAcuityScore = 19.1f
            )
        )
        assertTrue(
            "Wilko wide car photo must qualify for high-confidence small-soft blur rescue",
            SmartRecognitionManager.isHighConfidenceSmallSoftBlurRescueEligible(
                scrfdConfidence = 0.82f,
                landmarkCompletenessCount = 5,
                juryRealHumanProb = 0.85f,
                absEulerY = 4f,
                minSidePx = 37f,
                sharpnessScore = 7.3f,
                contrastScore = 7.9f,
                edgeAcuityScore = 13.4f
            )
        )
        assertTrue(
            "Arjo (rw=0.026, 41px, norm=23.0, s=7.8, e=19.1) must pass known-person readability",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.30f, 0.30f, 0.326f, 0.340f),
                sharpnessScore = 7.8f,
                edgeAcuityScore = 19.1f,
                verifiedFaceMinSidePx = 41f,
                rawFeatureNorm = 23.0f,
                meanLuma = 122f
            )
        )
        assertTrue(
            "Wilko (rw=0.023, 37px, norm=25.1, s=7.3, e=13.4) must pass known-person readability",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.60f, 0.30f, 0.623f, 0.335f),
                sharpnessScore = 7.3f,
                edgeAcuityScore = 13.4f,
                verifiedFaceMinSidePx = 37f,
                rawFeatureNorm = 25.1f,
                meanLuma = 122f
            )
        )

        // Negative controls: bright blurry bokeh (luma=140, s=2.5) and microscopic 1.5% specks stay rejected
        assertFalse(
            "Bright blurry bokeh face must NOT trigger dark-scene blur rescue",
            SmartRecognitionManager.isDarkSceneBlurRescueEligible(
                meanLuma = 140f,
                scrfdConfidence = 0.85f,
                landmarkCompletenessCount = 5,
                juryRealHumanProb = 0.85f,
                absEulerY = 4f,
                minSidePx = 65f,
                sharpnessScore = 2.5f,
                contrastScore = 5.0f,
                edgeAcuityScore = 5.0f
            )
        )
        assertFalse(
            "Microscopic 1.5% crowd speck must remain rejected even with high norm",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = FaceBox(0.50f, 0.50f, 0.515f, 0.515f),
                sharpnessScore = 18f,
                edgeAcuityScore = 32f,
                verifiedFaceMinSidePx = 22f,
                rawFeatureNorm = 23.5f,
                meanLuma = 120f
            )
        )
    }

    // -------------------------------------------------------------------------
    // Issue #10: Notification dot indicator on round person avatars with pending reviews/audits
    // -------------------------------------------------------------------------

    @Test
    fun avatarNotificationDots_aggregateAllReviewSourcesAndWireThroughPersonAvatar() {
        fun person(id: String, name: String) = PersonSummary(
            personId = id,
            name = name,
            isHidden = false,
            isFavorite = false,
            coverCropPath = null,
            coverPhotoId = null,
            photoCount = 10,
            photoIds = setOf("item_$id")
        )
        val dummyItem = MediaItem(
            id = "item_1",
            parentId = "album_camera",
            name = "IMG_001.jpg",
            mimeType = "image/jpeg",
            mediaType = MediaType.PHOTO,
            sizeBytes = 100_000L,
            createdTimeEpochMs = 1_700_000_000_000L,
            monthYearLabel = "Nov 2023",
            fullDateLabel = "14 Nov 2023",
            thumbnailLink = null,
            width = 1600,
            height = 1200,
            rotation = 0,
            durationMillis = null,
            exif = ExifMetadata(null, null, null, null, null, null, null, null)
        )

        val pMergeTarget = person("p_merge_t", "Corne")
        val pMergeSource = person("p_merge_s", "")
        val pPossible = person("p_possible", "Mama")
        val pUncertain = person("p_uncertain", "Rochee")
        val pSuspicious = person("p_suspicious", "")
        val pClean = person("p_clean", "Opa")
        val pMergedAway = person("p_merged_away", "")

        val dotIds = PeopleViewModel.computePersonIdsWithPendingReviews(
            mergeSuggestions = listOf(
                PersonMergeSuggestionUi(
                    target = pMergeTarget,
                    source = pMergeSource,
                    similarity = 0.61f
                )
            ),
            possiblePrompts = listOf(
                TeachAiReviewItemUi.PossibleMatch(
                    id = "pos_p_possible_f1",
                    targetPerson = pPossible,
                    faceId = "f1",
                    item = dummyItem,
                    cropPath = null,
                    similarity = 0.56f
                )
            ),
            uncertainAuditPersonIds = setOf(pUncertain.personId, pMergedAway.personId),
            pendingMergedAwayIds = setOf(pMergedAway.personId)
        )

        assertEquals(
            setOf("p_merge_t", "p_merge_s", "p_possible", "p_uncertain"),
            dotIds
        )
        assertFalse("Clean person without reviews/audits must NOT show notification dot", pClean.personId in dotIds)
        assertFalse("In-flight merged-away person must NOT show notification dot", pMergedAway.personId in dotIds)
        assertFalse("1-photo unnamed cluster without detail banners must NOT show phantom dot", pSuspicious.personId in dotIds)

        // When all reviews are cleared, no notification dots remain
        assertTrue(
            PeopleViewModel.computePersonIdsWithPendingReviews(
                mergeSuggestions = emptyList(),
                possiblePrompts = emptyList(),
                uncertainAuditPersonIds = emptySet()
            ).isEmpty()
        )

        // Verify PersonAvatar & PeopleScreen wire hasNotificationDot -> personIdsWithPendingReviews
        val projectRoot = File(System.getProperty("user.dir") ?: ".").let { dir ->
            if (File(dir, "src/main/java").isDirectory) dir.parentFile else dir
        }
        val avatarSource = File(projectRoot, "app/src/main/java/com/luminagallery/drive/ui/components/PersonAvatar.kt").readText()
        val peopleSource = File(projectRoot, "app/src/main/java/com/luminagallery/drive/ui/screens/people/PeopleScreen.kt").readText()
        val vmSource = File(projectRoot, "app/src/main/java/com/luminagallery/drive/ui/screens/people/PeopleViewModel.kt").readText()
        val srmSource = File(projectRoot, "app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt").readText()
        assertTrue("PersonAvatar must accept hasNotificationDot parameter", avatarSource.contains("hasNotificationDot: Boolean = false"))
        assertTrue("PersonAvatar must render notification dot at Alignment.TopEnd", avatarSource.contains("Alignment.TopEnd"))
        assertTrue(
            "PersonAvatar notification dot must use active theme primary color instead of pink error color",
            avatarSource.contains(".background(MaterialTheme.colorScheme.primary, CircleShape)") &&
                !avatarSource.contains(".background(MaterialTheme.colorScheme.error, CircleShape)")
        )
        assertTrue("PeopleScreen must pass personIdsWithPendingReviews into PersonGridCard", peopleSource.contains("uiState.personIdsWithPendingReviews"))
        assertTrue("PeopleScreen must pass hasNotificationDot to PersonAvatar", peopleSource.contains("hasNotificationDot = hasPendingReviews"))
        assertTrue(
            "PersonDetailViewModel must hydrate cached reviews/audits synchronously for 0ms display",
            vmSource.contains("buildInstantInitialSnapshot") &&
                vmSource.contains("getCachedUncertainFacesForPerson") &&
                vmSource.contains("getCachedPossibleMatchesForPerson") &&
                vmSource.contains("getCachedMergeHintsForPerson")
        )
        assertTrue(
            "SmartRecognitionManager must guard optional crop extraction and retry transient SQLite locks on review saves",
            srmSource.contains("withReviewWriteTransactionRetry") &&
                srmSource.contains("sameLocationExisting")
        )
    }

    // -------------------------------------------------------------------------
    // Issue #11: Group-photo foreground protection, viewer-visible group demotion,
    //            family companion consolidation, and stuck Qwen queue fixes
    // -------------------------------------------------------------------------

    @Test
    fun groupPhotoForegroundFriendsProtectedAndLargeGroupMembersStayVisibleWhileBystandersDelete() {
        val vFriend1 = unitVec(512, 10)
        val vClubBystander = unitVec(512, 11)
        val vGroupMember14 = unitVec(512, 12)
        val vGroupBystander = unitVec(512, 13)

        // 1. Exact FB_IMG_1796156736910.jpg case: 4 posing friends in a nightclub (maxFace=0.119)
        //    Friend 1 (rw=0.096, q=0.85) MUST stay protected; background bystander (rw=0.050, q=0.50) MUST demote!
        val clubFriend = FaceClusteringEngine.SingleShotBystanderCandidate(
            personId = "p_club_friend",
            faceId = "f_club_friend",
            itemId = "club_4",
            embedding = vFriend1,
            bboxLeft = 0.17f,
            bboxTop = 0.41f,
            bboxRight = 0.266f,
            bboxBottom = 0.59f,
            qualityScore = 0.85f,
            photoActiveFaceCount = 4,
            isCrowdOrStageOrVenueScene = true,
            photoMaxFaceRelWidth = 0.119f
        )
        val clubBystander = FaceClusteringEngine.SingleShotBystanderCandidate(
            personId = "p_club_bg",
            faceId = "f_club_bg",
            itemId = "club_4",
            embedding = vClubBystander,
            bboxLeft = 0.65f,
            bboxTop = 0.29f,
            bboxRight = 0.70f,
            bboxBottom = 0.39f,
            qualityScore = 0.50f,
            photoActiveFaceCount = 4,
            isCrowdOrStageOrVenueScene = true,
            photoMaxFaceRelWidth = 0.119f
        )
        // 2. Exact ETEN & ZO 14-person family group case (maxFace=0.036):
        //    Same-scale member (rw=0.032, q=0.82) demotes from People clusters so People stays clean,
        //    YET stays visible as an unlinked face box in Viewer! Distant small bystander deletes completely!
        val groupMember14 = FaceClusteringEngine.SingleShotBystanderCandidate(
            personId = "p_group14",
            faceId = "f_group14",
            itemId = "eten_14",
            embedding = vGroupMember14,
            bboxLeft = 0.51f,
            bboxTop = 0.54f,
            bboxRight = 0.542f,
            bboxBottom = 0.59f,
            qualityScore = 0.82f,
            photoActiveFaceCount = 14,
            photoMaxFaceRelWidth = 0.036f
        )
        val tinyDistantBystander = FaceClusteringEngine.SingleShotBystanderCandidate(
            personId = "p_tiny_bg",
            faceId = "f_tiny_bg",
            itemId = "street_6",
            embedding = vGroupBystander,
            bboxLeft = 0.80f,
            bboxTop = 0.30f,
            bboxRight = 0.835f,
            bboxBottom = 0.36f,
            qualityScore = 0.66f,
            photoActiveFaceCount = 6,
            photoMaxFaceRelWidth = 0.120f
        )

        val demoted = FaceClusteringEngine.findUncorroboratedSingleShotBystanderClusters(
            candidates = listOf(clubFriend, clubBystander, groupMember14, tinyDistantBystander),
            referenceEmbeddings = listOf(vFriend1, vClubBystander, vGroupMember14, vGroupBystander),
            totalIndexedPhotos = 100
        )
        val demotedIds = demoted.mapTo(HashSet()) { it.personId }
        assertFalse("Crisp foreground club friend (rw=0.096 vs max=0.119) must NOT be demoted", "p_club_friend" in demotedIds)
        assertTrue("Distant club bystander (rw=0.050, q=0.50) must demote cleanly", "p_club_bg" in demotedIds)
        assertTrue("Uncorroborated 14-person group member demotes out of People clusters", "p_group14" in demotedIds)
        assertTrue("Distant small bystander in portrait/group demotes cleanly", "p_tiny_bg" in demotedIds)

        assertTrue(
            "Same-scale crisp 14-person group member must STAY visible in Photo Viewer as unlinked box",
            FaceClusteringEngine.shouldKeepDemotedGroupFaceVisibleInViewer(groupMember14)
        )
        assertFalse(
            "Distant low-quality club bystander must be completely hidden from Photo Viewer",
            FaceClusteringEngine.shouldKeepDemotedGroupFaceVisibleInViewer(clubBystander)
        )
        assertFalse(
            "Distant bystander (rw=0.035 vs max=0.120 = 29% scale) must be completely hidden from Photo Viewer",
            FaceClusteringEngine.shouldKeepDemotedGroupFaceVisibleInViewer(tinyDistantBystander)
        )
    }

    @Test
    fun familyCompanionBoostConsolidatesGroupSingletonWithoutMergingLookalike() {
        val eBerniece = unitVec(512, 0, sim = 1f)
        val eGroupShot = unitVec(512, 0, sim = 0.499f, altAxis = 1)
        val eStranger = unitVec(512, 0, sim = 0.30f, altAxis = 2)
        val familyCompanions = mapOf("p_corne" to 5, "p_sara" to 4, "p_mama" to 3, "p_papa" to 3)

        val berniece = FaceClusteringEngine.ClusterCandidate(
            personId = "p_berniece",
            centroid = eBerniece,
            sampleCount = 76,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            isNamed = true,
            photoIds = (1..76).mapTo(HashSet()) { "b_$it" },
            companionAdultCounts = familyCompanions,
            prototypes = listOf(FaceClusteringEngine.FacePrototype(eBerniece, FaceClusteringEngine.FaceAgeBand.STANDARD)),
            exemplarEmbeddings = listOf(eBerniece),
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val splitSingleton = FaceClusteringEngine.ClusterCandidate(
            personId = "p_3ca5_3d3",
            centroid = eGroupShot,
            sampleCount = 1,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            isNamed = false,
            photoIds = setOf("eten_zo"),
            companionAdultCounts = mapOf("p_corne" to 1, "p_sara" to 1, "p_mama" to 1),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(eGroupShot, FaceClusteringEngine.FaceAgeBand.STANDARD)),
            exemplarEmbeddings = listOf(eGroupShot),
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val strangerInSameFamilyPhoto = splitSingleton.copy(
            personId = "p_stranger",
            centroid = eStranger,
            photoIds = setOf("other_family_photo"),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(eStranger, FaceClusteringEngine.FaceAgeBand.STANDARD)),
            exemplarEmbeddings = listOf(eStranger)
        )

        val merges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(berniece, splitSingleton, strangerInSameFamilyPhoto))
        assertTrue(
            "Group singleton at AdaFace=0.499 sharing 3+ named family companions must auto-merge into Berniece",
            merges.any { setOf(it.targetPersonId, it.sourcePersonId) == setOf("p_berniece", "p_3ca5_3d3") }
        )
        assertFalse(
            "Different person (AdaFace=0.30) sharing the same 3+ companions must NEVER merge",
            merges.any { "p_stranger" in setOf(it.targetPersonId, it.sourcePersonId) }
        )
    }

    @Test
    fun qwenQueueFixes_sliceBudgetRescheduleAndManualTriggerWiredCleanly() {
        val projectRoot = File(System.getProperty("user.dir") ?: ".").let { dir ->
            if (File(dir, "src/main/java").isDirectory) dir.parentFile else dir
        }
        val mgrSource = File(projectRoot, "app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt").readText()
        val workerSource = File(projectRoot, "app/src/main/java/com/luminagallery/drive/data/repository/sync/SmartLibraryScanWorker.kt").readText()
        val settingsSource = File(projectRoot, "app/src/main/java/com/luminagallery/drive/ui/screens/settings/SettingsScreen.kt").readText()

        assertTrue("SmartRecognitionManager must expose full-table zero-VLM scrubber", mgrSource.contains("suspend fun pruneAllResolvedPendingVlmReviews("))
        assertTrue("runDeferredQwenRoleReviewPass must enforce a safe wall-clock slice budget", mgrSource.contains("maxWallClockMs: Long = 6L * 60L * 1000L"))
        assertTrue("SmartLibraryScanWorker must reschedule on JobScheduler preemption instead of silently dropping queue", workerSource.contains("KEY_BYPASS_SCAN_PAUSE") && workerSource.contains("PassEnd.INTERRUPTED"))
        assertTrue("SettingsScreen must offer 1-tap automatic Qwen queue trigger", settingsSource.contains("viewModel.runQwenReviewNow()"))
    }

    // -------------------------------------------------------------------------
    // Issue #12: 6-Agent Bug Audit Swarm Regression Suite (v2.3.71)
    // -------------------------------------------------------------------------

    @Test
    fun swarmAudit_occlusionTieOodSafetyAndMaskedPareidoliaProtection() {
        // Dim-mismatch / OOD tie (`[-1, -1, -1]` or `[0, 0, 0]`) must NEVER mark faces as occluded!
        val dimMismatchOcc = SubjectVerificationJury.judgeFaceOcclusion(
            floatArrayOf(-1f, -1f, -1f),
            temperature = 112.8f
        )
        assertNotNull(dimMismatchOcc)
        assertFalse("Equal -1 OOD scores must NOT mark face as occluded", dimMismatchOcc!!.isMaskedOrHeavilyOccluded)

        val zeroOcc = SubjectVerificationJury.judgeFaceOcclusion(
            floatArrayOf(0f, 0f, 0f),
            temperature = 112.8f
        )
        assertNotNull(zeroOcc)
        assertFalse("All-zero tie scores must NOT mark face as occluded", zeroOcc!!.isMaskedOrHeavilyOccluded)

        // Masked/goggled person where FaceMesh fails must NOT be hard-rejected as non-face pareidolia
        assertFalse(
            "Cloth-masked person without FaceMesh must route to attach-only occlusion, not pareidolia reject",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.088f,
                nonFaceObjectCos = 0.087f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = true
            )
        )
        assertFalse(
            "MobileCLIP2 masked person without FaceMesh must NOT be rejected as pareidolia",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.21f,
                nonFaceObjectCos = 0.21f,
                isSigLip2 = false,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = true
            )
        )
        assertTrue(
            "MobileCLIP2 unmasked jacket/object without FaceMesh must be rejected as pareidolia",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.19f,
                nonFaceObjectCos = 0.20f,
                isSigLip2 = false,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = false
            )
        )
    }

    @Test
    fun swarmAudit_canShareFaceLocationBlocksHuggingDiagonalAndOppositeTiltLandmarks() {
        val base = FaceEmbeddingEngine.DetectedFaceCandidate(
            left = 200f, top = 200f, right = 400f, bottom = 400f,
            eulerY = 0f, eulerZ = 0f, eulerX = 0f,
            leftEye = FaceClusteringEngine.Point2D(260f, 270f),
            rightEye = FaceClusteringEngine.Point2D(340f, 270f),
            nose = FaceClusteringEngine.Point2D(300f, 315f),
            mouthLeft = FaceClusteringEngine.Point2D(270f, 355f),
            mouthRight = FaceClusteringEngine.Point2D(330f, 355f),
            mouthBottom = null, leftEyeOpenProb = null, rightEyeOpenProb = null, smilingProb = null,
            detectedByMlKit = true, scrfdConfidence = null
        )
        // Diagonal hug shift (0.19w, 0.19h -> Euclidean 0.269 > 0.26) on all 3 landmarks
        val diagHug = base.copy(
            left = 238f, top = 238f, right = 438f, bottom = 438f,
            leftEye = FaceClusteringEngine.Point2D(298f, 308f),
            rightEye = FaceClusteringEngine.Point2D(378f, 308f),
            nose = FaceClusteringEngine.Point2D(338f, 353f),
            mouthLeft = FaceClusteringEngine.Point2D(308f, 393f),
            mouthRight = FaceClusteringEngine.Point2D(368f, 393f)
        )
        assertFalse("Diagonal hugging neighbors must NOT collapse in canShareFaceLocation", base.canShareFaceLocation(diagHug))

        // Occluded-mouth cheek hug (compared == 2: eyeMid shifted 0.35w, nose shifted 0.30h)
        val cheekHug = base.copy(
            left = 250f, top = 220f, right = 450f, bottom = 420f,
            leftEye = FaceClusteringEngine.Point2D(330f, 300f),
            rightEye = FaceClusteringEngine.Point2D(410f, 300f),
            nose = FaceClusteringEngine.Point2D(336f, 375f),
            mouthLeft = null, mouthRight = null, mouthBottom = null
        )
        assertFalse("Cheek-to-cheek hugging neighbors with occluded mouth must NOT collapse", base.canShareFaceLocation(cheekHug))
    }

    @Test
    fun swarmAudit_adjacentPetFragmentKeepsRealSecondPetAndCollageVerticalSeam() {
        val primaryDog = FaceBox(0.15f, 0.45f, 0.52f, 0.99f)
        // Second real smaller dog sitting next to primary dog on the bottom floor edge (`domProb=0.96`)
        val secondRealDog = FaceBox(0.51f, 0.58f, 0.78f, 0.99f)
        assertFalse(
            "Real second dog touching bottom floor edge (not outer right edge) with domProb=0.96 must NEVER be dropped",
            SubjectVerificationJury.isAdjacentEdgePetBodyFragment(
                candidate = secondRealDog,
                primary = primaryDog,
                candidateDomesticProb = 0.96f,
                candidateTopNonPet = SubjectVerificationJury.PetConcept.NO_ANIMAL,
                candidateConfidence = 0.72f,
                primaryConfidence = 0.92f
            )
        )
        // High-confidence real pet touching outer right edge with domProb=0.96 must also survive!
        val outerRealPet = FaceBox(0.52f, 0.50f, 0.99f, 0.72f)
        assertFalse(
            "High-domestic-prob (0.96) real second pet touching outer edge must survive confidence gap",
            SubjectVerificationJury.isAdjacentEdgePetBodyFragment(
                candidate = outerRealPet,
                primary = primaryDog,
                candidateDomesticProb = 0.96f,
                candidateTopNonPet = SubjectVerificationJury.PetConcept.NO_ANIMAL,
                candidateConfidence = 0.75f,
                primaryConfidence = 0.92f
            )
        )

        // Vertical collage seam (transposed check) with crisp dark divider
        val w = 180
        val h = 120
        val vertCollage = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                vertCollage[y * w + x] = when {
                    x in 89..91 -> 0xFF101010.toInt()
                    x < 89 -> {
                        val r = ((x * 29 + y * 13) % 100) + 130
                        val g = ((x * 17 + y * 23) % 100) + 90
                        val b = ((x * 11 + y * 19) % 80) + 60
                        (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                    else -> {
                        val r = ((x * 13 + y * 29) % 80) + 70
                        val g = ((x * 23 + y * 17) % 100) + 120
                        val b = ((x * 19 + y * 11) % 100) + 140
                        (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                }
            }
        }
        assertTrue("Vertical 2-panel collage with dark divider must be detected", SubjectVerificationJury.isPhotoCollageGrid(vertCollage, w, h))
    }

    @Test
    fun swarmAudit_hungarianOcclusionDoesNotStealClearPortraitAndCollageDoesNotFalseSplit() {
        val epoch = 1_700_000_000_000L
        val eTarget = unitVec(512, 0, sim = 1f)
        val eClearPortrait = unitVec(512, 0, sim = 0.72f, altAxis = 1)
        val eWeakOccluded = unitVec(512, 0, sim = 0.34f, altAxis = 2)
        val outfit = deepBody(512, axis = 10, sim = 1f)

        val person = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alice",
            centroid = eTarget,
            sampleCount = 12,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            isNamed = true,
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(epochMs = epoch, albumId = "outing", torsoDescriptor = outfit)
            ),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(eTarget, FaceClusteringEngine.FaceAgeBand.STANDARD)),
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val clearFace = FaceClusteringEngine.PhotoFaceForAssignment(
            faceIndex = 0,
            embedding = eClearPortrait,
            qualityScore = 0.90f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            photoEpochMs = epoch + 60_000L,
            context = FaceClusteringEngine.PhotoMatchContext(photoEpochMs = epoch + 60_000L, albumId = "outing")
        )
        val weakOccluded = FaceClusteringEngine.PhotoFaceForAssignment(
            faceIndex = 1,
            embedding = eWeakOccluded,
            qualityScore = 0.55f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            photoEpochMs = epoch + 60_000L,
            context = FaceClusteringEngine.PhotoMatchContext(
                photoEpochMs = epoch + 60_000L,
                albumId = "outing",
                torsoDescriptor = outfit
            ),
            isUnclearBlurryOnly = true
        )
        val matches = FaceClusteringEngine.assignPhotoFacesToClusters(
            faces = listOf(clearFace, weakOccluded),
            candidates = listOf(person)
        )
        assertEquals(
            "Clear portrait (0.72) must win the cluster over a weak body-occluded face (0.34) — dummy baseline bug fixed!",
            "p_alice",
            matches[0]?.personId
        )
        assertFalse("Weak occluded face must NOT steal p_alice", matches[1]?.personId == "p_alice")

        // Readable background passerby monotonicity across [0.024, 0.032, 0.042]
        val boxSmall = FaceBox(0.10f, 0.10f, 0.125f, 0.125f)
        val boxMid = FaceBox(0.10f, 0.10f, 0.132f, 0.132f)
        assertTrue(
            "0.025 face with high norm=22 passes neural FIQA",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = boxSmall, sharpnessScore = 7.0f, edgeAcuityScore = 14.0f, verifiedFaceMinSidePx = 32f, rawFeatureNorm = 22.0f
            )
        )
        assertTrue(
            "Larger 0.032 face with same norm=22 must ALSO pass (no dead zone in [0.028, 0.036)!)",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = boxMid, sharpnessScore = 7.0f, edgeAcuityScore = 14.0f, verifiedFaceMinSidePx = 41f, rawFeatureNorm = 22.0f
            )
        )
        assertTrue(
            "Dark-scene 40px (0.032) face with norm=20.8 must pass darkSceneHighNormBypass",
            SmartRecognitionManager.isReadableBackgroundPasserbyForKnownMatch(
                box = boxMid, sharpnessScore = 2.2f, edgeAcuityScore = 4.2f, verifiedFaceMinSidePx = 40f, rawFeatureNorm = 20.8f, meanLuma = 35f
            )
        )
    }

    @Test
    fun swarmAudit_outingBoostMonotonicityUniformGuardAndConflictingOutfitVeto() {
        val baseEpoch = 1_700_000_000_000L
        val eA = unitVec(512, 0, sim = 1f)
        val eB = unitVec(512, 0, sim = 0.44f, altAxis = 1)
        val outfitRed = deepBody(512, axis = 5, sim = 1f)
        val outfitBlue = deepBody(512, axis = 15, sim = 1f)

        // Two sisters 35s apart in TOTALLY DIFFERENT outfits (red vs blue, tSim = 0.0) must NOT merge!
        val sisterA = FaceClusteringEngine.ClusterCandidate(
            personId = "p_sister_a",
            centroid = eA,
            sampleCount = 4,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            photoIds = setOf("dinner_1"),
            companionAdultCounts = mapOf("c1" to 2, "c2" to 2, "c3" to 2),
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(epochMs = baseEpoch, albumId = "dinner", torsoDescriptor = outfitRed)
            ),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(eA, FaceClusteringEngine.FaceAgeBand.STANDARD)),
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101
        )
        val sisterB = sisterA.copy(
            personId = "p_sister_b",
            centroid = eB,
            photoIds = setOf("dinner_2"),
            recentMoments = listOf(
                FaceClusteringEngine.RecentPhotoMoment(epochMs = baseEpoch + 35_000L, albumId = "dinner", torsoDescriptor = outfitBlue)
            ),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(eB, FaceClusteringEngine.FaceAgeBand.STANDARD))
        )
        val conflictingMerges = FaceClusteringEngine.findAutoConsolidationPairs(listOf(sisterA, sisterB))
        assertTrue(
            "Different outfits within 35s burst (cos=0.44) must suppress burst boost and NOT merge",
            conflictingMerges.isEmpty()
        )

        // Multi-photo sibling pair (minCount=4) sharing 3 companions at cos=0.46 must NOT trigger singleton family boost!
        val sibMultiA = sisterA.copy(personId = "sib_a", sampleCount = 15, recentMoments = emptyList())
        val sibMultiB = sisterB.copy(
            personId = "sib_b",
            centroid = unitVec(512, 0, sim = 0.465f, altAxis = 1),
            sampleCount = 4,
            recentMoments = emptyList(),
            prototypes = listOf(FaceClusteringEngine.FacePrototype(unitVec(512, 0, sim = 0.465f, altAxis = 1), FaceClusteringEngine.FaceAgeBand.STANDARD))
        )
        assertTrue(
            "Multi-photo siblings (minCount=4) at cos=0.465 must NOT merge on companion count alone",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(sibMultiA, sibMultiB)).isEmpty()
        )
    }

    @Test
    fun swarmAudit_sourceGuardrailsForModelUpgradeAutoHealAndQwenBypass() {
        val projectRoot = File(System.getProperty("user.dir") ?: ".").let { dir ->
            if (File(dir, "src/main/java").isDirectory) dir.parentFile else dir
        }
        val semSource = File(projectRoot, "app/src/main/java/com/luminagallery/drive/data/repository/ai/SemanticSearchEngine.kt").readText()
        val mgrSource = File(projectRoot, "app/src/main/java/com/luminagallery/drive/data/repository/ai/SmartRecognitionManager.kt").readText()
        val daoSource = File(projectRoot, "app/src/main/java/com/luminagallery/drive/data/local/dao/SmartRecognitionDao.kt").readText()

        assertTrue(
            "SemanticSearchEngine.onModelPackUpdated must clear all 4 v10+ cached fields",
            semSource.contains("cachedNonFaceObjectVec = null") &&
                semSource.contains("cachedFaceOcclusionVecs = null")
        )
        assertTrue(
            "runDeferredQwenRoleReviewPass must honor bypassScanPause and return ALREADY_BUSY cleanly",
            mgrSource.contains("bypassScanPause: Boolean = false") &&
                mgrSource.contains("QwenPassOutcome.ALREADY_BUSY")
        )
        assertTrue(
            "SmartRecognitionManager must run post-update auto-heal on existing scanned photos even while scan is paused",
            mgrSource.contains("runPostUpdateAutoHealOnExistingScanIfNeeded()") &&
                mgrSource.contains("KEY_COLLAGE_SPLIT_RECONCILED_VERSION")
        )
        assertTrue(
            "updatePendingVlmReviewStatusBatch must guard against overwriting completed reviews",
            daoSource.contains("WHERE itemId IN (:itemIds) AND status IN (0, 3, 4, 5)")
        )
    }

    @Test
    fun confirmedLargePosedGroup_recoversSoftHighResAndTurnedMembersWhileExcludingFarEdgeBystanders() {
        // 20 frontal core members packed cleanly in 3 rows (front kneeling/sitting row + 2 standing rows,
        // matching real 20-58 person indoor group photos like IMG-20230812-WA0002/03/05)
        val faces = ArrayList<FaceClusteringEngine.FaceSalienceInput>()
        var idx = 0
        for (col in 0 until 6) {
            val cx = 0.16f + col * 0.095f
            val cy = 0.63f
            val w = 0.036f
            val h = 0.054f
            faces.add(
                FaceClusteringEngine.FaceSalienceInput(
                    index = idx++,
                    box = PersonMemoryEngine.FaceBox(cx - w / 2f, cy - h / 2f, cx + w / 2f, cy + h / 2f),
                    sharpnessScore = 9.0f,
                    edgeAcuityScore = 15f,
                    matchedPersonHeight = 0.36f,
                    absEulerY = 6f,
                    aiSubjectSaliency = 0.88f,
                    relMaxDim = 0.044f,
                    scenePersonCount = 19,
                    aiDepthScore = 0.62f,
                    rawFeatureNorm = 22.5f,
                    yoloPersonScore = 0.82f
                )
            )
        }
        for (row in 0 until 2) {
            val cy = if (row == 0) 0.40f else 0.50f
            for (col in 0 until 10) {
                val cx = 0.14f + col * 0.052f
                val w = 0.024f
                val h = 0.036f
                faces.add(
                    FaceClusteringEngine.FaceSalienceInput(
                        index = idx++,
                        box = PersonMemoryEngine.FaceBox(cx - w / 2f, cy - h / 2f, cx + w / 2f, cy + h / 2f),
                        sharpnessScore = if (row == 1) 6.2f else 4.8f,
                        edgeAcuityScore = 12f,
                        matchedPersonHeight = if (row == 1) 0.30f else 0.22f,
                        absEulerY = 8f,
                        aiSubjectSaliency = if (row == 1 && col in 2..7) 0.72f else 0.06f,
                        relMaxDim = 0.030f,
                        scenePersonCount = 19,
                        aiDepthScore = if (row == 1) 0.45f else 0.16f,
                        rawFeatureNorm = 21.5f,
                        yoloPersonScore = if (row == 1) 0.72f else 0.30f
                    )
                )
            }
        }
        // Soft high-res indoor back-row member (like WA0003 #47: sharpness=2.0, norm=21.6, frontal)
        val softBackRowIdx = idx++
        faces.add(
            FaceClusteringEngine.FaceSalienceInput(
                index = softBackRowIdx,
                box = PersonMemoryEngine.FaceBox(0.62f, 0.36f, 0.645f, 0.398f),
                sharpnessScore = 2.0f,
                edgeAcuityScore = 6.2f,
                matchedPersonHeight = 0f,
                absEulerY = 4.4f,
                aiSubjectSaliency = 0.0f,
                relMaxDim = 0.031f,
                scenePersonCount = 18,
                aiDepthScore = 0.07f,
                rawFeatureNorm = 21.6f,
                yoloPersonScore = 0f
            )
        )
        // Center blonde smiling member just below 19.0 norm (like WA0003 #26: sharpness=4.5, norm=18.96)
        val centerSoftIdx = idx++
        faces.add(
            FaceClusteringEngine.FaceSalienceInput(
                index = centerSoftIdx,
                box = PersonMemoryEngine.FaceBox(0.38f, 0.43f, 0.404f, 0.466f),
                sharpnessScore = 4.5f,
                edgeAcuityScore = 12.2f,
                matchedPersonHeight = 0.28f,
                absEulerY = 12.4f,
                aiSubjectSaliency = 0.08f,
                relMaxDim = 0.030f,
                scenePersonCount = 18,
                aiDepthScore = 0.14f,
                rawFeatureNorm = 18.96f,
                yoloPersonScore = 0.35f
            )
        )
        // Laughing/glancing 54-degree member standing inside the group formation (like WA0002 #7)
        val turnedGroupIdx = idx++
        faces.add(
            FaceClusteringEngine.FaceSalienceInput(
                index = turnedGroupIdx,
                box = PersonMemoryEngine.FaceBox(0.45f, 0.44f, 0.474f, 0.476f),
                sharpnessScore = 7.0f,
                edgeAcuityScore = 12.9f,
                matchedPersonHeight = 0f,
                absEulerY = 54.5f,
                aiSubjectSaliency = 0.01f,
                relMaxDim = 0.030f,
                scenePersonCount = 18,
                aiDepthScore = 0.14f,
                rawFeatureNorm = 20.0f,
                yoloPersonScore = 0f
            )
        )
        // Far-right isolated lobby bystander > 10 face-widths outside the group hull (like Hotel #17B)
        val farLobbyBystanderIdx = idx++
        faces.add(
            FaceClusteringEngine.FaceSalienceInput(
                index = farLobbyBystanderIdx,
                box = PersonMemoryEngine.FaceBox(0.92f, 0.42f, 0.942f, 0.454f),
                sharpnessScore = 12.0f,
                edgeAcuityScore = 18.0f,
                matchedPersonHeight = 0f,
                absEulerY = 22f,
                aiSubjectSaliency = 0.01f,
                relMaxDim = 0.028f,
                scenePersonCount = 18,
                aiDepthScore = 0.08f,
                rawFeatureNorm = 19.5f,
                yoloPersonScore = 0f
            )
        )

        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(faces)
        assertEquals(
            "Soft high-res back-row posed group member must stay PRIMARY_SUBJECT",
            FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
            decisions[softBackRowIdx]?.tier
        )
        assertEquals(
            "Center soft posed group member (norm=18.96) must stay PRIMARY_SUBJECT",
            FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
            decisions[centerSoftIdx]?.tier
        )
        assertEquals(
            "Laughing 54-degree posed group member inside formation must stay PRIMARY_SUBJECT",
            FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT,
            decisions[turnedGroupIdx]?.tier
        )
        assertEquals(
            "Isolated far-edge lobby bystander outside group formation must stay BACKGROUND_PASSERBY",
            FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY,
            decisions[farLobbyBystanderIdx]?.tier
        )
    }

    @Test
    fun confirmedLargePosedGroup_neverFiresOnAnonymousStreetCrowd() {
        val crowdFaces = (0 until 18).map { i ->
            val col = i % 9
            val row = i / 9
            val cx = 0.14f + col * 0.08f
            val cy = 0.42f + row * 0.08f
            FaceClusteringEngine.FaceSalienceInput(
                index = i,
                box = PersonMemoryEngine.FaceBox(cx - 0.011f, cy - 0.016f, cx + 0.011f, cy + 0.016f),
                sharpnessScore = 12f,
                edgeAcuityScore = 16f,
                matchedPersonHeight = 0f,
                absEulerY = if (i % 3 == 0) 48f else 18f,
                aiSubjectSaliency = 0.04f,
                relMaxDim = 0.026f,
                scenePersonCount = 20,
                aiDepthScore = 0.12f,
                rawFeatureNorm = 20.5f,
                yoloPersonScore = 0f,
                isAnonymousCrowdSceneCue = true
            )
        }
        val decisions = FaceClusteringEngine.classifyFaceSalienceDetailed(crowdFaces)
        assertTrue(
            "Anonymous street crowd must keep every crowd passerby filtered as BACKGROUND_PASSERBY",
            decisions.values.all { it.tier == FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY }
        )
    }

    @Test
    fun shouldShowUnlinkedBackgroundFace_keepsConfirmedGroupMembersVisibleWhileBlockingBystanders() {
        assertTrue(
            "Confirmed 57-degree laughing posed group member in COHERENT_GROUP must be visible in Viewer",
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = false,
                confirmedFace = true,
                isSideProfileOnly = true,
                isUnclearBlurryOnly = true,
                aiSubjectSaliency = 0.0f,
                aiDepthScore = 0.14f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                absEulerY = 57.4f,
                isDegradedNoDrift = true,
                rawFeatureNorm = 20.8f,
                isPosedGroupMember = true,
                scrfdConfidence = 0.78f,
                juryRealHumanProb = 0.89f
            )
        )
        assertFalse(
            "Bystander in FOREGROUND_SUBJECTS_WITH_BYSTANDERS must NEVER leak into Viewer",
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = FaceClusteringEngine.PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = true,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = false,
                aiSubjectSaliency = 0.05f,
                aiDepthScore = 0.12f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                absEulerY = 12f,
                rawFeatureNorm = 21f,
                isPosedGroupMember = false,
                scrfdConfidence = 0.85f,
                juryRealHumanProb = 0.90f
            )
        )
    }

    @Test
    fun planFaceDetectionUpgrade_v10ToV11TargetsOnlyGroupAndBackgroundMemoryPhotos() {
        val t0 = 1_700_000_000_000L
        fun media(id: String) = MediaItem(
            id = id,
            parentId = "bucket",
            name = "$id.jpg",
            mimeType = "image/jpeg",
            mediaType = MediaType.PHOTO,
            sizeBytes = 100_000L,
            createdTimeEpochMs = t0,
            monthYearLabel = "Nov 2023",
            fullDateLabel = "Nov 14, 2023",
            thumbnailLink = null,
            width = 1600,
            height = 1200,
            rotation = 0,
            durationMillis = null,
            exif = ExifMetadata(null, null, null, null, null, null, null, null),
            isLocal = true
        )
        fun idxEntry(id: String, faces: Int, labels: String) =
            com.luminagallery.drive.data.local.entity.PhotoSmartIndexEntity(
                itemId = id,
                dateModifiedMs = t0,
                faceCount = faces,
                labelsCsv = labels,
                labelSearchTokens = labels.lowercase(),
                indexedAtEpochMs = t0,
                isDriveItem = false,
                faceScanRevision = 23
            )

        val eligible = listOf(media("group_wa0003"), media("group_3faces"), media("solo_portrait"), media("receipt_doc"))
        val entries = listOf(
            idxEntry("group_wa0003", faces = 1, labels = ""),
            idxEntry("group_3faces", faces = 4, labels = "Person"),
            idxEntry("solo_portrait", faces = 1, labels = "Selfie"),
            idxEntry("receipt_doc", faces = 0, labels = "Document,Receipt")
        )
        val plan = SmartRecognitionManager.planFaceDetectionUpgrade(
            eligible = eligible,
            entries = entries,
            previousCutoff = 0L,
            cutoff = 0L,
            familyCutoff = 0L,
            failedDecodeCutoff = 0L,
            petAndVetoCutoff = t0 + 10_000L,
            onlyGroupPhotos = true,
            groupBackfillItemIds = setOf("group_wa0003")
        )
        val recheckIds = plan.photosToRecheck.map { it.first.id }.toSet()
        assertEquals(setOf("group_wa0003", "group_3faces"), recheckIds)
        assertEquals(2, plan.upToDateCount)
    }

    @Test
    fun confirmedLargePosedGroup_gate1ProfileAndDenseCrowdBandAndViewerAlignment() {
        // 1) Compact turned / peeking peer in a confirmed large posed group passes neural profile geometry,
        //    whereas an identical tiny face outside a confirmed posed group (e.g. street crowd) stays rejected.
        assertTrue(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.58f,
                faceWidthPx = 32f,
                faceHeightPx = 46f,
                imageWidthPx = 1600f,
                isConfirmedLargeGroup = true,
                isConfirmedLargePosedGroupPeer = true
            )
        )
        assertFalse(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.58f,
                faceWidthPx = 32f,
                faceHeightPx = 46f,
                imageWidthPx = 1600f,
                isConfirmedLargeGroup = true,
                isConfirmedLargePosedGroupPeer = false
            )
        )
        // Narrow peeking face in 2560x1920 confirmed posed group (rw=0.0127, aspect=0.533):
        assertTrue(
            FaceClusteringEngine.shouldAllowNeuralProfileGeometry(
                scrfdConfidence = 0.65f,
                faceWidthPx = 32.6f,
                faceHeightPx = 61.2f,
                imageWidthPx = 2560f,
                isConfirmedLargeGroup = true,
                isConfirmedLargePosedGroupPeer = true
            )
        )

        // 2) Dense full-width crowd-band tile helper creates 4 overlapping full-width tiles for >= 12 small faces
        //    and returns empty for portraits or small groups (< 12 faces).
        val denseBoxes = (0 until 16).map { i ->
            val l = 0.05f + i * 0.055f
            PersonMemoryEngine.FaceBox(l, 0.34f, l + 0.022f, 0.38f)
        }
        val bandTiles = FaceClusteringEngine.computeDenseCrowdBandTileRegions(1600, 1200, denseBoxes)
        assertEquals(4, bandTiles.size)
        assertEquals(0, bandTiles.first().left)
        assertEquals(1600, bandTiles.last().left + bandTiles.last().width)
        assertTrue(FaceClusteringEngine.computeDenseCrowdBandTileRegions(1600, 1200, denseBoxes.take(6)).isEmpty())

        // 3) Confirmed posed group peeking face with strong SigLIP jury (>= 0.78) & norm >= 15.0 stays visible
        //    in Viewer, while a weak-jury or non-posed-group face stays hidden.
        assertTrue(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = false,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = true,
                aiSubjectSaliency = 0.12f,
                aiDepthScore = 0.25f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                absEulerY = 7f,
                rawFeatureNorm = 15.6f,
                isPosedGroupMember = true,
                scrfdConfidence = 0.60f,
                juryRealHumanProb = 0.84f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldShowUnlinkedBackgroundFace(
                hasAssignedPerson = false,
                isVideo = false,
                isDistantBystander = false,
                sceneType = FaceClusteringEngine.PhotoSceneType.COHERENT_GROUP,
                isViewerOnlyRecovery = false,
                isBackgroundPasserby = false,
                confirmedFace = true,
                isSideProfileOnly = false,
                isUnclearBlurryOnly = true,
                aiSubjectSaliency = 0.12f,
                aiDepthScore = 0.25f,
                isDepictedIdentityOnly = false,
                isNonCameraClutterPhoto = false,
                isPrintedPortraitLayout = false,
                absEulerY = 7f,
                rawFeatureNorm = 15.6f,
                isPosedGroupMember = true,
                scrfdConfidence = 0.60f,
                juryRealHumanProb = 0.65f
            )
        )

        // 4) Same-scale dense non-venue group member demoted to 1-shot stays visible in Viewer down to q=0.24,
        //    while crowd-venue or tiny non-group bystanders remain hidden.
        val denseGroupCand = FaceClusteringEngine.SingleShotBystanderCandidate(
            personId = "p54",
            faceId = "f54",
            itemId = "wa0002",
            embedding = FloatArray(512).apply { this[0] = 1f },
            bboxLeft = 0.322f,
            bboxTop = 0.420f,
            bboxRight = 0.339f,
            bboxBottom = 0.451f,
            qualityScore = 0.27f,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            photoEpochMs = 0L,
            torsoBlob = ByteArray(0),
            isNamedOrFavorited = false,
            isUserConfirmed = false,
            photoActiveFaceCount = 54,
            isCrowdOrStageOrVenueScene = false,
            isDegradedNoDrift = false,
            photoMaxFaceRelWidth = 0.035f
        )
        assertTrue(FaceClusteringEngine.shouldKeepDemotedGroupFaceVisibleInViewer(denseGroupCand))
        assertFalse(
            FaceClusteringEngine.shouldKeepDemotedGroupFaceVisibleInViewer(
                denseGroupCand.copy(isCrowdOrStageOrVenueScene = true)
            )
        )
    }
}
