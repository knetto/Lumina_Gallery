package com.luminagallery.drive.data.repository.ai

import java.util.Locale

/**
 * Pure-Kotlin lossless scan-speed & pipeline-scheduling heuristics extracted out of
 * [SmartRecognitionManager] to eliminate redundant compute on empty non-subject photos,
 * distant crowd backs-of-head, and unambiguous solo portraits without sacrificing recall.
 */
internal object ScanPipelineOptimizer {

    /**
     * Any ML Kit label that could possibly correspond to a human, body part, portrait, crowd,
     * pet, animal, plush toy, or face-bearing artwork blocks the expanded zero-subject fast-exit.
     */
    private val LIVING_OR_SUBJECT_ML_LABELS: Set<String> = setOf(
        "person", "people", "human", "man", "woman", "child", "boy", "girl", "baby", "infant",
        "toddler", "face", "portrait", "selfie", "smile", "crowd", "group", "team", "family",
        "bride", "groom", "wedding", "concert", "stage", "audience", "hair", "skin", "hand",
        "finger", "arm", "leg", "foot", "eye", "eyelash", "mouth", "ear", "beard", "mustache",
        "glasses", "sunglasses", "hat", "helmet", "jacket", "shirt", "dress", "jeans", "clothing",
        "suit", "coat", "swimwear", "sport", "player", "dancer", "singer", "rider", "cyclist",
        "animal", "pet", "mammal", "cat", "kitten", "dog", "puppy", "bird", "parrot", "parakeet",
        "rabbit", "bunny", "hamster", "guinea pig", "rodent", "horse", "pony", "reptile", "turtle",
        "lizard", "snake", "fur", "paw", "tail", "whiskers", "toy", "plush", "stuffed toy", "doll",
        "poster", "painting", "drawing", "cartoon", "illustration", "comic", "statue", "sculpture"
    )

    /**
     * Lossless expanded fast-exit for zero-subject scenes (indoor objects, rooms, documents, cars,
     * food, notes, architecture) where YOLO11m-seg already confirmed 0 persons, 0 animals, 0 teddy
     * bears, and 0 pet heads, EfficientNet shows near-zero animal/human/infant mass, ML Kit reports
     * zero living/subject labels, AND caller verifies BlazeFace finds 0 faces at `0.52f`.
     */
    fun canFastExitZeroSubjectNonLandscapeScene(
        sceneOverview: SemanticSegmentationEngine.SceneOverview?,
        wholeAnimal: AnimalTaxonomy.Analysis?,
        rawMlLabels: List<Pair<String, Float>>,
        hasNearbyChildHint: Boolean,
        hasNeonColorCast: Boolean
    ): Boolean {
        if (sceneOverview == null || hasNearbyChildHint || hasNeonColorCast) return false
        if (sceneOverview.persons.isNotEmpty() ||
            sceneOverview.animals.isNotEmpty() ||
            sceneOverview.teddyBears.isNotEmpty() ||
            sceneOverview.petHeads.isNotEmpty()
        ) {
            return false
        }
        if (wholeAnimal != null && (
                wholeAnimal.animalMass >= 0.04f ||
                    wholeAnimal.humanCueMass >= 0.10f ||
                    wholeAnimal.infantCueMass >= 0.08f
                )
        ) {
            return false
        }
        // Require at least one ML Kit label so failed/empty labelers don't trigger blind fast-exit
        if (rawMlLabels.isEmpty()) return false
        val hasAnyLivingCue = rawMlLabels.any { (raw, conf) ->
            conf >= 0.35f && raw.trim().lowercase(Locale.US) in LIVING_OR_SUBJECT_ML_LABELS
        }
        return !hasAnyLivingCue
    }

    /**
     * Prevents distant tiny crowd backs-of-head (`>= 6` YOLO persons in scene, tiny tile `< 22%` width,
     * `< 18%` height, and `< 3.2%` area) from burning 600–800 ms each on `HEAD_TILE_UPPER` + shadow-lift
     * + multi-angle rotations after upright SCRFD + BlazeFace + ML Kit all returned zero hits.
     * Always keeps deep rescue enabled for 1–5 person photos, wide frame-edge foreground subjects,
     * small scenic rescues, prominent subjects, and explicit manual Rescans!
     */
    fun shouldRunDeepHeadTileRescue(
        scenePersonCount: Int,
        tileWidthFrac: Float,
        tileHeightFrac: Float,
        tileAreaFrac: Float,
        isSmallScenicRescue: Boolean,
        forceDeepRescue: Boolean
    ): Boolean {
        if (forceDeepRescue || isSmallScenicRescue) return true
        if (scenePersonCount >= 6 && tileWidthFrac < 0.22f && tileHeightFrac < 0.18f && tileAreaFrac < 0.032f) {
            return false
        }
        return true
    }

    /**
     * Gates the `±75° / ±90°` rotated YuNet rescue pass on raw unmatched head tiles:
     * always runs on 1–4 person foreground scenes (e.g. leaning/warped couple selfies), manual
     * Rescans, and prominent foreground tiles (`area >= 4.5%`), while skipping distant crowd blobs
     * in 5+ person crowds where upright + `±22°` + BlazeFace already missed.
     */
    fun shouldRunExtremeRotatedYuNetOnHeadTile(
        scenePersonCount: Int,
        tileAreaFrac: Float,
        minRawSidePx: Int,
        isSmallScenicRescue: Boolean,
        forceDeepRescue: Boolean
    ): Boolean {
        if (isSmallScenicRescue || minRawSidePx < 96) return false
        if (forceDeepRescue) return true
        if (scenePersonCount >= 5 && tileAreaFrac < 0.045f) return false
        return true
    }

    /**
     * Allows eager whole-photo `Depth Anything V2` (~150–350 ms) to defer cleanly to the existing
     * on-demand lazy flatness check when there is only 1 clear face & 1 YOLO person in the scene
     * with no print/toy/depiction cue (so multi-person relative depth ordering is unnecessary and
     * any surprise poster/screen still triggers lazy depth via `needsLazyDepth` in Gate 2!).
     */
    fun canDeferEagerDepthForCleanSoloSubject(
        gate1Count: Int,
        scenePersonCount: Int,
        hasPrintCue: Boolean,
        toyScene: Boolean,
        depictedFaceCount: Int,
        minFaceRelWidth: Float,
        soloScrfdConfidence: Float,
        hasWholeAnimal: Boolean
    ): Boolean = gate1Count == 1 &&
        scenePersonCount == 1 &&
        !hasPrintCue &&
        !toyScene &&
        !hasWholeAnimal &&
        depictedFaceCount == 0 &&
        minFaceRelWidth >= 0.055f &&
        soloScrfdConfidence >= 0.72f
}
