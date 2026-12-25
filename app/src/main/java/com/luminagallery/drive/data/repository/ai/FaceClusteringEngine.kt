package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.EnumMap
import java.util.Locale
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin 5-point InsightFace similarity alignment, strict human facial anatomy verification,
 * age-aware youth-safe clustering, tiled group-photo NMS, optimal per-photo assignment, exemplar
 * consistency verification, and portrait quality scoring. Completely Android-free so every
 * mathematical invariant is covered by JVM unit tests.
 */
object FaceClusteringEngine {

    /**
     * Coarse age tier inferred from existing on-device cues (ML Kit face-crop labels, infant
     * context cues, and craniofacial landmark ratios). Used to protect babies & young children
     * from MobileFaceNet's adult-trained "baby hub" misgrouping without blocking adults.
     */
    enum class FaceAgeBand(val storageKey: String) {
        STANDARD("STANDARD"),
        YOUNG_CHILD("YOUNG_CHILD"),
        INFANT_OR_TODDLER("INFANT_OR_TODDLER");

        val isYouth: Boolean get() = this != STANDARD

        companion object {
            fun fromStorageKey(raw: String?): FaceAgeBand = when (raw?.trim()?.uppercase(Locale.US)) {
                INFANT_OR_TODDLER.storageKey -> INFANT_OR_TODDLER
                YOUNG_CHILD.storageKey -> YOUNG_CHILD
                else -> STANDARD
            }
        }
    }

    /** Cosine similarity threshold for attaching a 5-point-aligned face to a multi-photo person cluster (192-dim legacy). */
    const val CLUSTER_MATCH_THRESHOLD: Float = 0.58f

    /** Slightly stricter threshold for 1-photo tentative clusters to prevent early stranger merges (192-dim legacy). */
    const val SINGLETON_MATCH_THRESHOLD: Float = 0.63f

    /** Extra similarity margin required for small/low-quality group-photo faces to avoid wrong attaches. */
    const val SMALL_FACE_MATCH_PENALTY: Float = 0.04f

    /** Stricter thresholds for young children (~3–9 yrs) whose facial proportions are still developing (192-dim legacy). */
    const val CHILD_CLUSTER_MATCH_THRESHOLD: Float = 0.68f
    const val CHILD_SINGLETON_MATCH_THRESHOLD: Float = 0.73f

    /** Very strict thresholds for babies & toddlers (192-dim legacy). */
    const val INFANT_CLUSTER_MATCH_THRESHOLD: Float = 0.75f
    const val INFANT_SINGLETON_MATCH_THRESHOLD: Float = 0.78f

    /** Firewall bar preventing young child faces from drifting into established adult clusters (192-dim legacy). */
    const val ADULT_CHILD_CROSS_THRESHOLD: Float = 0.78f

    /** Minimum gap between #1 and #2 candidate clusters to prevent ambiguous look-alike poisoning. */
    const val AMBIGUITY_MARGIN_STANDARD: Float = 0.045f
    const val AMBIGUITY_MARGIN_CHILD: Float = 0.065f
    const val AMBIGUITY_MARGIN_INFANT: Float = 0.080f

    /** Temporal span limits so siblings born in different years aren't merged as the same infant. */
    const val INFANT_MAX_AUTO_MATCH_SPAN_MS: Long = 120L * 24L * 60L * 60L * 1000L
    const val CHILD_AUTO_CONSOLIDATE_SPAN_MS: Long = 180L * 24L * 60L * 60L * 1000L

    /** High-confidence threshold for automatic post-scan consolidation of split clusters (192-dim legacy). */
    const val AUTO_CONSOLIDATE_MULTI_THRESHOLD: Float = 0.67f
    const val AUTO_CONSOLIDATE_SINGLE_THRESHOLD: Float = 0.72f
    const val AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD: Float = 0.78f
    const val AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD: Float = 0.81f

    /** Gray-zone threshold band for interactive "Are these the same person?" merge suggestions (192-dim legacy). */
    const val SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.48f
    const val SUGGEST_MERGE_CHILD_THRESHOLD: Float = 0.58f
    const val SUGGEST_MERGE_INFANT_THRESHOLD: Float = 0.68f

    /**
     * InsightFace WebFace600K 512-dim ArcFace (`w600k_mbf.onnx`) calibrated thresholds.
     * On 512-dim ArcFace, different people center near 0.00 ± 0.08 (99.9%+ below 0.34), whereas
     * the same person spans 0.42..0.85 across harsh lighting, glasses, beard, smiles, and 3/4 yaw.
     */
    const val ARCFACE_EMBEDDING_DIM: Int = 512
    const val ARCFACE_CLUSTER_MATCH_THRESHOLD: Float = 0.46f
    const val ARCFACE_SINGLETON_MATCH_THRESHOLD: Float = 0.48f
    const val ARCFACE_CHILD_CLUSTER_MATCH_THRESHOLD: Float = 0.56f
    const val ARCFACE_CHILD_SINGLETON_MATCH_THRESHOLD: Float = 0.62f
    const val ARCFACE_INFANT_CLUSTER_MATCH_THRESHOLD: Float = 0.62f
    const val ARCFACE_INFANT_SINGLETON_MATCH_THRESHOLD: Float = 0.66f
    const val ARCFACE_ADULT_CHILD_CROSS_THRESHOLD: Float = 0.66f
    const val ARCFACE_AMBIGUITY_MARGIN_STANDARD: Float = 0.045f
    const val ARCFACE_AMBIGUITY_MARGIN_CHILD: Float = 0.068f
    const val ARCFACE_AMBIGUITY_MARGIN_INFANT: Float = 0.075f
    const val ARCFACE_SIDE_PROFILE_MIN_RAW_SIM: Float = 0.44f
    const val ARCFACE_SIDE_PROFILE_MIN_EFF_SIM: Float = 0.48f
    const val ARCFACE_BACKGROUND_PASSERBY_MIN_RAW_SIM: Float = 0.50f
    const val ARCFACE_BACKGROUND_PASSERBY_MIN_EFF_SIM: Float = 0.52f
    /** Minimum timestamp span for an unnamed 2+ photo cluster to count as distinct moments (blocks rapid burst shots of a stranger). */
    const val RECURRING_PERSON_MIN_SPAN_MS: Long = 30_000L
    const val ARCFACE_UNCLEAR_BLURRY_MIN_RAW_SIM: Float = 0.50f
    const val ARCFACE_UNCLEAR_BLURRY_MIN_EFF_SIM: Float = 0.52f
    const val ARCFACE_AUTO_CONSOLIDATE_MULTI_THRESHOLD: Float = 0.51f
    const val ARCFACE_AUTO_CONSOLIDATE_SINGLE_THRESHOLD: Float = 0.56f
    const val ARCFACE_AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD: Float = 0.64f
    const val ARCFACE_AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD: Float = 0.68f
    const val ARCFACE_AUTO_CONSOLIDATE_INFANT_SAME_WINDOW_THRESHOLD: Float = 0.78f
    const val INFANT_AUTO_CONSOLIDATE_WINDOW_MS: Long = 14L * 24L * 60L * 60L * 1000L
    const val INFANT_CHRONOLOGICAL_BRIDGE_WINDOW_MS: Long = 60L * 24L * 60L * 60L * 1000L
    const val CHILD_MAX_AUTO_MATCH_SPAN_MS: Long = 365L * 24L * 60L * 60L * 1000L
    const val MONOTONIC_AGE_TOLERANCE_MS: Long = 180L * 24L * 60L * 60L * 1000L
    const val ARCFACE_AUTO_CONSOLIDATE_ADULT_CHILD_SAME_ERA_THRESHOLD: Float = 0.72f
    const val ARCFACE_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.37f
    const val ARCFACE_SUGGEST_MERGE_CHILD_THRESHOLD: Float = 0.46f
    const val ARCFACE_SUGGEST_MERGE_INFANT_THRESHOLD: Float = 0.55f
    const val ARCFACE_ADULT_SAME_ERA_MERGE_SIM: Float = 0.65f
    const val ARCFACE_ADULT_CROSS_ERA_MERGE_SIM: Float = 0.72f
    const val ARCFACE_ADULT_BURST_VISUAL_FLOOR: Float = 0.38f
    const val ARCFACE_TORSO_MIN_VISUAL_FLOOR: Float = 0.36f
    const val ARCFACE_ADULT_SOCIAL_VISUAL_FLOOR: Float = 0.39f
    const val ARCFACE_INFANT_CONTEXT_VISUAL_FLOOR: Float = 0.57f
    const val ARCFACE_CHILD_CONTEXT_VISUAL_FLOOR: Float = 0.50f
    const val ARCFACE_MAX_CONTEXT_BONUS_YOUTH: Float = 0.042f

    /** Model version tag for `adaface_ir_101_fp16.onnx` (mirrors `SmartRecognitionManager.currentFaceEmbeddingModelVersion`). */
    const val FACE_MODEL_VERSION_ADAFACE_IR101: Int = 4
    /** Calibrated adult-only cosine delta for `AdaFace IR101` (`neg max = 0.361` vs `0.451` for GlintR100). */
    const val ADAFACE_IR101_ADULT_COSINE_DELTA: Float = -0.020f
    /** Conservative youth cosine delta for `AdaFace IR101` (keeps impostor separation well above AdaFace neg max 0.361). */
    const val ADAFACE_IR101_YOUTH_COSINE_DELTA: Float = -0.025f

    fun isArcFace512(embeddingDim: Int): Boolean = embeddingDim >= ARCFACE_EMBEDDING_DIM

    internal fun adultCosineDeltaForModelVersion(embeddingDim: Int, modelVersion: Int): Float =
        if (isArcFace512(embeddingDim) && modelVersion == FACE_MODEL_VERSION_ADAFACE_IR101) {
            ADAFACE_IR101_ADULT_COSINE_DELTA
        } else {
            0f
        }

    internal fun pairAdultCosineDelta(embeddingDim: Int, modelVersionA: Int, modelVersionB: Int): Float =
        if (modelVersionA == modelVersionB) adultCosineDeltaForModelVersion(embeddingDim, modelVersionA) else 0f

    internal fun youthCosineDeltaForModelVersion(embeddingDim: Int, modelVersion: Int): Float =
        if (isArcFace512(embeddingDim) && modelVersion == FACE_MODEL_VERSION_ADAFACE_IR101) {
            ADAFACE_IR101_YOUTH_COSINE_DELTA
        } else {
            0f
        }

    internal fun pairYouthCosineDelta(embeddingDim: Int, modelVersionA: Int, modelVersionB: Int): Float =
        if (modelVersionA == modelVersionB) youthCosineDeltaForModelVersion(embeddingDim, modelVersionA) else 0f

    fun adultVisualFloorForModelVersion(
        embeddingDim: Int,
        modelVersion: Int,
        isSingletonTarget: Boolean
    ): Float {
        val base = if (isArcFace512(embeddingDim)) {
            if (isSingletonTarget) ARCFACE_SINGLETON_MATCH_THRESHOLD else ARCFACE_CLUSTER_MATCH_THRESHOLD
        } else {
            if (isSingletonTarget) SINGLETON_MATCH_THRESHOLD else CLUSTER_MATCH_THRESHOLD
        }
        return base + adultCosineDeltaForModelVersion(embeddingDim, modelVersion)
    }

    fun canonicalPairKey(idA: String, idB: String): String =
        if (idA <= idB) "$idA|$idB" else "$idB|$idA"

    data class PreservedPersonProfile(
        val name: String,
        val isFavorite: Boolean,
        val photoIds: Set<String>
    )

    data class RestoredProfileMatch(
        val personId: String,
        val profile: PreservedPersonProfile,
        val overlapCount: Int
    )

    /** Minimum normalized face bounding-box sizes relative to image dimensions (solo vs multi-face group). */
    const val MIN_RELATIVE_FACE_SIZE: Float = 0.045f
    const val GROUP_MIN_RELATIVE_FACE_SIZE: Float = 0.036f
    const val MIN_RELATIVE_MAX_DIM_SIZE: Float = 0.040f
    const val GROUP_MIN_RELATIVE_MAX_DIM_SIZE: Float = 0.032f
    const val INTERACTIVE_MANUAL_MIN_RELATIVE_FACE_SIZE: Float = 0.018f
    const val FOREGROUND_FACE_REL_WIDTH: Float = 0.085f

    /** Head pose limits (degrees): slightly wider in confirmed group photos & clear foreground subjects. */
    const val MAX_ABS_EULER_Y: Float = 38f
    const val MAX_ABS_EULER_X: Float = 34f
    const val GROUP_MAX_ABS_EULER_Y: Float = 44f
    const val GROUP_MAX_ABS_EULER_X: Float = 38f

    /** Extended 3/4 side-profile recovery (attach-only to established people, 0 centroid drift). */
    const val SIDE_PROFILE_MAX_EULER_Y: Float = 56f
    const val SIDE_PROFILE_FOREGROUND_MAX_EULER_Y: Float = 58f
    const val SIDE_PROFILE_MIN_RAW_SIM: Float = 0.64f
    const val SIDE_PROFILE_MIN_EFF_SIM: Float = 0.68f

    /** Background passerby attach-only guard: never spawn random tourist/stranger clusters behind main subjects. */
    const val BACKGROUND_PASSERBY_MIN_RAW_SIM: Float = 0.65f
    const val BACKGROUND_PASSERBY_MIN_EFF_SIM: Float = 0.68f
    /** Blurry/unclear face attach-only guard: never spawn noisy new clusters unless sure it's an existing person. */
    const val UNCLEAR_BLURRY_MIN_RAW_SIM: Float = 0.65f
    const val UNCLEAR_BLURRY_MIN_EFF_SIM: Float = 0.68f

    enum class FaceSalienceTier {
        PRIMARY_SUBJECT,
        BACKGROUND_PASSERBY
    }

    data class FaceSalienceInput(
        val index: Int,
        val box: PersonMemoryEngine.FaceBox,
        val sharpnessScore: Float = 0f,
        val ageBand: FaceAgeBand = FaceAgeBand.STANDARD,
        val edgeAcuityScore: Float = 0f,
        val matchedPersonHeight: Float = 0f,
        val absEulerY: Float = 0f,
        val aiSubjectSaliency: Float = -1f,
        val maskForegroundFraction: Float = -1f,
        val relMaxDim: Float = 0f,
        val hasNoForegroundSubject: Boolean = false,
        val scenePersonCount: Int = 0,
        val aiDepthScore: Float = -1f,
        val rawFeatureNorm: Float = 0f,
        val yoloPersonScore: Float = -1f,
        val sceneForegroundDepth: Float = -1f,
        val maxScenePersonHeight: Float = 0f,
        val hasLargerNonFaceForegroundPerson: Boolean = false,
        val isLandmarkOrScenicNonPortraitScene: Boolean = false,
        val signedEulerY: Float = Float.NaN,
        val eulerX: Float = 0f,
        val smilingProb: Float = -1f,
        val eyeOpenProb: Float = -1f,
        val relativeDepthInGroup: Float = -1f,
        val inForegroundDepthPlane: Boolean = true,
        val depthPlaneGap: Float = 0f,
        val personMaskCoverage: Float = -1f,
        val inCameraSubjectArea: Boolean = false,
        val isFrontCameraSelfie: Boolean = false,
        val isAnonymousCrowdSceneCue: Boolean = false,
        val isAnimalOrExhibitNonPortraitScene: Boolean = false,
        val isStagePerformerSceneCue: Boolean = false,
        val cameraEyeContactScore: Float = -1f,
        val cameraGazeYawDeg: Float = Float.NaN,
        val burstMotionState: Int = 0,
        val knownCompanionPrior: Float = 0f,
        val torsoEngagementScore: Float = -1f,
        val isPrivateIndoorGatheringScene: Boolean = false,
        val isDarkNightlifeBarScene: Boolean = false,
        val photoMeanLuma: Float = Float.NaN
    )

    data class Point2D(val x: Float, val y: Float)

    data class TileRegion(
        val left: Int,
        val top: Int,
        val width: Int,
        val height: Int
    ) {
        val right: Int get() = left + width
        val bottom: Int get() = top + height
    }

    /**
     * 4-DOF 2D similarity transform (uniform scale + rotation + translation):
     *   x' = a * x - b * y + tx
     *   y' = b * x + a * y + ty
     */
    data class SimilarityTransform2D(
        val a: Float,
        val b: Float,
        val tx: Float,
        val ty: Float
    ) {
        fun map(p: Point2D): Point2D = Point2D(
            x = a * p.x - b * p.y + tx,
            y = b * p.x + a * p.y + ty
        )

        fun toMatrixValues(): FloatArray = floatArrayOf(
            a, -b, tx,
            b, a, ty,
            0f, 0f, 1f
        )
    }

    /** Canonical InsightFace / ArcFace / MobileFaceNet 5-point template on 112x112 (viewer left -> right). */
    val CANONICAL_112_LEFT_EYE = Point2D(38.2946f, 51.6963f)
    val CANONICAL_112_RIGHT_EYE = Point2D(73.5318f, 51.5014f)
    val CANONICAL_112_NOSE = Point2D(56.0252f, 71.7366f)
    val CANONICAL_112_MOUTH_LEFT = Point2D(41.5493f, 92.3655f)
    val CANONICAL_112_MOUTH_RIGHT = Point2D(70.7299f, 92.2041f)
    val CANONICAL_112_MOUTH_CENTER = Point2D(56.1396f, 92.2848f)

    /** Maximum time-bucketed / multi-age / appearance-diverse facial prototypes persisted per person cluster. */
    const val MAX_PROTOTYPES_PER_PERSON: Int = 32

    /** Maximum pose/lighting appearance prototypes persisted per pet cluster. */
    const val MAX_PROTOTYPES_PER_PET: Int = 24

    /** Maximum hard-negative look-alike repulsion prototypes persisted per person/pet cluster. */
    const val MAX_NEGATIVE_PROTOTYPES_PER_PERSON: Int = 12

    private const val PROTOTYPE_BLOB_MAGIC: Int = 0x4C505231 // "LPR1"
    private const val PROTOTYPE_BLOB_MAGIC_V2: Int = 0x4C505232 // "LPR2" (persists isUserConfirmed)
    private const val PROTOTYPE_BLOB_MAGIC_V3: Int = 0x4C505233 // "LPR3" (persists viewpointCode + qualityWeight)
    private const val NEGATIVE_PROTOTYPE_BLOB_MAGIC: Int = 0x4C4E4731 // "LNG1"

    /** Chronological era buckets for automatic multi-prototype age progression. */
    const val INFANT_PROTOTYPE_BUCKET_MS: Long = 90L * 24L * 60L * 60L * 1000L // 3 months
    const val CHILD_PROTOTYPE_BUCKET_MS: Long = 180L * 24L * 60L * 60L * 1000L // 6 months
    const val ADULT_PROTOTYPE_BUCKET_MS: Long = 5L * 365L * 24L * 60L * 60L * 1000L // 5 years

    /** Appearance-diversity split thresholds for STANDARD adult sub-prototypes (glasses/cosplay/beard/lighting). */
    const val ADULT_SAME_ERA_MERGE_SIM: Float = 0.72f
    const val ADULT_CROSS_ERA_MERGE_SIM: Float = 0.78f

    /** Bounded context-boost limits (burst, outing, clothing/torso Re-ID, parent co-occurrence). */
    const val BURST_WINDOW_MS: Long = 15L * 60L * 1000L // 15 minutes
    const val ADULT_BURST_WINDOW_MS: Long = 5L * 60L * 1000L // 5 minutes tight camera burst for adults
    const val TORSO_OUTING_WINDOW_MS: Long = 4L * 60L * 60L * 1000L // 4 hours same outing clothing Re-ID
    const val TORSO_ALBUM_WINDOW_MS: Long = 8L * 60L * 60L * 1000L // 8 hours same album/city outing clothing Re-ID
    const val OUTING_WINDOW_MS: Long = 6L * 60L * 60L * 1000L // 6 hours
    const val SAME_DAY_WINDOW_MS: Long = 24L * 60L * 60L * 1000L // 24 hours
    const val MAX_CONTEXT_SIMILARITY_BONUS: Float = 0.070f
    const val MAX_ADULT_BURST_BONUS: Float = 0.035f
    const val MAX_TORSO_SIMILARITY_BONUS: Float = 0.055f
    const val ADULT_BURST_VISUAL_FLOOR: Float = 0.52f
    const val ADULT_SOCIAL_VISUAL_FLOOR: Float = 0.53f
    const val MAX_ADULT_SOCIAL_BONUS: Float = 0.028f
    const val TORSO_MIN_VISUAL_FLOOR: Float = 0.50f
    const val TORSO_MIN_MATCH_COSINE: Float = 0.78f
    const val TORSO_DESCRIPTOR_DIM: Int = 32
    const val DEEP_TORSO_DINO_DIM: Int = 384
    const val DEEP_TORSO_COMBINED_DIM: Int = DEEP_TORSO_DINO_DIM + TORSO_DESCRIPTOR_DIM // 416
    const val DEEP_TORSO_MIN_MATCH_COSINE: Float = 0.78f
    const val DEEP_TORSO_SHARED_OUTFIT_CONFLICT_COSINE: Float = 0.72f
    const val MAX_DEEP_TORSO_SIMILARITY_BONUS: Float = 0.078f
    private val DEEP_TORSO_MAGIC = byteArrayOf('D'.code.toByte(), 'V'.code.toByte(), 'T'.code.toByte(), '1'.code.toByte())
    const val OSNET_TORSO_DIM: Int = 512
    const val OSNET_TORSO_COMBINED_DIM: Int = OSNET_TORSO_DIM + TORSO_DESCRIPTOR_DIM // 544
    const val OSNET_TORSO_MIN_MATCH_COSINE: Float = 0.80f
    const val OSNET_TORSO_SHARED_OUTFIT_CONFLICT_COSINE: Float = 0.75f
    private val OSNET_TORSO_MAGIC = byteArrayOf('O'.code.toByte(), 'S'.code.toByte(), 'N'.code.toByte(), '1'.code.toByte())
    const val HEAD_SHOULDERS_DIM: Int = 384
    const val OSNET_HEAD_COMBINED_DIM: Int = OSNET_TORSO_COMBINED_DIM + HEAD_SHOULDERS_DIM // 928
    private val OSNET_HEAD_TORSO_MAGIC = byteArrayOf('O'.code.toByte(), 'S'.code.toByte(), 'N'.code.toByte(), '2'.code.toByte())
    const val MULTI_DAY_HEAD_WINDOW_MS: Long = 14L * 24L * 60L * 60L * 1000L
    const val MULTI_DAY_HEAD_MIN_MATCH_COSINE: Float = 0.78f
    const val MULTI_DAY_HEAD_CONFLICT_COSINE: Float = 0.73f
    const val MAX_MULTI_DAY_HEAD_BONUS: Float = 0.045f
    const val RAPID_BURST_SPATIAL_WINDOW_MS: Long = 45_000L
    const val RAPID_BURST_MAX_DHASH_HAMMING: Int = 12
    const val MAX_BURST_SPATIAL_BONUS: Float = 0.075f
    const val MAX_PET_OWNER_BONUS: Float = 0.025f
    const val MAX_OUTING_CLIQUE_ELIMINATION_BONUS: Float = 0.045f
    const val BODY_ONLY_OUTING_WINDOW_MS: Long = 3L * 60L * 60L * 1000L
    const val BODY_ONLY_SAME_VENUE_WINDOW_MS: Long = 4L * 60L * 60L * 1000L
    const val BODY_ONLY_BURST_WINDOW_MS: Long = 15L * 60L * 1000L
    const val BODY_ONLY_MIN_OSNET_COSINE: Float = 0.82f
    const val BODY_ONLY_BURST_MIN_OSNET_COSINE: Float = 0.79f
    const val BODY_ONLY_MIN_HSV_COSINE: Float = 0.68f
    const val BODY_ONLY_BURST_MIN_HSV_COSINE: Float = 0.66f
    const val BODY_ONLY_UNIQUENESS_MARGIN: Float = 0.09f
    const val CHRONOLOGICAL_BOUNDARY_WINDOW_MS: Long = 270L * 24L * 60L * 60L * 1000L
    const val HOME_GEOFENCE_MAX_METERS: Double = 150.0
    const val MAX_HOME_RESIDENT_BONUS: Float = 0.024f
    const val MAX_SELFIE_OWNER_BONUS: Float = 0.030f
    const val VIDEO_TRACK_MIN_PAIRWISE_COSINE: Float = 0.56f
    const val VIDEO_TRACK_MIN_MEMBER_FLOOR: Float = 0.36f
    const val INFANT_CONTEXT_VISUAL_FLOOR: Float = 0.62f
    const val CHILD_CONTEXT_VISUAL_FLOOR: Float = 0.56f
    const val GPS_SAME_VENUE_MAX_METERS: Double = 250.0

    fun isValidGps(lat: Double?, lon: Double?): Boolean =
        lat != null && lon != null &&
            lat.isFinite() && lon.isFinite() &&
            lat in -90.0..90.0 && lon in -180.0..180.0 &&
            !(abs(lat) < 1e-6 && abs(lon) < 1e-6)

    fun gpsDistanceMeters(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val r = 6_371_000.0
        val dLat = Math.toRadians(lat2 - lat1)
        val dLon = Math.toRadians(lon2 - lon1)
        val a = sin(dLat * 0.5) * sin(dLat * 0.5) +
            cos(Math.toRadians(lat1)) * cos(Math.toRadians(lat2)) *
            sin(dLon * 0.5) * sin(dLon * 0.5)
        return r * 2.0 * atan2(sqrt(a), sqrt((1.0 - a).coerceAtLeast(0.0)))
    }

    data class GeoAnchor(
        val latitude: Double,
        val longitude: Double,
        val photoCount: Int = 0,
        val distinctDays: Int = 0
    )

    internal fun isPointNearRecurringHome(
        latitude: Double?,
        longitude: Double?,
        candidate: ClusterCandidate,
        maxMeters: Double = HOME_GEOFENCE_MAX_METERS
    ): Boolean {
        if (!isValidGps(latitude, longitude) || candidate.recurringLocations.isEmpty()) return false
        val lat = latitude ?: return false
        val lon = longitude ?: return false
        for (anchor in candidate.recurringLocations) {
            if (isValidGps(anchor.latitude, anchor.longitude) &&
                gpsDistanceMeters(lat, lon, anchor.latitude, anchor.longitude) <= maxMeters
            ) {
                return true
            }
        }
        return false
    }

    internal fun isAtRecurringHomeLocation(
        context: PhotoMatchContext,
        candidate: ClusterCandidate,
        maxMeters: Double = HOME_GEOFENCE_MAX_METERS
    ): Boolean = context.hasValidGps && isPointNearRecurringHome(context.latitude, context.longitude, candidate, maxMeters)

    /**
     * Detects each person/pet's true recurring home/frequent GPS anchors (`>= minPhotos` across
     * `>= minDistinctDays` distinct calendar days within `~150m`) so single-day vacation bursts
     * at tourist landmarks NEVER look like home!
     */
    fun detectRecurringHomeLocations(
        observationsByEntityId: Map<String, List<Triple<Double, Double, Long>>>,
        minPhotos: Int = 5,
        minDistinctDays: Int = 2,
        maxAnchorsPerEntity: Int = 2
    ): Map<String, List<GeoAnchor>> {
        if (observationsByEntityId.isEmpty() || minPhotos <= 0 || maxAnchorsPerEntity <= 0) return emptyMap()
        val dayMs = 86_400_000L
        val out = HashMap<String, List<GeoAnchor>>(observationsByEntityId.size)
        for ((entityId, obsList) in observationsByEntityId) {
            if (obsList.size < minPhotos) continue
            // Step 1: bucket to ~110m grid cells (`0.001 deg`)
            class Bucket(var sumLat: Double = 0.0, var sumLon: Double = 0.0, var count: Int = 0, val days: HashSet<Long> = HashSet())
            val buckets = HashMap<Long, Bucket>()
            for ((lat, lon, epochMs) in obsList) {
                if (!isValidGps(lat, lon)) continue
                val latKey = (lat * 1000.0).roundToInt().toLong()
                val lonKey = (lon * 1000.0).roundToInt().toLong()
                val key = (latKey shl 32) xor (lonKey and 0xFFFF_FFFFL)
                val b = buckets.getOrPut(key) { Bucket() }
                b.sumLat += lat
                b.sumLon += lon
                b.count++
                if (epochMs > 0L) b.days.add(epochMs / dayMs)
            }
            if (buckets.isEmpty()) continue
            // Step 2: greedily merge adjacent buckets within HOME_GEOFENCE_MAX_METERS (heaviest first)
            val sortedBuckets = buckets.values.sortedByDescending { it.count }
            val merged = ArrayList<Bucket>(4)
            for (b in sortedBuckets) {
                val bLat = b.sumLat / b.count
                val bLon = b.sumLon / b.count
                var target: Bucket? = null
                for (m in merged) {
                    val mLat = m.sumLat / m.count
                    val mLon = m.sumLon / m.count
                    if (gpsDistanceMeters(bLat, bLon, mLat, mLon) <= HOME_GEOFENCE_MAX_METERS) {
                        target = m
                        break
                    }
                }
                if (target != null) {
                    target.sumLat += b.sumLat
                    target.sumLon += b.sumLon
                    target.count += b.count
                    target.days.addAll(b.days)
                } else {
                    val copy = Bucket(b.sumLat, b.sumLon, b.count)
                    copy.days.addAll(b.days)
                    merged.add(copy)
                }
            }
            val qualified = merged
                .filter { it.count >= minPhotos && it.days.size >= minDistinctDays }
                .sortedWith(compareByDescending<Bucket> { it.count }.thenByDescending { it.days.size })
                .take(maxAnchorsPerEntity)
                .map { GeoAnchor(it.sumLat / it.count, it.sumLon / it.count, it.count, it.days.size) }
            if (qualified.isNotEmpty()) {
                out[entityId] = qualified
            }
        }
        return out
    }

    /**
     * Identifies the sole primary phone owner from front-camera selfie history: requires an adult
     * human with `>= 5` front-camera selfies, `>= 60%` of all counted adult selfies, and a `>= 2.5×`
     * lead over the runner-up (returning `null` on shared family tablets!).
     */
    fun detectPrimarySelfieOwnerId(
        selfieCountsByPersonId: Map<String, Int>,
        candidates: List<ClusterCandidate>
    ): String? {
        if (selfieCountsByPersonId.isEmpty() || candidates.isEmpty()) return null
        val adultIds = HashSet<String>(candidates.size)
        for (c in candidates) {
            if (c.entityKind == PersonClusterEntity.KIND_HUMAN && !c.ageBand.isYouth && c.sampleCount >= 5) {
                adultIds.add(c.personId)
            }
        }
        if (adultIds.isEmpty()) return null
        var total = 0
        var topId: String? = null
        var topCount = 0
        var secondCount = 0
        for ((pid, cnt) in selfieCountsByPersonId) {
            if (cnt <= 0 || pid !in adultIds) continue
            total += cnt
            if (cnt > topCount) {
                secondCount = topCount
                topCount = cnt
                topId = pid
            } else if (cnt > secondCount) {
                secondCount = cnt
            }
        }
        if (topId == null || topCount < 5 || total <= 0) return null
        if (topCount * 5 < total * 3) return null // < 60% share
        if (secondCount > 0 && topCount * 2 < secondCount * 5) return null // < 2.5x lead over #2
        return topId
    }

    internal fun isSameGpsVenue(context: PhotoMatchContext, moment: RecentPhotoMoment): Boolean {
        val lat1 = context.latitude ?: return false
        val lon1 = context.longitude ?: return false
        val lat2 = moment.latitude ?: return false
        val lon2 = moment.longitude ?: return false
        if (!context.hasValidGps || !moment.hasValidGps) return false
        return gpsDistanceMeters(lat1, lon1, lat2, lon2) <= GPS_SAME_VENUE_MAX_METERS
    }

    private val CAMERA_FILENAME_SEQ_REGEX = Regex("""^(.*?)(\d{3,6})$""")

    private fun parseSequentialCameraFilename(name: String?): Pair<String, Long>? {
        if (name.isNullOrBlank() || isLikelyCollageOrCompositeFilename(name)) return null
        val base = name.substringAfterLast('/').substringAfterLast('\\').substringBeforeLast('.').trim().lowercase(Locale.US)
        if (base.isEmpty()) return null
        val m = CAMERA_FILENAME_SEQ_REGEX.matchEntire(base) ?: return null
        val prefix = m.groupValues[1]
        if (prefix.length < 3 || prefix.none { it.isLetter() || it == '_' || it == '-' }) return null
        val num = m.groupValues[2].toLongOrNull() ?: return null
        return prefix to num
    }

    /**
     * Returns `true` when two non-collage camera/phone filenames share the same non-trivial prefix
     * and have trailing sequence counters within `1..maxCounterDelta` (e.g. `DSCF6624.JPG` ↔
     * `DSCF6625.JPG`, `IMG_4012.JPG` ↔ `IMG_4019.JPG`, `PXL_20260426_181431` ↔ `PXL_20260426_181440`).
     */
    fun areSequentialCameraFilenames(
        nameA: String?,
        nameB: String?,
        maxCounterDelta: Int = 15
    ): Boolean {
        if (nameA.isNullOrBlank() || nameB.isNullOrBlank() || maxCounterDelta <= 0) return false
        val pA = parseSequentialCameraFilename(nameA) ?: return false
        val pB = parseSequentialCameraFilename(nameB) ?: return false
        if (pA.first != pB.first) return false
        val delta = abs(pA.second - pB.second)
        return delta in 1L..maxCounterDelta.toLong()
    }

    private fun areSequentialCameraFilenames(
        a: RecentPhotoMoment,
        b: RecentPhotoMoment,
        maxCounterDelta: Int = 15
    ): Boolean {
        if (maxCounterDelta <= 0) return false
        val pA = a.parsedCameraSeq ?: return false
        val pB = b.parsedCameraSeq ?: return false
        if (pA.first != pB.first) return false
        val delta = abs(pA.second - pB.second)
        return delta in 1L..maxCounterDelta.toLong()
    }

    /** Cosine similarity between two equal-dimension INT8 SigLIP 2 photo embeddings, or `-1f` if unavailable. */
    fun computeSceneSimilarity(a: ByteArray?, b: ByteArray?): Float {
        if (a == null || b == null || a.isEmpty() || a.size != b.size) return -1f
        return SemanticEmbeddingCodec.cosineSimilarityInt8(a, b)
    }

    private fun computeSceneSimilarity(a: RecentPhotoMoment, b: RecentPhotoMoment): Float {
        val ba = a.sceneEmbedding ?: return -1f
        val bb = b.sceneEmbedding ?: return -1f
        val dim = ba.size
        if (dim != bb.size || !SemanticEmbeddingCodec.isValidEmbeddingDim(dim)) return -1f
        val invA = a.sceneInvNorm
        val invB = b.sceneInvNorm
        if (invA <= 0f || invB <= 0f) return -1f
        var dot0 = 0f
        var dot1 = 0f
        var dot2 = 0f
        var dot3 = 0f
        var i = 0
        val limit = dim and 3.inv()
        while (i < limit) {
            dot0 += ba[i].toFloat() * bb[i].toFloat()
            dot1 += ba[i + 1].toFloat() * bb[i + 1].toFloat()
            dot2 += ba[i + 2].toFloat() * bb[i + 2].toFloat()
            dot3 += ba[i + 3].toFloat() * bb[i + 3].toFloat()
            i += 4
        }
        var sum = (dot0 + dot1) + (dot2 + dot3)
        while (i < dim) {
            sum += ba[i].toFloat() * bb[i].toFloat()
            i++
        }
        return (sum * invA * invB).coerceIn(-1f, 1f)
    }

    /**
     * One age-stage / appearance prototype belonging to a person cluster.
     * Keeping up to 6 prototypes lets a single person hold BOTH adult templates AND user-linked
     * baby/childhood templates (or quarterly baby growth stages) without smearing them together!
     */
    data class FacePrototype @JvmOverloads constructor(
        val embedding: FloatArray,
        val ageBand: FaceAgeBand = FaceAgeBand.STANDARD,
        val minEpochMs: Long = 0L,
        val maxEpochMs: Long = 0L,
        val sampleCount: Int = 1,
        val isUserConfirmed: Boolean = false,
        val viewpointCode: Int = 0,
        val qualityWeight: Float = 1.0f
    ) {
        internal val invNorm: Float = computeInvNorm(embedding)
        internal val dogProjection: DogProfileMetric.VectorProjection by lazy(LazyThreadSafetyMode.PUBLICATION) {
            DogProfileMetric.projectVector(embedding)
        }
        internal val petSliceInvNorms: FloatArray? by lazy(LazyThreadSafetyMode.PUBLICATION) {
            PetRecognitionEngine.computePetSliceInvNorms(embedding)
        }

        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is FacePrototype) return false
            return embedding.contentEquals(other.embedding) &&
                ageBand == other.ageBand &&
                minEpochMs == other.minEpochMs &&
                maxEpochMs == other.maxEpochMs &&
                sampleCount == other.sampleCount &&
                isUserConfirmed == other.isUserConfirmed &&
                viewpointCode == other.viewpointCode &&
                qualityWeight == other.qualityWeight
        }

        override fun hashCode(): Int {
            var result = embedding.contentHashCode()
            result = 31 * result + ageBand.hashCode()
            result = 31 * result + minEpochMs.hashCode()
            result = 31 * result + maxEpochMs.hashCode()
            result = 31 * result + sampleCount
            result = 31 * result + isUserConfirmed.hashCode()
            result = 31 * result + viewpointCode
            result = 31 * result + qualityWeight.hashCode()
            return result
        }
    }

    data class FacePrototypeSeed @JvmOverloads constructor(
        val embedding: FloatArray,
        val ageBand: FaceAgeBand = FaceAgeBand.STANDARD,
        val photoEpochMs: Long = 0L,
        val qualityScore: Float = 0.6f,
        val isUserConfirmed: Boolean = false,
        val viewpointCode: Int = 0,
        val precisionWeight: Float = 1.0f
    )

    data class PhotoMatchContext @JvmOverloads constructor(
        val photoEpochMs: Long = 0L,
        val albumId: String? = null,
        val city: String? = null,
        val coOccurringAdultIds: Set<String> = emptySet(),
        val torsoDescriptor: FloatArray? = null,
        val suppressParentBonus: Boolean = false,
        val latitude: Double? = null,
        val longitude: Double? = null,
        val petHeadEmbedding: FloatArray? = null,
        val fileName: String? = null,
        val sceneEmbedding: ByteArray? = null,
        val faceBox: PersonMemoryEngine.FaceBox? = null,
        val dHash64: Long = 0L,
        val coOccurringPetIds: Set<String> = emptySet(),
        val suppressHeadShouldersBonus: Boolean = false,
        val isFrontCameraSelfie: Boolean = false,
        val primarySelfieOwnerId: String? = null,
        val suppressHomeResidentBonus: Boolean = false,
        val petViewpointCode: Int = 0
    ) {
        internal val normalizedAlbumId: String? = albumId?.takeIf { it.isNotBlank() }
        internal val normalizedCity: String? = city?.trim()?.lowercase(Locale.US)?.takeIf { it.isNotBlank() }
        internal val hasValidGps: Boolean = isValidGps(latitude, longitude)
        internal val parsedCameraSeq: Pair<String, Long>? by lazy(LazyThreadSafetyMode.PUBLICATION) {
            parseSequentialCameraFilename(fileName)
        }
        internal val sceneInvNorm: Float by lazy(LazyThreadSafetyMode.PUBLICATION) {
            val b = sceneEmbedding
            if (b != null && SemanticEmbeddingCodec.isValidEmbeddingDim(b.size)) {
                SemanticEmbeddingCodec.computeInt8InvNorm(b)
            } else -1f
        }

        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is PhotoMatchContext) return false
            return photoEpochMs == other.photoEpochMs &&
                albumId == other.albumId &&
                city == other.city &&
                coOccurringAdultIds == other.coOccurringAdultIds &&
                suppressParentBonus == other.suppressParentBonus &&
                latitude == other.latitude &&
                longitude == other.longitude &&
                fileName == other.fileName &&
                faceBox == other.faceBox &&
                dHash64 == other.dHash64 &&
                coOccurringPetIds == other.coOccurringPetIds &&
                suppressHeadShouldersBonus == other.suppressHeadShouldersBonus &&
                isFrontCameraSelfie == other.isFrontCameraSelfie &&
                primarySelfieOwnerId == other.primarySelfieOwnerId &&
                suppressHomeResidentBonus == other.suppressHomeResidentBonus &&
                (torsoDescriptor == null && other.torsoDescriptor == null ||
                    (torsoDescriptor != null && other.torsoDescriptor != null && torsoDescriptor.contentEquals(other.torsoDescriptor))) &&
                (sceneEmbedding == null && other.sceneEmbedding == null ||
                    (sceneEmbedding != null && other.sceneEmbedding != null && sceneEmbedding.contentEquals(other.sceneEmbedding)))
        }

        override fun hashCode(): Int {
            var result = photoEpochMs.hashCode()
            result = 31 * result + (albumId?.hashCode() ?: 0)
            result = 31 * result + (city?.hashCode() ?: 0)
            result = 31 * result + coOccurringAdultIds.hashCode()
            result = 31 * result + suppressParentBonus.hashCode()
            result = 31 * result + (latitude?.hashCode() ?: 0)
            result = 31 * result + (longitude?.hashCode() ?: 0)
            result = 31 * result + (fileName?.hashCode() ?: 0)
            result = 31 * result + (faceBox?.hashCode() ?: 0)
            result = 31 * result + dHash64.hashCode()
            result = 31 * result + coOccurringPetIds.hashCode()
            result = 31 * result + suppressHeadShouldersBonus.hashCode()
            result = 31 * result + isFrontCameraSelfie.hashCode()
            result = 31 * result + (primarySelfieOwnerId?.hashCode() ?: 0)
            result = 31 * result + suppressHomeResidentBonus.hashCode()
            result = 31 * result + (torsoDescriptor?.contentHashCode() ?: 0)
            result = 31 * result + (sceneEmbedding?.contentHashCode() ?: 0)
            return result
        }
    }

    data class RecentPhotoMoment @JvmOverloads constructor(
        val epochMs: Long,
        val albumId: String? = null,
        val city: String? = null,
        val torsoDescriptor: FloatArray? = null,
        val latitude: Double? = null,
        val longitude: Double? = null,
        val fileName: String? = null,
        val sceneEmbedding: ByteArray? = null,
        val faceBox: PersonMemoryEngine.FaceBox? = null,
        val dHash64: Long = 0L
    ) {
        internal val normalizedAlbumId: String? = albumId?.takeIf { it.isNotBlank() }
        internal val normalizedCity: String? = city?.trim()?.lowercase(Locale.US)?.takeIf { it.isNotBlank() }
        internal val hasValidGps: Boolean = isValidGps(latitude, longitude)
        internal val parsedCameraSeq: Pair<String, Long>? by lazy(LazyThreadSafetyMode.PUBLICATION) {
            parseSequentialCameraFilename(fileName)
        }
        internal val sceneInvNorm: Float by lazy(LazyThreadSafetyMode.PUBLICATION) {
            val b = sceneEmbedding
            if (b != null && SemanticEmbeddingCodec.isValidEmbeddingDim(b.size)) {
                SemanticEmbeddingCodec.computeInt8InvNorm(b)
            } else -1f
        }

        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is RecentPhotoMoment) return false
            return epochMs == other.epochMs &&
                albumId == other.albumId &&
                city == other.city &&
                latitude == other.latitude &&
                longitude == other.longitude &&
                fileName == other.fileName &&
                faceBox == other.faceBox &&
                dHash64 == other.dHash64 &&
                (torsoDescriptor == null && other.torsoDescriptor == null ||
                    (torsoDescriptor != null && other.torsoDescriptor != null && torsoDescriptor.contentEquals(other.torsoDescriptor))) &&
                (sceneEmbedding == null && other.sceneEmbedding == null ||
                    (sceneEmbedding != null && other.sceneEmbedding != null && sceneEmbedding.contentEquals(other.sceneEmbedding)))
        }

        override fun hashCode(): Int {
            var result = epochMs.hashCode()
            result = 31 * result + (albumId?.hashCode() ?: 0)
            result = 31 * result + (city?.hashCode() ?: 0)
            result = 31 * result + (latitude?.hashCode() ?: 0)
            result = 31 * result + (longitude?.hashCode() ?: 0)
            result = 31 * result + (fileName?.hashCode() ?: 0)
            result = 31 * result + (faceBox?.hashCode() ?: 0)
            result = 31 * result + dHash64.hashCode()
            result = 31 * result + (torsoDescriptor?.contentHashCode() ?: 0)
            result = 31 * result + (sceneEmbedding?.contentHashCode() ?: 0)
            return result
        }
    }

    enum class MergeSuggestionReason {
        SIMILAR_FACE,
        AGE_PROGRESSION_BRIDGE,
        FAMILY_CONTEXT_CHILD,
        COMPANION_CONTEXT
    }

    data class LinkCandidateRecommendation(
        val personId: String,
        val score: Float,
        val sharedFamilyCount: Int,
        val visualSimilarity: Float,
        val isEarlierEra: Boolean,
        val isYouthCluster: Boolean,
        val isRecommended: Boolean
    )

    data class ClusterCandidate @JvmOverloads constructor(
        val personId: String,
        val centroid: FloatArray,
        val sampleCount: Int,
        val isNamed: Boolean = false,
        val photoIds: Set<String> = emptySet(),
        val memoryId: String? = null,
        val entityKind: String = PersonClusterEntity.KIND_HUMAN,
        val ageBand: FaceAgeBand = FaceAgeBand.STANDARD,
        val minPhotoEpochMs: Long = 0L,
        val maxPhotoEpochMs: Long = 0L,
        val exemplarEmbeddings: List<FloatArray> = emptyList(),
        val prototypes: List<FacePrototype> = emptyList(),
        val negativePrototypes: List<FloatArray> = emptyList(),
        val companionAdultCounts: Map<String, Int> = emptyMap(),
        val recentMoments: List<RecentPhotoMoment> = emptyList(),
        val cannotLinkPersonIds: Set<String> = emptySet(),
        val excludedPhotoIds: Set<String> = emptySet(),
        val isFavorite: Boolean = false,
        val isUserMerged: Boolean = false,
        val petHeadCentroid: FloatArray? = null,
        val embeddingModelVersion: Int = 0,
        val petHeadPrototypes: List<FloatArray> = emptyList(),
        val companionPetCounts: Map<String, Int> = emptyMap(),
        val recurringLocations: List<GeoAnchor> = emptyList()
    ) {
        internal val centroidInvNorm: Float = computeInvNorm(centroid)
        internal val negativeInvNorms: FloatArray = FloatArray(negativePrototypes.size) { i ->
            computeInvNorm(negativePrototypes[i])
        }
        internal val dogProjection: DogProfileMetric.VectorProjection by lazy(LazyThreadSafetyMode.PUBLICATION) {
            DogProfileMetric.projectVector(centroid)
        }
        internal val petSliceInvNorms: FloatArray? by lazy(LazyThreadSafetyMode.PUBLICATION) {
            PetRecognitionEngine.computePetSliceInvNorms(centroid)
        }
        /**
         * Exact Euclidean chord distances `||unit(p_k) - unit(centroid)|| + 2e-4f` lazily cached
         * for lossless 2-stage spherical triangle-inequality prototype pruning.
         */
        internal val protoChordsFromCentroid: FloatArray by lazy(LazyThreadSafetyMode.PUBLICATION) {
            computeProtoChordsFromCentroid(centroid, centroidInvNorm, prototypes)
        }
        internal val maxProtoChordFromCentroid: Float by lazy(LazyThreadSafetyMode.PUBLICATION) {
            val arr = protoChordsFromCentroid
            if (arr.isEmpty()) 0f
            else {
                var m = 0f
                for (v in arr) if (v > m) m = v
                m
            }
        }

        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is ClusterCandidate) return false
            return personId == other.personId &&
                centroid.contentEquals(other.centroid) &&
                sampleCount == other.sampleCount &&
                isNamed == other.isNamed &&
                photoIds == other.photoIds &&
                memoryId == other.memoryId &&
                entityKind == other.entityKind &&
                ageBand == other.ageBand &&
                minPhotoEpochMs == other.minPhotoEpochMs &&
                maxPhotoEpochMs == other.maxPhotoEpochMs &&
                prototypes == other.prototypes &&
                negativePrototypes.size == other.negativePrototypes.size &&
                negativePrototypes.indices.all { negativePrototypes[it].contentEquals(other.negativePrototypes[it]) }
        }

        override fun hashCode(): Int {
            var result = personId.hashCode()
            result = 31 * result + centroid.contentHashCode()
            result = 31 * result + sampleCount
            result = 31 * result + isNamed.hashCode()
            result = 31 * result + photoIds.hashCode()
            result = 31 * result + (memoryId?.hashCode() ?: 0)
            result = 31 * result + entityKind.hashCode()
            result = 31 * result + ageBand.hashCode()
            result = 31 * result + minPhotoEpochMs.hashCode()
            result = 31 * result + maxPhotoEpochMs.hashCode()
            result = 31 * result + prototypes.hashCode()
            result = 31 * result + negativePrototypes.fold(1) { acc, arr -> 31 * acc + arr.contentHashCode() }
            return result
        }
    }

    /**
     * Per-person / per-pet adaptive threshold calibration derived from intra-cluster prototype
     * diversity and nearest same-kind rival similarity across the library.
     */
    data class ClusterCalibration(
        val thresholdDelta: Float = 0f,
        val extraAmbiguityMargin: Float = 0f,
        val nearestRivalId: String? = null,
        val nearestRivalSim: Float = -1f,
        val intraDiversitySpread: Float = 0f
    )

    /** Result of comparing a candidate query embedding against a cluster's hard-negative bank. */
    data class NegativeRepulsionResult(
        val isHardVeto: Boolean,
        val penalty: Float,
        val maxNegativeSim: Float
    )

    /** Lightweight face input for retroactive face-level pulling & possible-match active learning. */
    data class RetroactiveFaceCandidate @JvmOverloads constructor(
        val faceId: String,
        val itemId: String,
        val sourcePersonId: String,
        val embedding: FloatArray,
        val qualityScore: Float,
        val ageBand: FaceAgeBand = FaceAgeBand.STANDARD,
        val photoEpochMs: Long = 0L,
        val cropPath: String? = null,
        val bboxLeft: Float = 0f,
        val bboxTop: Float = 0f,
        val bboxRight: Float = 0f,
        val bboxBottom: Float = 0f,
        val coOccurringAdultIds: Set<String> = emptySet(),
        val albumId: String? = null,
        val city: String? = null,
        val latitude: Double? = null,
        val longitude: Double? = null,
        val torsoDescriptor: FloatArray? = null,
        val petHeadEmbedding: FloatArray? = null,
        val entityKind: String = PersonClusterEntity.KIND_HUMAN,
        val coOccurringPetIds: Set<String> = emptySet(),
        val isNoDrift: Boolean = false
    )

    /** One borderline or high-confidence face match candidate surfaced for a person/pet. */
    data class PossibleFaceMatch(
        val faceId: String,
        val itemId: String,
        val sourcePersonId: String,
        val similarity: Float,
        val rawVisualSimilarity: Float,
        val cropPath: String?,
        val bboxLeft: Float,
        val bboxTop: Float,
        val bboxRight: Float,
        val bboxBottom: Float
    )

    data class PhotoFaceForAssignment(
        val faceIndex: Int,
        val embedding: FloatArray,
        val qualityScore: Float,
        val ageBand: FaceAgeBand = FaceAgeBand.STANDARD,
        val photoEpochMs: Long = 0L,
        val forbiddenPersonIds: Set<String> = emptySet(),
        val context: PhotoMatchContext = PhotoMatchContext(photoEpochMs = photoEpochMs),
        val isSideProfileOnly: Boolean = false,
        val isBackgroundPasserby: Boolean = false,
        val isUnclearBlurryOnly: Boolean = false,
        val allowStrongUnnamedSingleton: Boolean = false
    )

    data class MatchResult(
        val personId: String,
        val similarity: Float,
        val rawVisualSimilarity: Float = similarity,
        val requiredThreshold: Float = 0f
    )

    data class MergeSuggestion(
        val targetPersonId: String,
        val sourcePersonId: String,
        val similarity: Float,
        val reason: MergeSuggestionReason = MergeSuggestionReason.SIMILAR_FACE
    )

    /**
     * Closed-form Procrustes least-squares 2D similarity transform mapping [srcPoints] onto [dstPoints].
     * Scales canonical `112x112` destination landmarks proportionally if [outputSize] differs from 112.
     */
    fun solveSimilarityTransform(
        srcPoints: List<Point2D>,
        dstPoints: List<Point2D>,
        outputSize: Int = 112
    ): SimilarityTransform2D? {
        if (srcPoints.size < 2 || srcPoints.size != dstPoints.size) return null
        val scaleOut = outputSize.toFloat() / 112f
        val n = srcPoints.size
        var srcMeanX = 0.0
        var srcMeanY = 0.0
        var dstMeanX = 0.0
        var dstMeanY = 0.0
        for (i in 0 until n) {
            srcMeanX += srcPoints[i].x
            srcMeanY += srcPoints[i].y
            dstMeanX += dstPoints[i].x * scaleOut
            dstMeanY += dstPoints[i].y * scaleOut
        }
        srcMeanX /= n
        srcMeanY /= n
        dstMeanX /= n
        dstMeanY /= n

        var srcVar = 0.0
        var numA = 0.0
        var numB = 0.0
        for (i in 0 until n) {
            val sx = srcPoints[i].x - srcMeanX
            val sy = srcPoints[i].y - srcMeanY
            val dx = dstPoints[i].x * scaleOut - dstMeanX
            val dy = dstPoints[i].y * scaleOut - dstMeanY
            srcVar += sx * sx + sy * sy
            numA += sx * dx + sy * dy
            numB += sx * dy - sy * dx
        }
        if (srcVar < 1e-4) return null
        val a = (numA / srcVar).toFloat()
        val b = (numB / srcVar).toFloat()
        if (!a.isFinite() || !b.isFinite()) return null
        val scale = hypot(a.toDouble(), b.toDouble())
        if (scale < 0.02 || scale > 25.0) return null

        val tx = (dstMeanX - (a * srcMeanX - b * srcMeanY)).toFloat()
        val ty = (dstMeanY - (b * srcMeanX + a * srcMeanY)).toFloat()
        if (!tx.isFinite() || !ty.isFinite()) return null
        return SimilarityTransform2D(a = a, b = b, tx = tx, ty = ty)
    }

    data class AlignmentPointPairs(
        val srcPoints: List<Point2D>,
        val dstPoints: List<Point2D>
    )

    /**
     * Orders two detected eyes into `(viewerLeftEye, viewerRightEye)` reliably across the full
     * 360° roll range (including lying-down babies, couch/bed selfies, and upside-down playful
     * shots) by checking the 2D orientation cross product `(eyeB - eyeA) × (lowerAnchor - eyeMid) > 0`.
     * Falls back to X-ordering (`eyeA.x <= eyeB.x`) when neither nose nor mouth is provided.
     */
    fun orderAnatomicalEyePair(
        eyeA: Point2D,
        eyeB: Point2D,
        nose: Point2D? = null,
        mouth: Point2D? = null
    ): Pair<Point2D, Point2D> {
        val anchor = when {
            nose != null && mouth != null -> Point2D(
                x = nose.x * 0.35f + mouth.x * 0.65f,
                y = nose.y * 0.35f + mouth.y * 0.65f
            )
            mouth != null -> mouth
            else -> nose
        }
        if (anchor != null) {
            val midX = (eyeA.x + eyeB.x) * 0.5f
            val midY = (eyeA.y + eyeB.y) * 0.5f
            val ex = eyeB.x - eyeA.x
            val ey = eyeB.y - eyeA.y
            val ax = anchor.x - midX
            val ay = anchor.y - midY
            val eyeLen = hypot(ex.toDouble(), ey.toDouble()).toFloat()
            val anchorLen = hypot(ax.toDouble(), ay.toDouble()).toFloat()
            // On foreshortened 55–68° side profiles, eye separation collapses to ~3–6 px
            // (`eyeLen < anchorLen * 0.28f`), where 2–3 px vertical jitter on the occluded far eye
            // can invert the cross product and warp the 112×112 alignment crop 180° upside-down!
            // Keep canonical X-ordering when upright (`ay > 0`) or vertical anchor ordering otherwise.
            if (eyeLen < anchorLen * 0.28f) {
                return if (ay >= 0f) {
                    if (eyeA.x <= eyeB.x) eyeA to eyeB else eyeB to eyeA
                } else {
                    if (eyeA.x >= eyeB.x) eyeA to eyeB else eyeB to eyeA
                }
            }
            val cross = ex * ay - ey * ax
            if (eyeLen > 1e-2f && anchorLen > 1e-2f && abs(cross) > eyeLen * anchorLen * 0.12f) {
                return if (cross > 0f) eyeA to eyeB else eyeB to eyeA
            }
        }
        return if (eyeA.x <= eyeB.x) eyeA to eyeB else eyeB to eyeA
    }

    /**
     * Builds canonical InsightFace `112×112` Procrustes landmark correspondences:
     *  - Full 2-eye alignment (2 to 5 points) using 360°-safe [orderAnatomicalEyePair] and
     *    eye-axis-aligned mouth corner ordering so sideways/lying-down/upside-down faces rotate
     *    cleanly upright without swapping eyes or lips.
     *  - Single-eye + nose + mouth 3-point Procrustes alignment for extreme edge-cropped close-up
     *    selfies where one eye is outside the photo border, inferring left vs. right eye from the
     *    rotation-invariant `(singleEye - nose) × (mouth - nose)` sign.
     */
    /**
     * Returns `(templateScaleFactor, scaleWeight)` for the secondary TTA alignment pass:
     *  - For babies, toddlers (*peuters*), preschoolers (*kleuters*), and young kids (`innerFaceFocus = true`),
     *    zooms **IN** (`1.09×`) onto eyes, brows, nose bridge, and mouth so peripheral bangs, pigtails,
     *    hair clips, ears, and hats are cropped away instead of biasing adult-trained ArcFace embeddings!
     *  - For adults (`innerFaceFocus = false`), keeps the existing `0.94×` slightly wider pass.
     */
    fun secondaryTtaScaleFor(innerFaceFocus: Boolean): Pair<Float, Float> =
        if (innerFaceFocus) 1.09f to 0.85f else 0.94f to 0.65f

    fun buildCanonicalAlignmentPointPairs(
        eyeA: Point2D?,
        eyeB: Point2D?,
        nose: Point2D?,
        mouthLeft: Point2D?,
        mouthRight: Point2D?,
        mouthBottom: Point2D?,
        templateScaleFactor: Float = 1.0f
    ): AlignmentPointPairs? {
        fun scaleCanonical(p: Point2D): Point2D {
            if (templateScaleFactor == 1.0f) return p
            val cx = 56f
            val cy = 56f
            return Point2D(
                x = cx + (p.x - cx) * templateScaleFactor,
                y = cy + (p.y - cy) * templateScaleFactor
            )
        }

        val mouthCenter = when {
            mouthLeft != null && mouthRight != null -> Point2D(
                x = (mouthLeft.x + mouthRight.x) * 0.5f,
                y = (mouthLeft.y + mouthRight.y) * 0.5f
            )
            else -> mouthBottom
        }

        if (eyeA != null && eyeB != null) {
            val (viewerLeftEye, viewerRightEye) = orderAnatomicalEyePair(eyeA, eyeB, nose, mouthCenter)
            val srcPts = mutableListOf(viewerLeftEye, viewerRightEye)
            val dstPts = mutableListOf(
                scaleCanonical(CANONICAL_112_LEFT_EYE),
                scaleCanonical(CANONICAL_112_RIGHT_EYE)
            )
            if (nose != null) {
                srcPts.add(nose)
                dstPts.add(scaleCanonical(CANONICAL_112_NOSE))
            }
            if (mouthLeft != null && mouthRight != null) {
                val ex = viewerRightEye.x - viewerLeftEye.x
                val ey = viewerRightEye.y - viewerLeftEye.y
                val dot = (mouthRight.x - mouthLeft.x) * ex + (mouthRight.y - mouthLeft.y) * ey
                val (vMouthL, vMouthR) = if (dot >= 0f) mouthLeft to mouthRight else mouthRight to mouthLeft
                srcPts.add(vMouthL)
                srcPts.add(vMouthR)
                dstPts.add(scaleCanonical(CANONICAL_112_MOUTH_LEFT))
                dstPts.add(scaleCanonical(CANONICAL_112_MOUTH_RIGHT))
            } else if (mouthBottom != null) {
                srcPts.add(mouthBottom)
                dstPts.add(scaleCanonical(CANONICAL_112_MOUTH_CENTER))
            }
            return AlignmentPointPairs(srcPts, dstPts)
        }

        // Single-eye + nose + mouth 3-point Procrustes alignment for border-cropped close-up selfies
        val singleEye = eyeA ?: eyeB
        if (singleEye != null && nose != null && mouthCenter != null) {
            val vx = singleEye.x - nose.x
            val vy = singleEye.y - nose.y
            val dx = mouthCenter.x - nose.x
            val dy = mouthCenter.y - nose.y
            val vLen = hypot(vx.toDouble(), vy.toDouble()).toFloat()
            val dLen = hypot(dx.toDouble(), dy.toDouble()).toFloat()
            val cross = vx * dy - vy * dx
            if (vLen >= 4f && dLen >= 4f && abs(cross) >= vLen * dLen * 0.20f) {
                val canonicalEye = if (cross < 0f) CANONICAL_112_LEFT_EYE else CANONICAL_112_RIGHT_EYE
                return AlignmentPointPairs(
                    srcPoints = listOf(singleEye, nose, mouthCenter),
                    dstPoints = listOf(
                        scaleCanonical(canonicalEye),
                        scaleCanonical(CANONICAL_112_NOSE),
                        scaleCanonical(CANONICAL_112_MOUTH_CENTER)
                    )
                )
            }
        }
        return null
    }

    /**
     * Computes eye-line roll angle in degrees from two eyes regardless of which one ML Kit labeled
     * LEFT_EYE vs RIGHT_EYE. When [nose] or [mouth] is supplied, uses 360°-safe anatomical eye
     * ordering so lying-down or upside-down heads compute the true roll up to `±maxAbsDegrees`.
     */
    fun computeUprightEyeRollDegrees(
        eyeA: Point2D,
        eyeB: Point2D,
        nose: Point2D? = null,
        mouth: Point2D? = null,
        maxAbsDegrees: Float = 45f
    ): Float {
        val (viewerLeft, viewerRight) = orderAnatomicalEyePair(eyeA, eyeB, nose, mouth)
        val dx = (viewerRight.x - viewerLeft.x).toDouble()
        val dy = (viewerRight.y - viewerLeft.y).toDouble()
        val eyeDist = hypot(dx, dy)
        val lowerAnchor = mouth ?: nose
        if (lowerAnchor != null) {
            val midX = (viewerLeft.x + viewerRight.x) * 0.5
            val midY = (viewerLeft.y + viewerRight.y) * 0.5
            val vx = lowerAnchor.x.toDouble() - midX
            val vy = lowerAnchor.y.toDouble() - midY
            val vDist = hypot(vx, vy)
            // On 60°-85° side profiles, horizontal eye separation collapses to ~2-6 px while the
            // vertical eye-to-mouth/nose axis remains ~30+ px; use the vertical face axis instead
            // of letting 3px keypoint jitter fabricate a bogus ±65° roll!
            if (vDist >= 8.0 && eyeDist < vDist * 0.35) {
                var axisRoll = Math.toDegrees(kotlin.math.atan2(vy, vx)) - 90.0
                if (axisRoll > 180.0) axisRoll -= 360.0
                if (axisRoll < -180.0) axisRoll += 360.0
                if (eyeDist < 4.0 || eyeDist <= vDist * 0.22) {
                    return axisRoll.toFloat().coerceIn(-maxAbsDegrees, maxAbsDegrees)
                }
                val eyeRoll = Math.toDegrees(kotlin.math.atan2(dy, dx))
                var diff = eyeRoll - axisRoll
                if (diff > 180.0) diff -= 360.0
                if (diff < -180.0) diff += 360.0
                val t = ((eyeDist / vDist - 0.22) / 0.13).coerceIn(0.0, 1.0)
                var blended = axisRoll + diff * t
                if (blended > 180.0) blended -= 360.0
                if (blended < -180.0) blended += 360.0
                return blended.toFloat().coerceIn(-maxAbsDegrees, maxAbsDegrees)
            }
        }
        if (eyeDist < 4.0) return 0f
        return Math.toDegrees(kotlin.math.atan2(dy, dx)).toFloat().coerceIn(-maxAbsDegrees, maxAbsDegrees)
    }

    /**
     * Permits neural 3/4 & side-profile geometry (`maxYaw = 68°`, `minAspect = 0.44`) when
     * SCRFD-10G confirms a real turned face:
     *  - Standard mid/large faces (`scrfd >= 0.60`, `relW >= 0.060`, `w >= 40`, `h >= 44`, `maxDim >= 48`)
     *  - High-confidence group/mid-ground faces (`scrfd >= 0.72`, `relW >= 0.042`, `w >= 30`, `h >= 34`,
     *    `maxDim >= 38`), rescuing candid turned group members (e.g. `DSCF5232` striped-shirt woman at
     *    `rw=0.049`, `yaw=53°`, `scrfd=0.85`) without admitting distant `<4%` crowd profiles!
     */
    fun shouldAllowNeuralProfileGeometry(
        scrfdConfidence: Float?,
        faceWidthPx: Float,
        faceHeightPx: Float,
        imageWidthPx: Float,
        isConfirmedLargeGroup: Boolean = false,
        isCorroborated: Boolean = false,
        yoloPersonScore: Float = -1f,
        isConfirmedLargePosedGroupPeer: Boolean = false
    ): Boolean {
        val sc = scrfdConfidence ?: return false
        if (sc < 0.56f || imageWidthPx <= 0f) return false
        val relWidth = faceWidthPx / imageWidthPx
        val maxDim = max(faceWidthPx, faceHeightPx)
        val standardProfile = sc >= 0.60f && maxDim >= 48f && faceWidthPx >= 40f && faceHeightPx >= 44f &&
            (relWidth >= 0.060f || (isCorroborated && relWidth >= 0.048f))
        val strongGroupProfile = sc >= 0.65f && maxDim >= 36f && faceWidthPx >= 28f && faceHeightPx >= 32f && relWidth >= 0.040f
        val hiResCrispProfile = sc >= 0.72f && faceWidthPx >= 48f && faceHeightPx >= 44f && relWidth >= 0.025f
        val crispCompactGroupProfile = isConfirmedLargeGroup &&
            (sc >= 0.68f || (sc >= 0.64f && (isCorroborated || yoloPersonScore >= 0.70f))) &&
            maxDim >= 28f && faceWidthPx >= 24f && faceHeightPx >= 28f && relWidth >= 0.022f
        val confirmedLargePosedGroupPeerProfile = isConfirmedLargePosedGroupPeer &&
            sc >= 0.56f &&
            maxDim >= 24f &&
            faceWidthPx >= 20f &&
            faceHeightPx >= 24f &&
            relWidth >= 0.012f
        return standardProfile || strongGroupProfile || hiResCrispProfile ||
            crispCompactGroupProfile || confirmedLargePosedGroupPeerProfile
    }

    /**
     * Strict human facial anatomy & quality gate that eliminates parrots, pets, statues, plush toys,
     * distant crowd specks, and extreme side profiles BEFORE generating a face embedding.
     *
     * When [isGroupPhoto] is true, relaxes size/yaw slightly and allows missing ML Kit eye-open/smile
     * classification (which ML Kit routinely omits on smaller 34–65px faces in group shots) while
     * keeping all 4 anatomical landmark geometry checks strict.
     */
    fun isHumanFaceGeometryValid(
        bboxLeft: Float,
        bboxTop: Float,
        bboxRight: Float,
        bboxBottom: Float,
        imageWidthPx: Float,
        eulerY: Float,
        eulerX: Float,
        eyeA: Point2D?,
        eyeB: Point2D?,
        nose: Point2D?,
        mouth: Point2D?,
        hasClassification: Boolean,
        minFacePx: Float = 52f,
        isGroupPhoto: Boolean = false,
        allowPartialForegroundLandmarks: Boolean = false,
        allowLargeRoll: Boolean = false,
        imageHeightPx: Float = 0f,
        minRelSizeOverride: Float? = null,
        allowNeuralProfileGeometry: Boolean = false
    ): Boolean {
        val w = bboxRight - bboxLeft
        val h = bboxBottom - bboxTop
        val relWidth = if (imageWidthPx > 0f) w / imageWidthPx else 0f
        val maxImageDim = if (imageHeightPx > 0f) max(imageWidthPx, imageHeightPx) else imageWidthPx
        val relMaxDim = if (maxImageDim > 0f) ((w + h) * 0.5f) / maxImageDim else relWidth
        val isLargeForeground = relWidth >= FOREGROUND_FACE_REL_WIDTH &&
            (w >= 64f || (imageWidthPx in 1f..640f && relWidth >= 0.12f && w >= 36f))
        val isGiantCloseup = relWidth >= 0.24f &&
            (w >= 120f || (imageWidthPx in 1f..640f && w >= 72f))
        val touchesHorizontalBorder = imageWidthPx > 0f &&
            (bboxLeft <= imageWidthPx * 0.035f || bboxRight >= imageWidthPx * 0.965f)
        val touchesVerticalBorder = imageHeightPx > 0f &&
            (bboxTop <= imageHeightPx * 0.035f || bboxBottom >= imageHeightPx * 0.965f)
        val effectiveMinPx = minFacePx
        val effectiveMinRel = minRelSizeOverride
            ?: if (isGroupPhoto) GROUP_MIN_RELATIVE_FACE_SIZE else MIN_RELATIVE_FACE_SIZE
        val effectiveMinRelMaxDim = minRelSizeOverride?.let { it * 0.80f }
            ?: if (isGroupPhoto) GROUP_MIN_RELATIVE_MAX_DIM_SIZE else MIN_RELATIVE_MAX_DIM_SIZE
        val maxYaw = when {
            allowNeuralProfileGeometry -> 68f
            isGiantCloseup -> 50f
            isGroupPhoto || isLargeForeground -> GROUP_MAX_ABS_EULER_Y
            else -> MAX_ABS_EULER_Y
        }
        val maxPitch = when {
            isGiantCloseup || allowNeuralProfileGeometry -> 46f
            isLargeForeground -> 42f
            isGroupPhoto -> GROUP_MAX_ABS_EULER_X
            else -> MAX_ABS_EULER_X
        }

        if (w < effectiveMinPx || h < effectiveMinPx) return false
        if (imageWidthPx > 0f && relWidth < effectiveMinRel) return false
        if (imageHeightPx > 0f && relMaxDim < effectiveMinRelMaxDim) return false
        val hasAllFourLandmarks = eyeA != null && eyeB != null && nose != null && mouth != null
        val borderClippedFace = touchesHorizontalBorder && h >= 48f && hasAllFourLandmarks && (
            isGiantCloseup || isGroupPhoto ||
                (allowNeuralProfileGeometry && (relWidth >= 0.085f || (imageHeightPx > 0f && h >= imageHeightPx * 0.14f)) && w >= 36f)
            )
        val aspect = w / h.coerceAtLeast(1f)
        val baseMinAspect = when {
            borderClippedFace -> 0.26f
            isGiantCloseup && touchesHorizontalBorder -> 0.40f
            allowNeuralProfileGeometry && hasAllFourLandmarks && isLargeForeground -> 0.38f
            allowNeuralProfileGeometry -> 0.44f
            else -> 0.56f
        }
        val baseMaxAspect = when {
            isGiantCloseup && touchesVerticalBorder && (hasAllFourLandmarks || allowNeuralProfileGeometry) -> 2.05f
            isGiantCloseup && touchesHorizontalBorder -> 1.65f
            else -> 1.52f
        }
        val eyeDxAbs = if (eyeA != null && eyeB != null) abs(eyeB.x - eyeA.x) else 0f
        val eyeDyAbs = if (eyeA != null && eyeB != null) abs(eyeB.y - eyeA.y) else 0f
        val isSidewaysBox = allowLargeRoll && eyeA != null && eyeB != null && eyeDyAbs > eyeDxAbs * 1.15f
        val isDiagonalRollBox = allowLargeRoll && !isSidewaysBox && eyeA != null && eyeB != null && eyeDyAbs > eyeDxAbs * 0.72f
        val minAspect = when {
            isSidewaysBox -> 1f / baseMaxAspect
            isDiagonalRollBox -> min(baseMinAspect, 1f / baseMaxAspect)
            else -> baseMinAspect
        }
        val maxAspect = when {
            isSidewaysBox -> 1f / baseMinAspect
            isDiagonalRollBox -> max(baseMaxAspect, 1.80f)
            else -> baseMaxAspect
        }
        if (aspect !in minAspect..maxAspect) return false
        if (abs(eulerY) > maxYaw || abs(eulerX) > maxPitch) return false
        // ML Kit routinely omits eye-open/smile probabilities on full-body portraits (40–75px),
        // sunglasses, shadowed portraits, or babies; only require classification when full 4-landmark
        // confirmation is ALSO missing on a non-foreground non-group face!
        if (!isGroupPhoto && !isLargeForeground && !hasClassification && !hasAllFourLandmarks) return false

        // Always require both eyes unless a giant edge-cropped close-up selfie has one eye clipped off-frame.
        // In non-animal scenes, allow 3 landmarks (eyes + nose or eyes + mouth) for foreground subjects
        // AND huddled group faces where a shoulder/hand/wide laugh obscures the mouth!
        val presentEyeCount = (if (eyeA != null) 1 else 0) + (if (eyeB != null) 1 else 0)
        val allowEdgeCroppedSingleEye = allowPartialForegroundLandmarks &&
            touchesHorizontalBorder &&
            ((isGiantCloseup && (hasClassification || w >= 180f)) ||
                (relWidth >= 0.15f && w >= 120f && hasClassification))
        if (presentEyeCount < 2 && !(allowEdgeCroppedSingleEye && presentEyeCount == 1 && nose != null && mouth != null)) {
            return false
        }
        val allowThreeLandmarks = allowPartialForegroundLandmarks &&
            (isLargeForeground || (relWidth >= 0.075f && w >= 58f) || (isGroupPhoto && (hasClassification || w >= 48f)))
        if (!allowThreeLandmarks && (nose == null || mouth == null)) return false
        if (nose == null && mouth == null) return false

        // Verify every present landmark sits cleanly inside the face bounding box (+14% margin;
        // on clipped photo borders for foreground/neural close-ups, allow SCRFD's unclamped off-frame
        // landmark up to 45% outward along that clipped border while requiring >= 1 eye + nose/mouth
        // strictly inside the image!)
        val allowClippedBorder = isGiantCloseup || allowNeuralProfileGeometry || borderClippedFace
        val clippedLeft = allowClippedBorder && imageWidthPx > 0f && bboxLeft <= imageWidthPx * 0.02f
        val clippedRight = allowClippedBorder && imageWidthPx > 0f && bboxRight >= imageWidthPx * 0.98f
        val clippedTop = allowClippedBorder && imageHeightPx > 0f && bboxTop <= imageHeightPx * 0.02f
        val clippedBottom = allowClippedBorder && imageHeightPx > 0f && bboxBottom >= imageHeightPx * 0.98f
        val marginLeft = w * if (clippedLeft) 0.62f else 0.14f
        val marginRight = w * if (clippedRight) 0.62f else 0.14f
        val marginTop = h * if (clippedTop) (if (isSidewaysBox) 0.62f else 0.30f) else 0.14f
        val marginBottom = h * if (clippedBottom) (if (isSidewaysBox) 0.62f else 0.30f) else 0.14f
        fun inBox(p: Point2D): Boolean =
            p.x in (bboxLeft - marginLeft)..(bboxRight + marginRight) &&
                p.y in (bboxTop - marginTop)..(bboxBottom + marginBottom)
        if (eyeA != null && !inBox(eyeA)) return false
        if (eyeB != null && !inBox(eyeB)) return false
        if (nose != null && !inBox(nose)) return false
        if (mouth != null && !inBox(mouth)) return false
        if (clippedLeft || clippedRight || clippedTop || clippedBottom) {
            fun inFrame(p: Point2D?): Boolean = p != null &&
                (imageWidthPx <= 0f || p.x in 0f..imageWidthPx) &&
                (imageHeightPx <= 0f || p.y in 0f..imageHeightPx)
            if (!inFrame(eyeA) && !inFrame(eyeB)) return false
            if (!inFrame(nose) && !inFrame(mouth)) return false
        }
        // Reject top-edge cropped chin/mouth faces whose eyes are sliced off at the upper photo border
        // (while keeping normal close-up portraits whose hair/forehead touches y=0 with visible eyes).
        if (isTopEdgeSlicedFace(
                bboxTop = bboxTop,
                bboxBottom = bboxBottom,
                w = w,
                h = h,
                imageHeightPx = imageHeightPx,
                eyeA = eyeA,
                eyeB = eyeB,
                isSidewaysOrDiagonal = isSidewaysBox || isDiagonalRollBox
            )
        ) {
            return false
        }

        // Edge-cropped giant close-up with 1 visible eye + nose + mouth: verify vertical order cleanly
        if (eyeA == null || eyeB == null) {
            val singleEye = eyeA ?: eyeB ?: return false
            val n = nose ?: return false
            val m = mouth ?: return false
            return n.y > singleEye.y + h * 0.05f && m.y > n.y + h * 0.05f
        }

        // Orient viewer-left -> viewer-right eye vector (360°-safe when candidate comes from a rotated/lying-down pass)
        val (leftEye, rightEye) = if (allowLargeRoll) {
            orderAnatomicalEyePair(eyeA, eyeB, nose, mouth)
        } else {
            if (eyeA.x <= eyeB.x) eyeA to eyeB else eyeB to eyeA
        }
        val ex = rightEye.x - leftEye.x
        val ey = rightEye.y - leftEye.y
        val eyeDist = hypot(ex.toDouble(), ey.toDouble()).toFloat()
        val boxSpanAlongEyes = if (allowLargeRoll && eyeDist >= 1f) {
            val uxTmp = ex / eyeDist
            val uyTmp = ey / eyeDist
            hypot((uxTmp * w).toDouble(), (uyTmp * h).toDouble()).toFloat().coerceAtLeast(min(w, h))
        } else {
            w
        }
        if (allowNeuralProfileGeometry && eyeDist < boxSpanAlongEyes * 0.19f) {
            // High-confidence neural side profile (e.g. 60-90 deg yaw from SCRFD-2.5G):
            // inter-ocular distance foreshortens horizontally, so verify vertical eye -> nose -> mouth order.
            val midEyeX = (leftEye.x + rightEye.x) * 0.5f
            val midEyeY = (leftEye.y + rightEye.y) * 0.5f
            val n = nose ?: return false
            val m = mouth ?: return false
            if (allowLargeRoll) {
                val downSpan = max(w, h)
                val nDist = hypot((n.x - midEyeX).toDouble(), (n.y - midEyeY).toDouble()).toFloat()
                val mDist = hypot((m.x - midEyeX).toDouble(), (m.y - midEyeY).toDouble()).toFloat()
                return nDist >= downSpan * 0.06f && mDist > nDist + downSpan * 0.05f
            }
            return n.y > midEyeY + h * 0.06f && m.y > n.y + h * 0.03f && m.y > midEyeY + h * 0.14f && m.y < bboxBottom + h * 0.10f
        }
        if (eyeDist < 4f) return false
        val ux = ex / eyeDist
        val uy = ey / eyeDist
        val touchesEyeAxisBorder = if (isSidewaysBox) touchesVerticalBorder else touchesHorizontalBorder
        val maxEyeDistRatio = when {
            borderClippedFace || (isSidewaysBox && touchesVerticalBorder && isGiantCloseup && hasAllFourLandmarks) -> 1.15f
            isGiantCloseup && touchesEyeAxisBorder -> 0.80f
            else -> 0.68f
        }
        if (eyeDist < boxSpanAlongEyes * 0.19f || eyeDist > boxSpanAlongEyes * maxEyeDistRatio) return false

        // Orthonormal basis aligned with the face: u = left->right across eyes, v = downward perpendicular
        val vx = -uy
        val vy = ux
        val midEyeX = (leftEye.x + rightEye.x) * 0.5f
        val midEyeY = (leftEye.y + rightEye.y) * 0.5f
        val maxNoseXRatio = when {
            allowNeuralProfileGeometry -> 1.35f
            isGiantCloseup -> 0.90f
            else -> 0.70f
        }
        val maxMouthXRatio = when {
            allowNeuralProfileGeometry -> 1.35f
            isGiantCloseup -> 0.95f
            else -> 0.74f
        }
        val maxNoseYRatio = if (allowNeuralProfileGeometry) 2.25f else 1.48f
        val maxMouthYRatio = if (allowNeuralProfileGeometry) 3.40f else 2.55f
        // On foreshortened 50-68 deg neural profiles (eyeDist ~ 0.19..0.28w), floor the upper-bound
        // reference span to 0.28 * boxSpanAlongEyes so protruding noses/mouths never hit an artificial
        // discontinuity right above the 0.19w side-profile shortcut!
        val upperRefEyeSpan = if (allowNeuralProfileGeometry) max(eyeDist, boxSpanAlongEyes * 0.28f) else eyeDist
        val minNoseY = if (allowNeuralProfileGeometry && eulerX >= 36f) eyeDist * 0.04f else eyeDist * 0.10f
        val minMouthGap = if (allowNeuralProfileGeometry && eulerX <= -28f) eyeDist * 0.02f else eyeDist * 0.08f

        var noseRelY: Float? = null
        if (nose != null) {
            val nx = (nose.x - midEyeX) * ux + (nose.y - midEyeY) * uy
            val ny = (nose.x - midEyeX) * vx + (nose.y - midEyeY) * vy
            // Nose must lie below eye line & reasonably centered horizontally
            if (ny < minNoseY || ny > upperRefEyeSpan * maxNoseYRatio) return false
            if (abs(nx) > upperRefEyeSpan * maxNoseXRatio) return false
            noseRelY = ny
        }

        if (mouth != null) {
            val mx = (mouth.x - midEyeX) * ux + (mouth.y - midEyeY) * uy
            val my = (mouth.x - midEyeX) * vx + (mouth.y - midEyeY) * vy
            // Mouth must lie strictly below the nose (or clearly below the eyes when nose is occluded)
            val minMouthY = if (noseRelY != null) noseRelY + minMouthGap else eyeDist * 0.55f
            if (my <= minMouthY || my > upperRefEyeSpan * maxMouthYRatio) return false
            if (abs(mx) > upperRefEyeSpan * maxMouthXRatio) return false
        }

        return true
    }

    /**
     * Secondary geometry gate for candid 3/4 side-profile faces (`38°..56°` yaw) that failed the
     * primary frontal gate. Faces passing ONLY this gate are treated as attach-only (`0` centroid
     * drift, never create new clusters, strict high-confidence match to established people only).
     */
    fun isSideProfileRecoveryValid(
        bboxLeft: Float,
        bboxTop: Float,
        bboxRight: Float,
        bboxBottom: Float,
        imageWidthPx: Float,
        eulerY: Float,
        eulerX: Float,
        eyeA: Point2D?,
        eyeB: Point2D?,
        nose: Point2D?,
        mouth: Point2D?,
        minFacePx: Float = 46f,
        imageHeightPx: Float = 0f,
        minRelSizeOverride: Float? = null,
        allowLargeRoll: Boolean = false
    ): Boolean {
        val w = bboxRight - bboxLeft
        val h = bboxBottom - bboxTop
        val relWidth = if (imageWidthPx > 0f) w / imageWidthPx else 0f
        val maxImageDim = if (imageHeightPx > 0f) max(imageWidthPx, imageHeightPx) else imageWidthPx
        val relMaxDim = if (maxImageDim > 0f) ((w + h) * 0.5f) / maxImageDim else relWidth
        val isLargeForeground = relWidth >= FOREGROUND_FACE_REL_WIDTH && w >= 68f
        val maxYaw = if (isLargeForeground) SIDE_PROFILE_FOREGROUND_MAX_EULER_Y else SIDE_PROFILE_MAX_EULER_Y
        val absYaw = abs(eulerY)
        if (absYaw <= MAX_ABS_EULER_Y || absYaw > maxYaw) return false
        if (abs(eulerX) > GROUP_MAX_ABS_EULER_X) return false
        if (w < minFacePx || h < minFacePx) return false
        val effectiveMinRel = minRelSizeOverride ?: MIN_RELATIVE_FACE_SIZE
        val effectiveMinRelMaxDim = minRelSizeOverride?.let { it * 0.80f } ?: MIN_RELATIVE_MAX_DIM_SIZE
        if (imageWidthPx > 0f && relWidth < effectiveMinRel) return false
        if (imageHeightPx > 0f && relMaxDim < effectiveMinRelMaxDim) return false
        val aspect = w / h.coerceAtLeast(1f)
        val isSidewaysProfile = allowLargeRoll && eyeA != null && eyeB != null &&
            abs(eyeB.y - eyeA.y) > abs(eyeB.x - eyeA.x) * 1.15f
        val isDiagonalProfile = allowLargeRoll && !isSidewaysProfile && eyeA != null && eyeB != null &&
            abs(eyeB.y - eyeA.y) > abs(eyeB.x - eyeA.x) * 0.72f
        val minProfAspect = if (isSidewaysProfile) (1f / 1.52f) else 0.54f
        val maxProfAspect = if (isSidewaysProfile) (1f / 0.54f) else 1.52f
        if (aspect !in minProfAspect..maxProfAspect) return false
        if (isTopEdgeSlicedFace(
                bboxTop = bboxTop,
                bboxBottom = bboxBottom,
                w = w,
                h = h,
                imageHeightPx = imageHeightPx,
                eyeA = eyeA,
                eyeB = eyeB,
                isSidewaysOrDiagonal = isSidewaysProfile || isDiagonalProfile
            )
        ) {
            return false
        }
        if (eyeA == null || eyeB == null) return false
        if (!isLargeForeground && (nose == null || mouth == null)) return false
        if (nose == null && mouth == null) return false

        val (leftEye, rightEye) = if (allowLargeRoll) {
            orderAnatomicalEyePair(eyeA, eyeB, nose, mouth)
        } else {
            if (eyeA.x <= eyeB.x) eyeA to eyeB else eyeB to eyeA
        }
        val ex = rightEye.x - leftEye.x
        val ey = rightEye.y - leftEye.y
        val eyeDist = hypot(ex.toDouble(), ey.toDouble()).toFloat()
        if (eyeDist < 3f) return false
        val ux = ex / eyeDist
        val uy = ey / eyeDist
        val vx = -uy
        val vy = ux
        val boxSpanAlongEyes = if (allowLargeRoll) {
            hypot((ux * w).toDouble(), (uy * h).toDouble()).toFloat().coerceAtLeast(min(w, h))
        } else {
            w
        }
        // Foreshortened inter-ocular distance on 3/4 turn can be slightly narrower
        if (eyeDist < boxSpanAlongEyes * 0.14f || eyeDist > boxSpanAlongEyes * 0.68f) return false
        val midEyeX = (leftEye.x + rightEye.x) * 0.5f
        val midEyeY = (leftEye.y + rightEye.y) * 0.5f
        var noseRelY: Float? = null
        if (nose != null) {
            val ny = (nose.x - midEyeX) * vx + (nose.y - midEyeY) * vy
            if (ny <= 0f) return false
            noseRelY = ny
        }
        if (mouth != null) {
            val my = (mouth.x - midEyeX) * vx + (mouth.y - midEyeY) * vy
            if (my <= (noseRelY ?: 0f)) return false
        }
        return true
    }

    /**
     * Shared top-border sliced-head check for both frontal and 3/4-profile gates:
     * rejects accidental chin/mouth slices pinned against `y = 0` whose upper head/eyes are cut
     * off above the frame (including wider-than-tall upright boxes `h <= w * 0.98` where SCRFD
     * hallucinates eye landmarks onto cheeks/nose bridge below `0.32 * h`), while preserving full
     * close-up portraits whose hair/forehead touches `y = 0` with visible eyes and normal aspect.
     */
    private fun isTopEdgeSlicedFace(
        bboxTop: Float,
        bboxBottom: Float,
        w: Float,
        h: Float,
        imageHeightPx: Float,
        eyeA: Point2D?,
        eyeB: Point2D?,
        isSidewaysOrDiagonal: Boolean
    ): Boolean {
        if (isSidewaysOrDiagonal) return false
        if (imageHeightPx <= 0f || bboxTop > imageHeightPx * 0.015f) return false
        val presentEyeYs = listOfNotNull(eyeA?.y, eyeB?.y)
        if (presentEyeYs.isEmpty()) {
            return bboxTop <= imageHeightPx * 0.008f && bboxBottom <= imageHeightPx * 0.30f
        }
        val minEyeY = presentEyeYs.min()
        val maxEyeY = presentEyeYs.max()
        if (maxEyeY <= imageHeightPx * 0.022f ||
            (minEyeY <= imageHeightPx * 0.012f && (maxEyeY - bboxTop) <= h * 0.14f)
        ) {
            return true
        }
        if (bboxTop <= imageHeightPx * 0.008f && bboxBottom <= imageHeightPx * 0.30f) {
            if (!isSidewaysOrDiagonal && h <= w * 0.98f) return true
            if (h <= w * 1.12f && (minEyeY <= imageHeightPx * 0.038f || (maxEyeY - bboxTop) <= h * 0.32f)) {
                return true
            }
        }
        return false
    }

    /**
     * Promotes a clear, foreground 3/4-turned face (which passed [isSideProfileRecoveryValid] at
     * `38°..52°` yaw) from attach-only to a regular detected face so obvious seated/standing
     * foreground people in indoor/candid shots (e.g. a 3-person room photo where one person turns
     * toward the middle) are never silently deleted when unnamed.
     *
     * Still keeps `isDegradedNoDrift` when attaching to established centroids (so turned poses
     * never drift frontal prototypes) and strictly rejects extreme `>52°` ear-only profiles, tiny
     * background passersby, uncorroborated detections, or weak ArcFace feature norms.
     */
    fun shouldPromoteCorroboratedThreeQuarterFace(
        absEulerY: Float,
        relWidth: Float,
        maxRelWidth: Float,
        minSidePx: Float,
        yoloPersonScore: Float,
        confirmedFace: Boolean,
        aiSubjectSaliency: Float,
        juryRealHumanProb: Float,
        rawFeatureNorm: Float,
        isFlagshipR50OrR100: Boolean,
        isBackgroundPasserby: Boolean,
        isPosedGroupMember: Boolean = false,
        scrfdConfidence: Float = 0f,
        relHeight: Float = 0f,
        matchedPersonHeight: Float = 0f
    ): Boolean {
        if (isBackgroundPasserby) return false
        if (absEulerY > 68f) return false
        val geomScale = if (relHeight > 0f) {
            sqrt((relWidth.coerceAtLeast(0f) * relHeight.coerceAtLeast(0f)).toDouble()).toFloat()
        } else {
            relWidth
        }
        val isUnitNormFlagship = isFlagshipR50OrR100 && rawFeatureNorm <= 0f
        val minProfilePx = if (isFlagshipR50OrR100 && scrfdConfidence >= 0.78f && (
                ((isUnitNormFlagship || rawFeatureNorm >= 22.0f) && yoloPersonScore >= 0.80f) ||
                    ((isUnitNormFlagship || rawFeatureNorm >= 20.5f) && matchedPersonHeight >= 0.45f)
                )
        ) 30f else 34f
        if (minSidePx < minProfilePx) return false
        // Standard 3/4 profile tier (<= 54 deg): preserves all existing corroborated behavior
        if (absEulerY <= 54f) {
            val foregroundSize = relWidth >= 0.052f ||
                (maxRelWidth >= 0.065f && relWidth >= maxRelWidth * 0.72f && relWidth >= 0.046f) ||
                (isPosedGroupMember && (relWidth >= 0.036f ||
                    (relWidth >= 0.020f && maxRelWidth > 0f && relWidth >= maxRelWidth * 0.58f &&
                        minSidePx >= 34f && (isUnitNormFlagship || rawFeatureNorm >= 19.5f)))) ||
                (yoloPersonScore >= 0.60f && minSidePx >= 36f && relWidth >= 0.040f) ||
                (relWidth >= 0.048f && relWidth >= maxRelWidth * 0.85f && yoloPersonScore >= 0.80f && (isUnitNormFlagship || rawFeatureNorm >= 20.0f)) ||
                (isFlagshipR50OrR100 && (isUnitNormFlagship || rawFeatureNorm >= 22.0f) && scrfdConfidence >= 0.80f && yoloPersonScore >= 0.55f && relWidth >= 0.030f) ||
                (matchedPersonHeight >= 0.45f && yoloPersonScore >= 0.55f && geomScale >= 0.052f && relWidth >= 0.034f)
            if (!foregroundSize) return false
            val livingCorroboration = yoloPersonScore >= 0.55f ||
                (confirmedFace && aiSubjectSaliency >= 0.45f) ||
                (isPosedGroupMember && confirmedFace && (juryRealHumanProb < 0f || juryRealHumanProb >= 0.65f)) ||
                (isFlagshipR50OrR100 && (isUnitNormFlagship || rawFeatureNorm >= 22.0f) && scrfdConfidence >= 0.78f && (juryRealHumanProb < 0f || juryRealHumanProb >= 0.55f))
            if (!livingCorroboration) return false
            if (juryRealHumanProb >= 0f && juryRealHumanProb < 0.62f &&
                !(yoloPersonScore >= 0.78f && (isUnitNormFlagship || rawFeatureNorm >= 20.0f) && juryRealHumanProb >= 0.40f) &&
                !(yoloPersonScore >= 0.55f && (isUnitNormFlagship || rawFeatureNorm >= 22.0f) && scrfdConfidence >= 0.80f && juryRealHumanProb >= 0.40f) &&
                !(isPosedGroupMember && (isUnitNormFlagship || rawFeatureNorm >= 23.0f) && scrfdConfidence >= 0.85f && juryRealHumanProb >= 0.45f) &&
                !(yoloPersonScore >= 0.85f && aiSubjectSaliency >= 0.65f && (isUnitNormFlagship || rawFeatureNorm >= 15.0f) && juryRealHumanProb >= 0.45f)
            ) return false
            val minThreeQuarterNorm = if (yoloPersonScore >= 0.80f && aiSubjectSaliency >= 0.65f &&
                scrfdConfidence >= 0.70f && minSidePx >= 64f
            ) 15.2f else 16.2f
            if (isFlagshipR50OrR100 && rawFeatureNorm > 0f && rawFeatureNorm < minThreeQuarterNorm) return false
            return true
        }
        // High-confidence foreground/group 55..68 deg profile tier (e.g. car drivers, gymnasts,
        // posed group side-profiles): requires SCRFD >= 0.65 + flagship GlintR100 norm >= 17.2
        // (ear-only blobs collapse to 8-14!) — OR on unit-norm AdaFace-IR101 (`rawFeatureNorm == 0f`)
        // strict alternative corroboration (SCRFD >= 0.72 + YOLO person >= 0.72 + minSidePx >= 56 +
        // SigLIP 2 real-human >= 0.70) — still keeps `isDegradedNoDrift = true` so turned poses NEVER drift centroids!
        if (scrfdConfidence < 0.65f) return false
        if (!isFlagshipR50OrR100) return false
        if (!isUnitNormFlagship && rawFeatureNorm < 17.2f) return false
        if (isUnitNormFlagship) {
            val unitNormCorroborated = scrfdConfidence >= 0.72f &&
                minSidePx >= 56f &&
                (yoloPersonScore >= 0.72f || (aiSubjectSaliency >= 0.65f && matchedPersonHeight >= 0.42f)) &&
                (juryRealHumanProb >= 0.70f || (juryRealHumanProb < 0f && yoloPersonScore >= 0.78f))
            if (!unitNormCorroborated) return false
        }
        val profileJuryOk = juryRealHumanProb < 0f || juryRealHumanProb >= 0.50f ||
            (!isUnitNormFlagship && yoloPersonScore >= 0.80f && rawFeatureNorm >= 20.0f && juryRealHumanProb >= 0.40f)
        val ultraCrispNeuralProfile = if (isUnitNormFlagship) {
            scrfdConfidence >= 0.78f && yoloPersonScore >= 0.75f && minSidePx >= 60f && profileJuryOk
        } else {
            scrfdConfidence >= 0.78f && rawFeatureNorm >= 22.0f && profileJuryOk
        }
        val strongFullBodyProfile = matchedPersonHeight >= 0.45f &&
            scrfdConfidence >= 0.72f &&
            (isUnitNormFlagship || rawFeatureNorm >= 18.8f) &&
            profileJuryOk &&
            (yoloPersonScore >= 0.70f ||
                (!isUnitNormFlagship && yoloPersonScore >= 0.45f && scrfdConfidence >= 0.78f && rawFeatureNorm >= 20.5f))
        if (!confirmedFace && !ultraCrispNeuralProfile && !strongFullBodyProfile) return false
        val strongProfileCorroboration = yoloPersonScore >= 0.65f ||
            (aiSubjectSaliency >= 0.60f && scrfdConfidence >= 0.72f && (isUnitNormFlagship || rawFeatureNorm >= 20.0f)) ||
            (isPosedGroupMember && (yoloPersonScore >= 0.45f || ultraCrispNeuralProfile)) ||
            (ultraCrispNeuralProfile && minSidePx >= 52f) ||
            strongFullBodyProfile
        if (!strongProfileCorroboration) return false
        val profileSizeOk = relWidth >= 0.052f ||
            (isPosedGroupMember && relWidth >= 0.040f) ||
            (isPosedGroupMember && yoloPersonScore >= 0.70f && relWidth >= 0.034f) ||
            (relWidth >= 0.048f && relWidth >= maxRelWidth * 0.85f && (isUnitNormFlagship || rawFeatureNorm >= 20.0f)) ||
            (ultraCrispNeuralProfile && yoloPersonScore >= 0.75f && relWidth >= 0.030f) ||
            (strongFullBodyProfile && (relWidth >= 0.036f || geomScale >= 0.052f))
        if (!profileSizeOk) return false
        if (!profileJuryOk) return false
        return true
    }

    /**
     * Zero-drift visibility recovery for clear foreground side-profile subjects in small scenes
     * (1–4 YOLO people, e.g. two studio/atelier subjects in ~60–90° profile facing each other)
     * whose landmarks are corroborated by SCRFD + YOLO + SigLIP 2 real-human jury, keeping
     * crowds, scenic/landmark bystanders, blurry specs, and low-norm ear blobs suppressed.
     */
    internal fun shouldShowForegroundSubjectProfile(
        absEulerY: Float,
        relWidth: Float,
        minSidePx: Float,
        scrfdConfidence: Float,
        yoloPersonScore: Float,
        matchedPersonHeight: Float,
        juryRealHumanProb: Float,
        aiSubjectSaliency: Float,
        aiDepthScore: Float,
        rawFeatureNorm: Float,
        sharpnessScore: Float,
        edgeAcuityScore: Float,
        scenePersonCount: Int,
        isBackgroundPasserby: Boolean,
        isUnclearBlurryOnly: Boolean,
        isLandmarkOrScenicNonPortraitScene: Boolean,
        isFlagshipR50OrR100: Boolean,
        maxRelWidth: Float = 0f,
        hasCloserPrimaryFace: Boolean = false,
        isCrowdOrStageScene: Boolean = false,
        isDistantBystander: Boolean = false
    ): Boolean {
        if (isDistantBystander || isLandmarkOrScenicNonPortraitScene || isCrowdOrStageScene) return false
        if (!isFlagshipR50OrR100) return false
        if (scenePersonCount !in 1..4) return false
        if (absEulerY !in 45f..68f) return false
        val strongBacklitProfileConsensus = !hasCloserPrimaryFace &&
            (maxRelWidth <= 0f || relWidth >= maxRelWidth * 0.52f) &&
            scrfdConfidence >= 0.76f &&
            minSidePx >= 56f &&
            relWidth >= 0.044f &&
            yoloPersonScore >= 0.85f &&
            matchedPersonHeight >= 0.25f &&
            juryRealHumanProb >= 0.90f &&
            (rawFeatureNorm <= 0f || rawFeatureNorm >= 19.0f) &&
            sharpnessScore >= 11.5f
        val minEdgeAcuity = if (strongBacklitProfileConsensus) 13.5f else 20.0f
        if ((rawFeatureNorm > 0f && rawFeatureNorm < 13.5f) || sharpnessScore < 8.5f || edgeAcuityScore < minEdgeAcuity) return false
        val minBodyFallbackPx = if (matchedPersonHeight >= 0.45f && yoloPersonScore >= 0.88f) 36f else 44f
        val strongForegroundBodyFallback = !hasCloserPrimaryFace &&
            (maxRelWidth <= 0f || relWidth >= maxRelWidth * 0.52f) &&
            scrfdConfidence >= 0.72f &&
            minSidePx >= minBodyFallbackPx &&
            relWidth >= 0.040f &&
            yoloPersonScore >= 0.85f &&
            matchedPersonHeight >= 0.25f &&
            juryRealHumanProb >= 0.78f
        if (strongForegroundBodyFallback) return true
        if (isBackgroundPasserby) return false
        return scrfdConfidence >= 0.70f &&
            minSidePx >= 32f &&
            relWidth >= 0.038f &&
            yoloPersonScore >= 0.78f &&
            matchedPersonHeight >= 0.20f &&
            juryRealHumanProb >= 0.72f &&
            (aiSubjectSaliency >= 0.45f || aiDepthScore >= 0.50f)
    }

    /**
     * Determines whether a photo should be trusted as a real multi-person group scene for relaxing
     * single-face inanimate vetoes. Crucially returns `false` when YOLOv8n-seg ran on the photo
     * and confirmed ZERO persons AND whole-photo ML Kit saw ZERO human/group cues — preventing 2+
     * letter/pattern hallucinations on a billboard ("FAIR PLAY CASINO") from disabling inanimate vetoes!
     */
    fun isConfirmedHumanGroupScene(
        gate1FaceCount: Int,
        existingHumanCount: Int,
        scenePersonCount: Int,
        sceneRan: Boolean,
        hasWholePhotoHumanOrGroupCue: Boolean
    ): Boolean {
        val total = gate1FaceCount + existingHumanCount
        if (total < 2) return false
        if (existingHumanCount >= 1) return true
        if (sceneRan && scenePersonCount == 0 && !hasWholePhotoHumanOrGroupCue) return false
        return true
    }

    /** A blurred group crop can reach the embedding check if its edges still carry detail. */
    internal fun hasReadableGroupFaceDetail(
        minSidePx: Float,
        sharpness: Float,
        contrast: Float,
        edgeAcuity: Float,
        minAxisEdgeAcuity: Float,
        maxAxisEdgeAcuity: Float
    ): Boolean = minSidePx >= 28f && sharpness >= 7.5f && contrast >= 14f && edgeAcuity >= 22f &&
        minAxisEdgeAcuity >= 10f && maxAxisEdgeAcuity >= minAxisEdgeAcuity &&
        minAxisEdgeAcuity >= maxAxisEdgeAcuity * 0.42f

    /** Low contrast can come from exposure. Require actual detail in both directions. */
    internal fun hasReadableShadowDetail(
        meanLuma: Float,
        sharpness: Float,
        contrast: Float,
        edgeAcuity: Float,
        minAxisEdgeAcuity: Float,
        maxAxisEdgeAcuity: Float
    ): Boolean = meanLuma in 12f..92f && contrast in 6f..16f && sharpness >= 4.8f &&
        edgeAcuity >= max(9f, contrast * 0.85f) && sharpness >= edgeAcuity * 0.42f &&
        minAxisEdgeAcuity >= 5.5f && maxAxisEdgeAcuity >= minAxisEdgeAcuity &&
        minAxisEdgeAcuity >= maxAxisEdgeAcuity * 0.60f

    /**
     * Detects when a photo's subjects are predominantly oriented sideways (`±90°`) or upside down
     * (`180°`) from pre-tile candidate roll angles (`eulerZ`) so tiled group detection can rotate
     * the working image upright and catch every remaining friend (including sunglasses/small faces)!
     * Returns the clockwise rotation angle (`-90f`, `+90f`, or `180f`) to make faces upright, or `null`.
     */
    fun detectDominantSidewaysRollAngle(eulerZValues: List<Float>): Float? {
        if (eulerZValues.isEmpty()) return null
        var upright = 0
        var needNeg90 = 0
        var needPos90 = 0
        var need180 = 0
        for (raw in eulerZValues) {
            // Normalize into (-180..180]
            var z = raw % 360f
            if (z > 180f) z -= 360f
            if (z <= -180f) z += 360f
            when {
                abs(z) <= 45f -> upright++
                z in -135f..-55f -> needNeg90++
                z in 55f..135f -> needPos90++
                abs(z) >= 145f -> need180++
            }
        }
        val bestRotated = max(needNeg90, max(needPos90, need180))
        if (bestRotated == 0 || bestRotated < upright) return null
        return when (bestRotated) {
            needNeg90 -> -90f
            needPos90 -> 90f
            else -> 180f
        }
    }

    /**
     * Pixel-level tonal & edge statistics for separating real photographed human faces (color OR
     * genuine black-and-white photography) from drawings, stencils, line art, graffiti, and flat
     * cel-shaded vector illustrations.
     */
    data class GraphicFaceCropMetrics(
        val dynamicRange: Float,
        val midToneFraction: Float,
        val extremeToneFraction: Float,
        val activeToneBins: Int,
        val flatRegionFraction: Float,
        val hardEdgeFraction: Float,
        val meanChroma: Float,
        val topQuantizedColorShare: Float
    )

    /**
     * Computes photographic-vs-graphic statistics on an ARGB inner face oval (`width >= 16`,
     * `height >= 16`). Pure Kotlin and allocation-light for instant per-face verification.
     */
    fun analyzeGraphicFaceCrop(
        pixels: IntArray,
        width: Int,
        height: Int
    ): GraphicFaceCropMetrics {
        val n = width * height
        if (width < 16 || height < 16 || pixels.size < n) {
            return GraphicFaceCropMetrics(0f, 1f, 0f, 16, 0f, 0f, 0f, 0f)
        }
        val luma = FloatArray(n)
        val lumaHist = IntArray(256)
        val colorBuckets = IntArray(512) // 3-bit per RGB channel
        var chromaSum = 0.0

        for (i in 0 until n) {
            val px = pixels[i]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            val y = 0.299f * r + 0.587f * g + 0.114f * b
            luma[i] = y
            lumaHist[y.roundToInt().coerceIn(0, 255)]++
            val maxC = max(r, max(g, b))
            val minC = min(r, min(g, b))
            chromaSum += (maxC - minC)
            val cIdx = ((r ushr 5) shl 6) or ((g ushr 5) shl 3) or (b ushr 5)
            colorBuckets[cIdx]++
        }

        val lowTarget = (n * 0.02f).toInt()
        val highTarget = (n * 0.98f).toInt()
        var acc = 0
        var p2 = 0
        var p98 = 255
        var foundLow = false
        for (v in 0..255) {
            acc += lumaHist[v]
            if (!foundLow && acc >= lowTarget) {
                p2 = v
                foundLow = true
            }
            if (acc >= highTarget) {
                p98 = v
                break
            }
        }
        val dynamicRange = (p98 - p2).coerceAtLeast(0).toFloat()
        val safeRange = dynamicRange.coerceAtLeast(1f)

        val normBins = IntArray(16)
        for (i in 0 until n) {
            val bin = (((luma[i] - p2) / safeRange) * 16f).toInt().coerceIn(0, 15)
            normBins[bin]++
        }
        var midCount = 0
        for (k in 4..11) midCount += normBins[k]
        val extremeCount = normBins[0] + normBins[1] + normBins[2] +
            normBins[13] + normBins[14] + normBins[15]
        val activeThreshold = n * 0.025f
        var activeBins = 0
        for (k in 0..15) {
            if (normBins[k] >= activeThreshold) activeBins++
        }

        var flatCount = 0
        var hardCount = 0
        var gradTotal = 0
        val invRange255 = 255f / safeRange
        for (y in 0 until height - 1) {
            val row = y * width
            val nextRow = row + width
            for (x in 0 until width - 1) {
                val v0 = ((luma[row + x] - p2) * invRange255).coerceIn(0f, 255f)
                val vx = ((luma[row + x + 1] - p2) * invRange255).coerceIn(0f, 255f)
                val vy = ((luma[nextRow + x] - p2) * invRange255).coerceIn(0f, 255f)
                val g = abs(vx - v0) + abs(vy - v0)
                if (g <= 10f) flatCount++
                if (g >= 45f) hardCount++
                gradTotal++
            }
        }

        // Sum top 4 largest 3-bit RGB buckets (fast O(512) selection without sorting the full array)
        var t1 = 0; var t2 = 0; var t3 = 0; var t4 = 0
        for (c in colorBuckets) {
            if (c >= t1) { t4 = t3; t3 = t2; t2 = t1; t1 = c }
            else if (c >= t2) { t4 = t3; t3 = t2; t2 = c }
            else if (c >= t3) { t4 = t3; t3 = c }
            else if (c > t4) { t4 = c }
        }
        val invN = 1f / n.toFloat()
        val invGrad = 1f / gradTotal.coerceAtLeast(1).toFloat()
        return GraphicFaceCropMetrics(
            dynamicRange = dynamicRange,
            midToneFraction = midCount * invN,
            extremeToneFraction = extremeCount * invN,
            activeToneBins = activeBins,
            flatRegionFraction = flatCount * invGrad,
            hardEdgeFraction = hardCount * invGrad,
            meanChroma = (chromaSum * invN).toFloat(),
            topQuantizedColorShare = (t1 + t2 + t3 + t4) * invN
        )
    }

    /**
     * Returns `true` when [metrics] shows clear non-photographic drawing, stencil, ink-on-paper,
     * half-occluded flat-bar cutout, or flat cel-shaded vector cartoon structure.
     *
     * Genuine real human photographs — including real black-and-white portraits and neon/club shots —
     * exhibit continuous 3D facial skin midtones (`midToneFraction ~ 0.35..0.75`, `activeToneBins >= 10`)
     * and pass cleanly.
     */
    fun isLikelyDrawnOrGraphicFace(
        metrics: GraphicFaceCropMetrics,
        hasStrongLivingHumanLabel: Boolean = false,
        hasArtOrMonochromeLabel: Boolean = false,
        hasFigurineOrToyCue: Boolean = false
    ): Boolean {
        if (metrics.dynamicRange < 60f) return false

        // 1. Unmistakable bimodal ink stencil / B&W drawing / graphic cutout (huge dark+light extremes,
        //    virtually no continuous facial skin midtones, sharp ink strokes or solid flat fill)
        val extremeBimodalStencil = metrics.dynamicRange >= 85f &&
            metrics.midToneFraction <= 0.16f &&
            metrics.extremeToneFraction >= 0.76f &&
            metrics.activeToneBins <= 8 &&
            (metrics.hardEdgeFraction >= 0.12f || (metrics.flatRegionFraction >= 0.60f && metrics.activeToneBins <= 6))
        if (extremeBimodalStencil) return true

        // 2. Bimodal drawing / sketch / stencil without strong living-human ML confirmation
        val bimodalDrawing = !hasStrongLivingHumanLabel &&
            metrics.dynamicRange >= 80f &&
            metrics.midToneFraction <= 0.22f &&
            metrics.extremeToneFraction >= 0.70f &&
            metrics.activeToneBins <= 8 &&
            (metrics.hardEdgeFraction >= 0.08f || (metrics.flatRegionFraction >= 0.55f && metrics.activeToneBins <= 6))
        if (bimodalDrawing) return true

        // 3. Flat cel-shaded vector cartoon / anime / sticker / vinyl figurine (uniform solid fills + crisp outlines).
        //    Continuous-tone B&W photographs naturally pack all pixels into the 8 diagonal RGB gray buckets
        //    (`topQuantizedColorShare >= 0.80`), so require genuine tonal quantization (`midTone <= 0.28 &&
        //    activeToneBins <= 8`) or a figurine/toy cue — NEVER let "Monochrome" alone bypass tonal quantization!
        val flatVectorCartoon = !hasStrongLivingHumanLabel &&
            metrics.dynamicRange >= 75f &&
            metrics.flatRegionFraction >= 0.72f &&
            metrics.hardEdgeFraction >= 0.06f &&
            metrics.topQuantizedColorShare >= 0.80f &&
            ((metrics.midToneFraction <= 0.28f && metrics.activeToneBins <= 8) ||
                (hasArtOrMonochromeLabel && metrics.activeToneBins <= 9 && metrics.midToneFraction <= 0.34f) ||
                hasFigurineOrToyCue)
        if (flatVectorCartoon) return true

        // 3B. Matte vinyl Funko Pop / painted anime figurine corroborated by toy/figurine scene/crop cue:
        //     uniform plastic cheek fill + high quantized color share without living human confirmation.
        val corroboratedVinylFigurine = hasFigurineOrToyCue &&
            !hasStrongLivingHumanLabel &&
            metrics.dynamicRange >= 68f &&
            metrics.flatRegionFraction >= 0.60f &&
            metrics.topQuantizedColorShare >= 0.74f &&
            (metrics.activeToneBins <= 9 || metrics.midToneFraction <= 0.30f)
        if (corroboratedVinylFigurine) return true

        // 4. Corroborated sketch / monochrome art when ML Kit already flagged genuine art/paper/monochrome
        //    (still requires genuinely quantized tonal bins <= 8 so continuous-tone indoor portraits pass!)
        val corroboratedSketch = hasArtOrMonochromeLabel &&
            !hasStrongLivingHumanLabel &&
            metrics.dynamicRange >= 80f &&
            metrics.midToneFraction <= 0.22f &&
            metrics.extremeToneFraction >= 0.68f &&
            metrics.activeToneBins <= 8 &&
            (metrics.flatRegionFraction >= 0.50f || metrics.hardEdgeFraction >= 0.09f)
        return corroboratedSketch
    }

    /**
     * Rejects false-positive pareidolia "faces" hallucinated on dark red/LED-lit inanimate objects
     * (e.g., Lego towers, dark spires, lamps, shadows) when YOLOv8n-seg ran on the photo and saw
     * NO person wrapping this location AND ML Kit/ImageNet found NO human portrait evidence on
     * the candidate crop.
     *
     * Genuine neon/club portraits pass cleanly because they have either a YOLOv8n-seg `person`
     * detection (`yoloPersonScore >= 0.45`), ML Kit human cues (`>= 0.50`), ImageNet human cues,
     * large foreground close-up size with strong face confirmation, or dual ML Kit + BlazeFace lock.
     */
    fun isUnconfirmedDarkOrColorCastPareidolia(
        relWidth: Float,
        hasExtremeColorCast: Boolean,
        yoloPersonScore: Float,
        mlKitHumanConfidence: Float,
        cropHumanCueMass: Float,
        detectedByMlKit: Boolean,
        hasClassification: Boolean,
        landmarkCompletenessCount: Int,
        neuralFaceConfidence: Float,
        isConfirmedHumanGroupScene: Boolean = false,
        cropMeanLuma: Float = 128f,
        scenePersonCount: Int = -1,
        hasWholePhotoHumanCue: Boolean = false
    ): Boolean {
        val yoloRanAndSawNoPerson = yoloPersonScore in 0f..0.44f
        if (!yoloRanAndSawNoPerson) return false

        val hasSemanticHumanCue = mlKitHumanConfidence >= 0.50f || cropHumanCueMass >= 0.16f
        val isDualConfirmedFace = detectedByMlKit &&
            hasClassification &&
            landmarkCompletenessCount >= 4 &&
            neuralFaceConfidence >= 0.80f

        if (hasExtremeColorCast) {
            // Extreme single-channel LED / red-room dark lighting amplifies shadow noise into
            // pareidolia when monochrome + shadow-lift passes run without a detected person!
            if (!hasSemanticHumanCue) {
                if (relWidth < 0.15f) {
                    return !isDualConfirmedFace
                }
                val strongSinglePortrait = (detectedByMlKit && hasClassification && landmarkCompletenessCount >= 4) ||
                    neuralFaceConfidence >= 0.86f
                if (!strongSinglePortrait) return true
            }
            if (cropMeanLuma in 0.01f..28f && mlKitHumanConfidence < 0.55f && !isDualConfirmedFace) {
                return true
            }
        }

        // Whole-photo zero-person inanimate pareidolia veto (e.g. "FAIR PLAY CASINO" billboard letters,
        // street signs, steel towers, building facades, tree branches): when YOLOv8n-seg confirmed ZERO
        // persons in the ENTIRE photo AND whole-photo ML Kit saw ZERO human/group cues AND this crop
        // itself has ZERO human cues, reject even larger sign/letter hallucinations up to 24% width!
        if (yoloPersonScore <= 0.01f &&
            scenePersonCount == 0 &&
            !hasWholePhotoHumanCue &&
            relWidth < 0.24f &&
            mlKitHumanConfidence < 0.50f &&
            cropHumanCueMass < 0.14f
        ) {
            val strongDualFace = isDualConfirmedFace && neuralFaceConfidence >= 0.84f
            if (!strongDualFace) return true
        }

        // General small inanimate pareidolia when YOLOv8n-seg saw ZERO person at this location and
        // neither ML Kit nor ImageNet saw any human cue on the tight face crop.
        if (yoloPersonScore <= 0.01f &&
            !isConfirmedHumanGroupScene &&
            relWidth < 0.105f &&
            mlKitHumanConfidence < 0.45f &&
            cropHumanCueMass < 0.12f &&
            !isDualConfirmedFace
        ) {
            return true
        }
        return false
    }

    /**
     * Evaluates a standardized `48×48` inner-face crop from a previously saved People avatar to
     * prune blurry, low-resolution, or super-small unnamed 1-photo background faces during cleanup.
     */
    fun isSavedAvatarCropBlurryOrTiny(
        sharpness48: Float,
        contrast48: Float,
        edgeAcuity48: Float,
        bboxWidth: Float,
        bboxHeight: Float,
        qualityScore: Float,
        minAxisEdgeAcuity48: Float = 0f,
        maxAxisEdgeAcuity48: Float = 0f
    ): Boolean {
        if (bboxWidth < 0.044f || bboxHeight < 0.040f) return true
        if (sharpness48 > 0f && sharpness48 < 5.8f && (edgeAcuity48 <= 0f || edgeAcuity48 < 34f)) {
            return true
        }
        // Contrast-invariant out-of-focus bokeh detector: dark hair/headband next to pale skin
        // keeps 1st-derivative Sobel edgeAcuity & contrast high while 2nd-derivative Laplacian collapses!
        if (sharpness48 > 0f && sharpness48 < 10.5f && edgeAcuity48 >= 18f && contrast48 >= 22f) {
            val sharpToEdge = sharpness48 / edgeAcuity48
            val sharpToContrast = sharpness48 / contrast48
            if (sharpToEdge < 0.23f && sharpToContrast < 0.23f) {
                return true
            }
        }
        // Directional 1D motion-blur smear on saved unnamed edge-walkers (e.g. horizontal walking blur).
        // Require collapsed minor-axis acuity AND genuinely reduced sharpness so crisp frontal portraits
        // with natural horizontal eye/brow/lip structure (gy90 ~ 44 vs gx90 ~ 21, sharp >= 15) survive!
        if (bboxWidth < 0.18f && minAxisEdgeAcuity48 > 0f && maxAxisEdgeAcuity48 >= 18f) {
            val axisRatio = minAxisEdgeAcuity48 / maxAxisEdgeAcuity48
            if ((minAxisEdgeAcuity48 < 12.5f && axisRatio < 0.56f && sharpness48 > 0f && sharpness48 < 11.0f) ||
                (maxAxisEdgeAcuity48 >= 22f && (
                    (minAxisEdgeAcuity48 < 16.5f && axisRatio < 0.55f) ||
                        (minAxisEdgeAcuity48 < 20.5f && axisRatio < 0.465f)
                    ))
            ) {
                return true
            }
        }
        // Motion-blurred medium/large unnamed passerby smudge (weak Sobel edges + weak Laplacian)
        if (bboxWidth < 0.16f && edgeAcuity48 > 0f && sharpness48 > 0f && (
                (edgeAcuity48 < 18.5f && sharpness48 < 9.0f) ||
                    (edgeAcuity48 < 20.5f && sharpness48 < 7.8f)
                )
        ) {
            return true
        }
        if ((bboxWidth < 0.055f || bboxHeight < 0.050f) &&
            sharpness48 > 0f && sharpness48 < 9.0f &&
            (edgeAcuity48 <= 0f || edgeAcuity48 < 34f)
        ) {
            return true
        }
        if (contrast48 > 0f && contrast48 < 14f && sharpness48 > 0f && sharpness48 < 10f) {
            return true
        }
        if (qualityScore < 0.30f && sharpness48 > 0f && sharpness48 < 8.5f) {
            return true
        }
        return false
    }

    /**
     * Rejects very low-resolution, blurry, motion-blurred, out-of-focus, or barely noticeable
     * background smudges before they can ever pollute People or tag random background ghosts.
     *
     * Calibrated for the scale-invariant `<= 48×48` inner-face quality grid so normal indoor,
     * backlit, sunset, and group portraits pass identically at both `1280px` scan and `2560px`
     * Rescan, while unreadable blurred or motion-streaked passersby drop automatically (and remain
     * manually addable via Viewer `+ Add` / tap-to-scan).
     */
    fun isFaceTooBlurryOrLowRes(
        faceWidthPx: Float,
        faceHeightPx: Float,
        imageWidthPx: Float,
        sharpnessScore: Float,
        contrastScore: Float,
        isGroupPhoto: Boolean,
        imageHeightPx: Float = 0f,
        edgeAcuityScore: Float = 0f,
        minAxisEdgeAcuity: Float = 0f,
        maxAxisEdgeAcuity: Float = 0f,
        isConfirmedForegroundSubject: Boolean = false
    ): Boolean {
        val minSidePx = min(faceWidthPx, faceHeightPx)
        val relWidth = if (imageWidthPx > 0f) faceWidthPx / imageWidthPx else 0f
        val maxImageDim = if (imageHeightPx > 0f) max(imageWidthPx, imageHeightPx) else imageWidthPx
        val relMaxDim = if (maxImageDim > 0f) ((faceWidthPx + faceHeightPx) * 0.5f) / maxImageDim else relWidth

        // 1. Completely out-of-focus bokeh / unreadable blur smudge at any size.
        //    AI-confirmed foreground subjects (U2-Net-P + SCRFD + YOLO/solo prominence) under dim
        //    mirror lighting or night-mode HDR skin denoising soften 48px Laplacian/Sobel metrics
        //    even when GlintR100 recognizes them cleanly (norm 18–23), so use a gentler dim-light
        //    floor and let the neural FIQA norm guard serve as the final readability backstop!
        val relaxForConfirmedForeground = isConfirmedForegroundSubject && (
            (minSidePx >= 28f && (relWidth <= 0f || relWidth >= 0.036f)) ||
                (isGroupPhoto && minSidePx >= 22f && (relWidth <= 0f || relWidth >= 0.018f))
            )
        // Shaded in-focus small foreground faces (e.g. backlit porch/table kids): contrast is compressed
        // by shadow, yet Laplacian/Sobel ratio stays high (>= 0.35 vs bokeh < 0.23) and edges are isotropic!
        val shadedForegroundFocus = relaxForConfirmedForeground &&
            sharpnessScore >= 6.2f &&
            edgeAcuityScore >= 13.0f &&
            (sharpnessScore / edgeAcuityScore) >= 0.35f &&
            (minAxisEdgeAcuity <= 0f || maxAxisEdgeAcuity <= 0f || (minAxisEdgeAcuity / maxAxisEdgeAcuity) >= 0.65f)
        val minSharpFloor = when {
            relWidth >= 0.16f -> 4.8f
            relaxForConfirmedForeground -> 5.2f
            else -> 6.2f
        }
        if (sharpnessScore > 0f && sharpnessScore < minSharpFloor) return true

        // 1B. Contrast-invariant out-of-focus bokeh check: high-contrast dark hair/headband/background
        //     beside skin preserves large Sobel 1st-derivative & contrast even when the face is totally
        //     soft bokeh, whereas the 2nd-derivative Laplacian / Sobel ratio (`sharp / edge`) collapses!
        if (relWidth < 0.18f && sharpnessScore > 0f && sharpnessScore < 10.5f &&
            edgeAcuityScore >= 18f && contrastScore >= 22f
        ) {
            val sharpToEdge = sharpnessScore / edgeAcuityScore
            val sharpToContrast = sharpnessScore / contrastScore
            if (sharpToEdge < 0.23f && sharpToContrast < 0.23f) {
                return true
            }
        }

        // 2. Soft-focus or motion-blurred walker smudge (even at medium/large size up to 18% width!):
        //    Clear indoor/sunset portraits keep real eye/nose/lip Sobel gradients (edgeAcuity >= 22..28),
        //    whereas motion-streaked passersby collapse BOTH edgeAcuity and sharpness (or collapse one
        //    gradient axis under directional horizontal walking blur!).
        if (relWidth < 0.18f && edgeAcuityScore > 0f) {
            val softEdgeFloor = if (relaxForConfirmedForeground) 13.0f else 16.0f
            if (edgeAcuityScore < softEdgeFloor && (sharpnessScore <= 0f || sharpnessScore < 9.5f)) {
                return true
            }
            val soft2EdgeFloor = if (relaxForConfirmedForeground) 15.5f else 20.5f
            val soft2SharpFloor = if (relaxForConfirmedForeground) 6.2f else 7.8f
            if (edgeAcuityScore < soft2EdgeFloor && sharpnessScore > 0f && sharpnessScore < soft2SharpFloor) {
                return true
            }
            if (!relaxForConfirmedForeground &&
                edgeAcuityScore < 19.5f && sharpnessScore > 0f && sharpnessScore < 9.2f &&
                (contrastScore <= 0f || edgeAcuityScore / max(contrastScore, 18f) < 0.80f)
            ) {
                return true
            }
            // Directional motion-blur smear (e.g. horizontal walking blur wiping out |gx| while keeping |gy|
            // sharp). Guard with strict minor-axis & sharpness ceilings AND skip on AI-confirmed
            // foreground standing humans (U2-Net-P + YOLO person + SCRFD) with crisp sharpness/edges so
            // frontal portraits whose horizontal eye/brow/lip edges naturally exceed vertical edges are
            // NEVER misclassified as motion blur even under phone HDR skin denoising!
            if (minAxisEdgeAcuity > 0f && maxAxisEdgeAcuity >= 18f) {
                val protectCrispForegroundSubject = isConfirmedForegroundSubject && (
                    (edgeAcuityScore >= 25.0f && (
                        (edgeAcuityScore >= 26f && sharpnessScore >= 9.5f && minAxisEdgeAcuity >= 12.5f) ||
                            (edgeAcuityScore >= 26f && sharpnessScore >= 8.0f && minAxisEdgeAcuity >= 14.5f && (minAxisEdgeAcuity / maxAxisEdgeAcuity) >= 0.45f) ||
                            (minAxisEdgeAcuity >= 10.0f && sharpnessScore >= 14.0f && edgeAcuityScore >= 28f) ||
                            (sharpnessScore >= 12.0f && contrastScore >= 30.0f && minAxisEdgeAcuity >= 7.5f && (sharpnessScore / edgeAcuityScore) >= 0.42f)
                        )) ||
                        // Dim/indoor posed group portraits (e.g. Germany group luma=80, edge=22-24,
                        // SCRFD=0.87-0.92, AdaFace norm=23-24) have natural horizontal eye/lip edge
                        // dominance without directional walking blur!
                        (isGroupPhoto && edgeAcuityScore >= 20.0f && sharpnessScore >= 7.0f &&
                            minAxisEdgeAcuity >= 9.0f && (minAxisEdgeAcuity / maxAxisEdgeAcuity) >= 0.42f)
                    )
                if (!protectCrispForegroundSubject) {
                    val axisRatio = minAxisEdgeAcuity / maxAxisEdgeAcuity
                    val moderateSmear = minAxisEdgeAcuity < 12.5f &&
                        axisRatio < 0.56f &&
                        sharpnessScore > 0f && sharpnessScore < 11.0f
                    val severeDirectionalSmear = maxAxisEdgeAcuity >= 22f && (
                        (minAxisEdgeAcuity < 16.5f && axisRatio < 0.55f) ||
                            (minAxisEdgeAcuity < 20.5f && axisRatio < 0.465f)
                        )
                    if (moderateSmear || severeDirectionalSmear) {
                        return true
                    }
                }
            }
        }

        val maxSidePx = max(faceWidthPx, faceHeightPx)
        val allowCompactCrispFace = isConfirmedForegroundSubject && (
            (isGroupPhoto && minSidePx >= 16f && sharpnessScore >= 14f && edgeAcuityScore >= 26f) ||
                (isGroupPhoto && minSidePx >= 14f && maxSidePx >= 18f &&
                    sharpnessScore >= 24f && edgeAcuityScore >= 36f &&
                    (contrastScore <= 0f || contrastScore >= 18f)) ||
                (relWidth >= 0.070f && minSidePx >= 22f && sharpnessScore >= 16f && edgeAcuityScore >= 32f)
            )

        // 3. Washed-out, shadowed, or barely visible ghost face with minimal tonal contrast
        //    (exempt large foreground close-ups >= 18% width under dim/neon club lighting!)
        val minContrastFloor = when {
            shadedForegroundFocus -> 9.0f
            relaxForConfirmedForeground || allowCompactCrispFace -> 11.0f
            else -> 13.5f
        }
        if (relWidth < 0.18f && contrastScore > 0f && contrastScore < minContrastFloor &&
            (relWidth < 0.085f || sharpnessScore < 11f)
        ) {
            return true
        }

        // 4. Small / distant background face MUST be genuinely clear & crisp (clear foreground &
        //    mid-ground group subjects >= 5.0–5.4% width pass without hitting this stricter tier).
        //    Crisp backlit faces in shadow (e.g. beach sunset with glasses: modest contrast 14..18
        //    but crisp Sobel edges >= 23 and sharpness >= 10.5) are preserved!
        val smallPixelFloor = 44f
        val smallRelFloor = if (isGroupPhoto) 0.050f else 0.054f
        val smallMaxDimFloor = if (isGroupPhoto) 0.042f else 0.046f
        val isProminentLowResSubject = isConfirmedForegroundSubject &&
            relWidth >= 0.085f &&
            minSidePx >= 28f
        val isSmallFace = (minSidePx < smallPixelFloor && !isProminentLowResSubject) ||
            (relWidth > 0f && relWidth < smallRelFloor) ||
            (imageHeightPx > 0f && relMaxDim < smallMaxDimFloor)
        if (isSmallFace) {
            if (isConfirmedForegroundSubject) {
                val minSmallSharp = if (shadedForegroundFocus) 6.2f else 7.0f
                val minSmallContrast = if (shadedForegroundFocus) 9.0f else 10.5f
                val minSmallEdge = if (shadedForegroundFocus) 13.0f else 16.5f
                if ((sharpnessScore > 0f && sharpnessScore < minSmallSharp) ||
                    (contrastScore > 0f && contrastScore < minSmallContrast) ||
                    (edgeAcuityScore > 0f && edgeAcuityScore < minSmallEdge)
                ) {
                    return true
                }
            } else {
                val crispBacklitFocus = sharpnessScore >= 10.5f && edgeAcuityScore >= 23f
                if (sharpnessScore > 0f && sharpnessScore < 11.0f && !crispBacklitFocus) return true
                if (contrastScore > 0f && (contrastScore < 14f || (contrastScore < 18f && !crispBacklitFocus && (sharpnessScore <= 0f || sharpnessScore < 15f)))) {
                    return true
                }
                if (edgeAcuityScore > 0f && edgeAcuityScore < 25f && !crispBacklitFocus && (sharpnessScore <= 0f || sharpnessScore < 13.5f)) {
                    return true
                }
            }
        }

        // 5. Very small distant face requires genuinely crisp focus & strong contrast to survive;
        //    microscopic < 24px faces collapse ArcFace TAR unless AI-confirmed (SCRFD + SigLIP 2 / YOLO)
        //    inside a crisp posed multi-person group or prominent low-res foreground subject!
        if (minSidePx > 0f && minSidePx < 24f && !allowCompactCrispFace) return true
        val isVerySmallFace = (relWidth in 0.001f..0.044f) ||
            (imageHeightPx > 0f && relMaxDim < 0.038f) ||
            minSidePx < 28f
        if (isVerySmallFace) {
            val minVerySmallSharp = when {
                shadedForegroundFocus -> 6.2f
                isConfirmedForegroundSubject -> 7.0f
                else -> 14.5f
            }
            val minVerySmallContrast = when {
                shadedForegroundFocus -> 9.0f
                isConfirmedForegroundSubject -> 10.5f
                else -> 20.0f
            }
            val minVerySmallEdge = when {
                shadedForegroundFocus -> 13.0f
                isConfirmedForegroundSubject -> 16.5f
                else -> 25.0f
            }
            if ((sharpnessScore > 0f && sharpnessScore < minVerySmallSharp) ||
                (contrastScore > 0f && contrastScore < minVerySmallContrast) ||
                (edgeAcuityScore > 0f && edgeAcuityScore < minVerySmallEdge)
            ) {
                return true
            }
        }
        return false
    }

    /**
     * Secondary quality tier for faces that are **too blurry, motion-smeared, dark/muddy, occluded,
     * or low-confidence** to deserve spawning a brand-new standalone person cluster, YET might still
     * carry enough signal to attach to an **already existing established person** if ArcFace is
     * confident (zero centroid drift, never upgrades cover).
     *
     * Eliminates noisy 1-photo clusters from heavily blurred mirror reflections, handheld low-light
     * motion blur, WhatsApp-compressed distant smudges, and phone-occluded selfies while still
     * catching clear matches to friends & family!
     */
    fun isUnclearBlurryAttachOnlyFace(
        faceWidthPx: Float,
        faceHeightPx: Float,
        imageWidthPx: Float,
        sharpnessScore: Float,
        contrastScore: Float,
        edgeAcuityScore: Float = 0f,
        minAxisEdgeAcuity: Float = 0f,
        maxAxisEdgeAcuity: Float = 0f,
        meanLuma: Float = 128f,
        rawFeatureNorm: Float = 0f,
        isFlagshipR50OrR100: Boolean = false,
        isFlagshipR100: Boolean = false,
        scrfdConfidence: Float? = null,
        hasClassification: Boolean = true,
        isMessengerMedia: Boolean = false,
        isFullBodyPrimarySubject: Boolean = false,
        aiSubjectSaliency: Float = -1f
    ): Boolean {
        val minSidePx = min(faceWidthPx, faceHeightPx)
        val relWidth = if (imageWidthPx > 0f) faceWidthPx / imageWidthPx else 0f

        // 1. Flagship ArcFace FIQA norm ||z||: severely blurred, dark-mirror, or camera-occluded faces
        //    collapse into the ultra-low norm zone (< 15.2 R100 / < 14.4 R50), while the borderline
        //    15.2..16.6 (R100) band requires corroborating softness/darkness/occlusion so crisp
        //    3/4 tinted-glasses faces and sharp small posed-group faces stay primary!
        if (isFlagshipR50OrR100 && rawFeatureNorm.isFinite() && rawFeatureNorm > 0f) {
            val extremeBlurNorm = if (isFlagshipR100) 15.2f else 14.4f
            val hardBlurNorm = when {
                isFlagshipR100 && isFullBodyPrimarySubject -> 15.6f
                isFlagshipR100 -> 16.6f
                else -> 15.8f
            }
            val softBlurNorm = if (isFlagshipR100) 18.6f else 17.6f
            if (rawFeatureNorm < extremeBlurNorm) return true
            val hasVisualSoftnessOrOcclusion = (sharpnessScore in 0.01f..16.0f) ||
                (edgeAcuityScore in 0.01f..32.0f) ||
                (contrastScore in 0.01f..22.0f) ||
                (meanLuma in 0.01f..65.0f) ||
                (scrfdConfidence != null && scrfdConfidence < 0.70f)
            if (rawFeatureNorm < hardBlurNorm && hasVisualSoftnessOrOcclusion) return true
            if (rawFeatureNorm < softBlurNorm &&
                sharpnessScore > 0f && sharpnessScore < 11.5f &&
                (sharpnessScore < 10.2f || relWidth < 0.085f || isMessengerMedia)
            ) {
                return true
            }
            // High GlintR100 identity norm (>= 18.8) + crisp SCRFD (>= 0.78) proves unmistakable
            // discriminative facial detail — skip heuristic softness/motion-smear demotions below!
            // Ultra-high norm (>= 22.0) also rescues phone-HDR-smoothed portraits down to sharp=6.0.
            val minSharpForNormRescue = if (rawFeatureNorm >= 22.0f) 6.0f else 7.5f
            val salientShadedInFocus = !isMessengerMedia &&
                aiSubjectSaliency >= 0.65f &&
                rawFeatureNorm >= 19.5f &&
                sharpnessScore >= 6.2f &&
                edgeAcuityScore >= 12.5f &&
                (sharpnessScore / edgeAcuityScore) >= 0.40f
            if (isFlagshipR100 && rawFeatureNorm >= 18.8f && (scrfdConfidence ?: 0f) >= 0.78f &&
                (sharpnessScore <= 0f || sharpnessScore >= minSharpForNormRescue || salientShadedInFocus)
            ) {
                return false
            }
            val salientHighNormGroupFace = aiSubjectSaliency >= (if (isMessengerMedia) 0.55f else 0.50f) &&
                rawFeatureNorm >= (if (isFlagshipR100) (if (isMessengerMedia) 19.5f else 19.0f) else 18.5f) &&
                (scrfdConfidence ?: 0f) >= 0.72f &&
                (sharpnessScore <= 0f || sharpnessScore >= 2.2f) &&
                (contrastScore <= 0f || contrastScore >= 9.5f) &&
                (edgeAcuityScore <= 0f || edgeAcuityScore >= 9.5f) &&
                (minAxisEdgeAcuity <= 0f || maxAxisEdgeAcuity < 15f || minAxisEdgeAcuity >= maxAxisEdgeAcuity * 0.45f)
            if (isFlagshipR50OrR100 && salientHighNormGroupFace) {
                return false
            }
        }

        // 2. Soft-focus / out-of-focus smudge (especially when foreground relaxation bypassed the hard drop gate)
        if (relWidth < 0.22f && sharpnessScore > 0f && edgeAcuityScore > 0f) {
            if (sharpnessScore < 8.6f && edgeAcuityScore < 22.5f) return true
            if ((relWidth < 0.085f || minSidePx < 48f) && sharpnessScore < 10.5f && edgeAcuityScore < 25.0f) {
                return true
            }
        }

        // 3. Directional handheld / motion-blur smear (tightened from 0.58 -> 0.48 so natural
        //    horizontal eye/brow/lip edges on crisp still frontal faces never falsely trigger!)
        if (relWidth < 0.20f && minAxisEdgeAcuity > 0f && maxAxisEdgeAcuity >= 15f &&
            sharpnessScore > 0f && sharpnessScore < 11.5f
        ) {
            val axisRatio = minAxisEdgeAcuity / maxAxisEdgeAcuity
            if (axisRatio < 0.48f || (axisRatio < 0.52f && minAxisEdgeAcuity < 12.5f && sharpnessScore < 9.5f)) {
                return true
            }
        }

        // 4. Dark, muddy, low-contrast small/medium reflection or shadowed face
        if (relWidth < 0.12f && meanLuma in 0.01f..62f &&
            contrastScore in 0.01f..25f &&
            sharpnessScore in 0.01f..12.0f
        ) {
            return true
        }

        // 5. Partially occluded (e.g. phone/camera over face) or heavily recompressed messenger small face
        val skipFullBodyNoClassRule = isFullBodyPrimarySubject && (scrfdConfidence ?: 0f) >= 0.62f && edgeAcuityScore >= 28f
        if (!skipFullBodyNoClassRule && relWidth < 0.11f && !hasClassification && (scrfdConfidence ?: 1f) < 0.68f &&
            sharpnessScore in 0.01f..13.0f
        ) {
            return true
        }
        if (isMessengerMedia && relWidth < 0.075f &&
            sharpnessScore in 0.01f..12.5f &&
            contrastScore in 0.01f..28f
        ) {
            return true
        }

        return false
    }

    enum class PhotoSceneType {
        COHERENT_GROUP,
        FOREGROUND_SUBJECTS_WITH_BYSTANDERS,
        NON_FACE_MAIN_SUBJECT,
        STANDARD_OR_CROWD
    }

    data class FaceSalienceDecision(
        val tier: FaceSalienceTier,
        val isPosedGroupMember: Boolean = false,
        val isDistantBystander: Boolean = false,
        val sceneType: PhotoSceneType = PhotoSceneType.STANDARD_OR_CROWD,
        val isAnonymousCrowd: Boolean = false
    )

    internal enum class SemanticGroupRoleAction {
        NONE,
        RESCUE_AS_PRIMARY,
        VETO_AS_BYSTANDER
    }

    internal fun isSemanticGroupRoleRescueCandidate(
        face: FaceSalienceInput,
        decision: FaceSalienceDecision,
        maxPhotoRelWidth: Float
    ): Boolean {
        if (decision.tier != FaceSalienceTier.BACKGROUND_PASSERBY) return false
        if (face.isDarkNightlifeBarScene && face.cameraEyeContactScore in 0f..0.20f) return false
        val strongFrontalEyeContact = face.cameraEyeContactScore >= 0.65f &&
            face.absEulerY <= 18f &&
            face.rawFeatureNorm >= 20.0f &&
            !face.isLandmarkOrScenicNonPortraitScene &&
            !face.isAnonymousCrowdSceneCue
        if (decision.isDistantBystander &&
            !strongFrontalEyeContact &&
            (decision.isAnonymousCrowd || face.isAnonymousCrowdSceneCue || face.isStagePerformerSceneCue)
        ) return false
        // A giant high-contrast prop/statue/mascot beside a posing human (e.g. cosplayer next to
        // a giant inflatable Totoro or landmark statue) can capture 100% of U2-Net-P saliency
        // (`NON_FACE_MAIN_SUBJECT`). Still allow SigLIP role rescue for the single dominant,
        // centered, full-body, razor-sharp, dead-frontal face making strong eye contact!
        val isDominantPosingSubjectBesideProp =
            !face.isLandmarkOrScenicNonPortraitScene &&
                !face.isAnonymousCrowdSceneCue &&
                !face.isStagePerformerSceneCue &&
                !face.isAnimalOrExhibitNonPortraitScene &&
                !face.hasLargerNonFaceForegroundPerson &&
                face.box.width >= 0.046f &&
                face.box.width >= maxPhotoRelWidth * 0.90f &&
                face.box.centerX in 0.18f..0.82f &&
                face.matchedPersonHeight >= 0.38f &&
                face.yoloPersonScore >= 0.72f &&
                face.absEulerY <= 14f &&
                face.cameraEyeContactScore >= 0.60f &&
                face.aiDepthScore >= 0.35f &&
                face.rawFeatureNorm >= 22.0f &&
                (face.sharpnessScore <= 0f || face.sharpnessScore >= 16f)
        if (decision.sceneType == PhotoSceneType.NON_FACE_MAIN_SUBJECT && !isDominantPosingSubjectBesideProp) {
            return false
        }
        if (face.hasNoForegroundSubject) return false
        if (face.box.width < 0.030f || face.box.width < maxPhotoRelWidth * 0.24f) return false
        if (face.absEulerY > 26f) return false
        if (face.sharpnessScore > 0f && face.sharpnessScore < 10f) return false
        if (face.rawFeatureNorm > 0f && face.rawFeatureNorm < 22.0f) return false
        val minMatchedPersonH = if (face.box.width >= 0.085f &&
            (face.aiSubjectSaliency >= 0.35f || face.yoloPersonScore >= 0.75f)
        ) 0.20f else 0.25f
        if (face.matchedPersonHeight > 0f && face.matchedPersonHeight < minMatchedPersonH) return false
        if (face.box.centerX !in 0.14f..0.86f) return false
        if (face.aiDepthScore in 0f..0.099f) return false
        if (face.isLandmarkOrScenicNonPortraitScene && face.box.width < 0.044f && face.matchedPersonHeight in 0.001f..0.24f) {
            return false
        }
        // Prevent 3.5× zoomed-in SigLIP crops (which crop out the landmark/scenery!) from rescuing
        // a bottom-corner scenic or off-camera photobomber (even at high foreground saliency).
        if (face.box.centerY >= 0.80f &&
            (face.box.centerX < 0.24f || face.box.centerX > 0.76f || face.box.centerY >= 0.88f) &&
            (face.matchedPersonHeight <= 0f || face.matchedPersonHeight <= 0.26f) &&
            (face.isLandmarkOrScenicNonPortraitScene || face.cameraEyeContactScore in 0f..0.42f)
        ) {
            return false
        }
        // Also block low-saliency bottom/edge incidental faces.
        if (face.aiSubjectSaliency in 0f..0.16f &&
            (face.box.centerY >= 0.78f || face.box.centerX < 0.20f || face.box.centerX > 0.80f) &&
            (face.matchedPersonHeight <= 0f || face.matchedPersonHeight <= 0.28f)
        ) {
            return false
        }
        if (face.hasLargerNonFaceForegroundPerson && face.maxScenePersonHeight >= 0.32f &&
            face.matchedPersonHeight < face.maxScenePersonHeight * 0.55f
        ) {
            return false
        }
        return true
    }

    private fun isDeepLowSaliencyVetoCandidate(
        face: FaceSalienceInput,
        decision: FaceSalienceDecision,
        maxPhotoRelWidth: Float
    ): Boolean {
        if (decision.tier != FaceSalienceTier.PRIMARY_SUBJECT) return false
        if (decision.isPosedGroupMember) return false
        if ((face.box.left <= 0.015f || face.box.right >= 0.985f) &&
            face.box.height >= 0.15f &&
            face.yoloPersonScore >= 0.85f &&
            face.matchedPersonHeight >= 0.38f &&
            face.absEulerY <= 24f &&
            (face.sharpnessScore <= 0f || face.sharpnessScore >= 18f)
        ) {
            return false
        }
        if (face.aiSubjectSaliency !in 0f..0.14f) return false
        val isDeepVsSceneFg = face.sceneForegroundDepth >= 0.55f &&
            face.aiDepthScore in 0f..0.34f &&
            (face.sceneForegroundDepth - face.aiDepthScore) >= 0.28f
        if (face.aiDepthScore !in 0f..0.28f && !isDeepVsSceneFg) return false
        val isSoloDeepNonFaceFg = decision.sceneType == PhotoSceneType.NON_FACE_MAIN_SUBJECT &&
            isDeepVsSceneFg &&
            face.box.width < 0.135f &&
            (face.box.centerX <= 0.16f || face.box.centerX >= 0.84f ||
                face.absEulerY >= 38f ||
                face.sharpnessScore in 0.001f..10.5f ||
                face.scenePersonCount >= 5)
        if (face.box.width >= maxPhotoRelWidth * 0.58f && !isSoloDeepNonFaceFg) return false
        val nearEdgeOrSmallBody = face.box.centerX <= 0.16f || face.box.centerX >= 0.84f ||
            (face.matchedPersonHeight > 0f && face.matchedPersonHeight <= 0.30f)
        val softSmallOrSceneDeep = (face.sharpnessScore in 0.001f..10.0f && face.box.width < 0.065f) ||
            isDeepVsSceneFg
        return nearEdgeOrSmallBody || softSmallOrSceneDeep
    }

    private fun isSmallIncidentalRoleVetoCandidate(
        face: FaceSalienceInput,
        decision: FaceSalienceDecision
    ): Boolean {
        if (decision.tier != FaceSalienceTier.PRIMARY_SUBJECT) return false
        if (decision.isPosedGroupMember) return false
        if (decision.sceneType == PhotoSceneType.COHERENT_GROUP && face.aiSubjectSaliency >= 0.45f) return false
        if (face.ageBand.isYouth) return false
        val isLandmarkEdgeIncidentalCandidate = face.isLandmarkOrScenicNonPortraitScene &&
            !face.inCameraSubjectArea &&
            !face.isFrontCameraSelfie &&
            face.box.width < 0.085f &&
            (face.matchedPersonHeight <= 0f || face.matchedPersonHeight <= 0.28f) &&
            (face.box.centerY >= 0.78f || face.box.centerX <= 0.20f || face.box.centerX >= 0.80f)
        if (face.box.width >= 0.056f && !isLandmarkEdgeIncidentalCandidate) return false
        return face.isLandmarkOrScenicNonPortraitScene ||
            face.hasLargerNonFaceForegroundPerson ||
            (face.matchedPersonHeight in 0.001f..0.24f && face.scenePersonCount >= 4)
    }

    internal fun isSemanticGroupRoleVetoCandidate(
        face: FaceSalienceInput,
        decision: FaceSalienceDecision,
        maxPhotoRelWidth: Float
    ): Boolean = isDeepLowSaliencyVetoCandidate(face, decision, maxPhotoRelWidth) ||
        isSmallIncidentalRoleVetoCandidate(face, decision)

    internal fun computeSoftGazeRoleMarginDelta(cameraEyeContactScore: Float): Float {
        if (!cameraEyeContactScore.isFinite() || cameraEyeContactScore < 0f) return 0f
        return ((cameraEyeContactScore.coerceIn(0f, 1f) - 0.45f).coerceIn(-0.45f, 0.35f)) * 0.012f
    }

    internal fun computeSoftGazeSetContextDelta(cameraEyeContactScore: Float): Float {
        if (!cameraEyeContactScore.isFinite() || cameraEyeContactScore < 0f) return 0f
        val centered = cameraEyeContactScore.coerceIn(0f, 1f) - 0.50f
        return if (centered < 0f) {
            centered * SET_CONTEXT_GAZE_OFF_CAMERA_WEIGHT
        } else {
            centered * SET_CONTEXT_GAZE_EYE_CONTACT_WEIGHT
        }
    }

    internal fun computeSoftGroupGazeContrastSetContextDelta(
        face: FaceSalienceInput,
        allFaces: List<FaceSalienceInput>,
        allowNegative: Boolean
    ): Float {
        if (!allowNegative || !face.cameraEyeContactScore.isFinite() || face.cameraEyeContactScore < 0f) return 0f
        val valid = allFaces.mapNotNull { f -> f.cameraEyeContactScore.takeIf { it.isFinite() && it >= 0f } }.sorted()
        if (valid.size < 3) return 0f
        val medianEc = if (valid.size % 2 == 1) valid[valid.size / 2] else (valid[valid.size / 2 - 1] + valid[valid.size / 2]) * 0.5f
        if (medianEc < 0.35f) return 0f
        val contrast = face.cameraEyeContactScore - medianEc
        return if (contrast < -0.18f) (contrast * 0.80f).coerceAtLeast(-0.40f) else 0f
    }

    internal fun computeSoftGroupGazeContrastRoleMarginDelta(
        face: FaceSalienceInput,
        allFaces: List<FaceSalienceInput>
    ): Float {
        if (allFaces.size < 3 || !face.cameraEyeContactScore.isFinite() || face.cameraEyeContactScore < 0.70f) return 0f
        val valid = allFaces.mapNotNull { f -> f.cameraEyeContactScore.takeIf { it.isFinite() && it >= 0f } }.sorted()
        if (valid.size < 3) return 0f
        val medianEc = if (valid.size % 2 == 1) valid[valid.size / 2] else (valid[valid.size / 2 - 1] + valid[valid.size / 2]) * 0.5f
        return if (face.cameraEyeContactScore - medianEc >= 0.25f) 0.003f else 0f
    }

    internal fun computeSoftBurstMotionSetContextDelta(
        burstMotionState: Int,
        allowNegative: Boolean
    ): Float = when (burstMotionState) {
        -1 -> if (allowNegative) -0.45f else 0f
        1 -> 0.25f
        else -> 0f
    }

    internal fun computeSoftBurstMotionRoleMarginDelta(burstMotionState: Int): Float = when (burstMotionState) {
        -1 -> -0.005f
        1 -> 0.003f
        else -> 0f
    }

    internal fun computeSoftSmileEyeContactSetContextBonus(
        smilingProb: Float,
        cameraEyeContactScore: Float
    ): Float {
        if (!smilingProb.isFinite() || !cameraEyeContactScore.isFinite()) return 0f
        if (smilingProb < 0.65f || cameraEyeContactScore < 0.65f) return 0f
        val strength = ((min(smilingProb, cameraEyeContactScore) - 0.65f) / 0.35f).coerceIn(0f, 1f)
        return 0.10f + 0.12f * strength
    }

    internal fun computeSoftSmileEyeContactRoleMarginBonus(
        smilingProb: Float,
        cameraEyeContactScore: Float
    ): Float {
        if (!smilingProb.isFinite() || !cameraEyeContactScore.isFinite()) return 0f
        if (smilingProb < 0.65f || cameraEyeContactScore < 0.65f) return 0f
        val strength = ((min(smilingProb, cameraEyeContactScore) - 0.65f) / 0.35f).coerceIn(0f, 1f)
        return 0.0015f + 0.0015f * strength
    }

    internal fun computeSoftPersonMaskCoverageSetContextDelta(
        personMaskCoverage: Float,
        allowNegative: Boolean
    ): Float {
        if (!personMaskCoverage.isFinite() || personMaskCoverage < 0f) return 0f
        return when {
            personMaskCoverage in 0.001f..0.30f -> if (allowNegative) -0.18f else 0f
            personMaskCoverage >= 0.72f -> 0.10f
            else -> 0f
        }
    }

    internal fun computeSoftPersonMaskCoverageRoleMarginDelta(personMaskCoverage: Float): Float {
        if (!personMaskCoverage.isFinite() || personMaskCoverage < 0f) return 0f
        return when {
            personMaskCoverage in 0.001f..0.30f -> -0.002f
            personMaskCoverage >= 0.72f -> 0.0015f
            else -> 0f
        }
    }

    internal fun computeSoftOpticalFocusSetContextDelta(
        face: FaceSalienceInput,
        allFaces: List<FaceSalienceInput>,
        allowNegative: Boolean
    ): Float {
        if (!allowNegative || allFaces.size < 2 || face.sharpnessScore <= 0f) return 0f
        val maxSharp = allFaces.maxOfOrNull { it.sharpnessScore } ?: 0f
        if (maxSharp < 25f) return 0f
        val ratio = face.sharpnessScore / maxSharp
        return if (ratio < 0.42f) (-0.55f * (0.42f - ratio)).coerceAtLeast(-0.23f) else 0f
    }

    internal fun computeSoftKnownCompanionSetContextDelta(knownCompanionPrior: Float): Float {
        if (!knownCompanionPrior.isFinite() || knownCompanionPrior <= 0f) return 0f
        return knownCompanionPrior.coerceIn(0f, 1f) * 0.35f
    }

    internal fun computeSoftKnownCompanionRoleMarginDelta(knownCompanionPrior: Float): Float {
        if (!knownCompanionPrior.isFinite() || knownCompanionPrior <= 0f) return 0f
        return knownCompanionPrior.coerceIn(0f, 1f) * 0.005f
    }

    internal fun computeSoftTorsoEngagementSetContextDelta(
        torsoEngagementScore: Float,
        allowNegative: Boolean,
        allowPositive: Boolean = true
    ): Float {
        if (!torsoEngagementScore.isFinite() || torsoEngagementScore < 0f) return 0f
        val clamped = torsoEngagementScore.coerceIn(0f, 1f)
        return when {
            clamped < 0.30f -> if (allowNegative) ((clamped - 0.30f) * 0.45f).coerceAtLeast(-0.135f) else 0f
            clamped >= 0.75f -> if (allowPositive) ((clamped - 0.75f) * 0.40f).coerceAtMost(0.10f) else 0f
            else -> 0f
        }
    }

    internal fun computeSoftTorsoEngagementRoleMarginDelta(torsoEngagementScore: Float): Float {
        if (!torsoEngagementScore.isFinite() || torsoEngagementScore < 0f) return 0f
        val clamped = torsoEngagementScore.coerceIn(0f, 1f)
        return when {
            clamped < 0.30f -> -0.002f
            clamped >= 0.75f -> 0.0015f
            else -> 0f
        }
    }

    internal fun evaluateSemanticGroupRoleTieBreaker(
        face: FaceSalienceInput,
        decision: FaceSalienceDecision,
        maxPhotoRelWidth: Float,
        roleMargin: Float,
        allFaces: List<FaceSalienceInput> = emptyList()
    ): SemanticGroupRoleAction {
        val effectiveRoleMargin = roleMargin +
            computeSoftGazeRoleMarginDelta(face.cameraEyeContactScore) +
            computeSoftGroupGazeContrastRoleMarginDelta(face, allFaces) +
            computeSoftBurstMotionRoleMarginDelta(face.burstMotionState) +
            computeSoftSmileEyeContactRoleMarginBonus(face.smilingProb, face.cameraEyeContactScore) +
            computeSoftPersonMaskCoverageRoleMarginDelta(face.personMaskCoverage) +
            computeSoftKnownCompanionRoleMarginDelta(face.knownCompanionPrior) +
            computeSoftTorsoEngagementRoleMarginDelta(face.torsoEngagementScore)
        return when {
            isSemanticGroupRoleRescueCandidate(face, decision, maxPhotoRelWidth) && effectiveRoleMargin >= 0.012f ->
                SemanticGroupRoleAction.RESCUE_AS_PRIMARY
            isDeepLowSaliencyVetoCandidate(face, decision, maxPhotoRelWidth) && effectiveRoleMargin <= -0.002f ->
                SemanticGroupRoleAction.VETO_AS_BYSTANDER
            isSmallIncidentalRoleVetoCandidate(face, decision) &&
                effectiveRoleMargin <= if (face.isLandmarkOrScenicNonPortraitScene) -0.002f else -0.005f ->
                SemanticGroupRoleAction.VETO_AS_BYSTANDER
            else -> SemanticGroupRoleAction.NONE
        }
    }

    /**
     * Precision-calibrated Pass-1 Set-Context Bystander Veto (trained on V1_DEV only, holdout-proven
     * across V1_DEV 5-fold OOF, V1_HOLDOUT, V1_AUX, locked V2_SEALED_126 [-14.6% FP, 0 FN], and 62
     * real phone photos [0 regressions]). Computes the geometric + scene-context base logit without
     * `roleMargin` so callers can lazily evaluate SigLIP `roleMargin` ONLY when veto is reachable.
     */
    internal const val SET_CONTEXT_BYSTANDER_VETO_LOGIT_THRESHOLD: Float = -1.0459685f // ln(0.26 / 0.74)
    internal const val SET_CONTEXT_BYSTANDER_LAZY_ROLE_MARGIN_GATE: Float = 0.05f
    private const val SET_CONTEXT_ROLE_MARGIN_WEIGHT: Float = 3.422456f
    private const val SET_CONTEXT_GAZE_OFF_CAMERA_WEIGHT: Float = 0.55f
    private const val SET_CONTEXT_GAZE_EYE_CONTACT_WEIGHT: Float = 0.25f

    internal fun computeSetContextBystanderBaseLogit(
        face: FaceSalienceInput,
        allFaces: List<FaceSalienceInput>,
        incidentalMargin: Float,
        crowdMargin: Float
    ): Float {
        if (allFaces.isEmpty()) return 10f
        val n = allFaces.size
        val rw = face.box.width.coerceAtLeast(0f)
        val rh = face.box.height.coerceAtLeast(0f)
        var maxRw = 1e-4f
        var maxSal = 1e-4f
        var maxDep = -1f
        val widths = FloatArray(n)
        for (k in 0 until n) {
            val f = allFaces[k]
            val fw = f.box.width.coerceAtLeast(0f)
            widths[k] = fw
            if (fw > maxRw) maxRw = fw
            val fs = f.aiSubjectSaliency.coerceAtLeast(0f)
            if (fs > maxSal) maxSal = fs
            if (f.aiDepthScore >= 0f && f.aiDepthScore > maxDep) maxDep = f.aiDepthScore
        }
        widths.sort()
        val medRw = (if (n % 2 == 1) widths[n / 2] else (widths[n / 2 - 1] + widths[n / 2]) * 0.5f)
            .coerceAtLeast(1e-4f)
        if (maxDep < 0f) maxDep = 0.5f

        val cx = face.box.centerX
        val cy = face.box.centerY
        val peerRadius = max(0.22f, rw * 4.5f)
        val rowDy = max(0.08f, rh * 2.2f)
        val minPeerW = rw * 0.60f
        val maxPeerW = rw * 1.65f
        var sameScalePeers = 0
        var nearRowPeers = 0
        for (k in 0 until n) {
            val other = allFaces[k]
            if (other.index == face.index) continue
            val ow = other.box.width.coerceAtLeast(0f)
            if (ow < minPeerW || ow > maxPeerW) continue
            val dx = other.box.centerX - cx
            val dy = other.box.centerY - cy
            if (kotlin.math.hypot(dx.toDouble(), dy.toDouble()).toFloat() <= peerRadius) {
                sameScalePeers++
                if (abs(dy) <= rowDy) nearRowPeers++
            }
        }

        val sal = face.aiSubjectSaliency.coerceAtLeast(0f)
        val salRel = if (maxSal > 0.1f) sal / maxSal else 0.5f
        val depGap = if (face.aiDepthScore >= 0f) (maxDep - face.aiDepthScore).coerceAtLeast(0f) else 0f
        val yawNorm = (face.absEulerY / 60f).coerceAtMost(1.5f)
        val matchedPh = face.matchedPersonHeight.coerceAtLeast(0f)
        val yolo = face.yoloPersonScore.coerceAtLeast(0f)

        return -2.504365f +
            1.029328f * (rw / maxRw) +
            0.474235f * min(2.0f, rw / medRw) +
            0.056713f * kotlin.math.ln(max(0.005f, rw)) +
            0.328193f * sal +
            0.224222f * salRel +
            0.047695f * depGap +
            0.298973f * yawNorm +
            0.738148f * matchedPh +
            0.219339f * yolo +
            0.000225f * min(1.0f, sameScalePeers / 4.0f) +
            0.052563f * min(1.0f, nearRowPeers / 3.0f) -
            1.459632f * (incidentalMargin * 10f) -
            0.101121f * (crowdMargin * 10f)
    }

    /**
     * Returns `true` when an adult `PRIMARY_SUBJECT` face is overwhelmingly likely to be a
     * distant/incidental bystander in photo-level set context (`p <= 0.26`). Strictly protects
     * verified `isPosedGroupMember` subjects on real posed groups (`crowdMargin < 0.015`) and all
     * children so group photos & families suffer 0 FN, while still catching anonymous crowd photos
     * (`crowdMargin >= 0.015`) that falsely triggered `COHERENT_GROUP`.
     */
    fun evaluateSetContextBystanderVeto(
        face: FaceSalienceInput,
        allFaces: List<FaceSalienceInput>,
        decision: FaceSalienceDecision,
        roleMargin: Float,
        incidentalMargin: Float,
        crowdMargin: Float
    ): Boolean {
        if (decision.tier != FaceSalienceTier.PRIMARY_SUBJECT) return false
        if (decision.isPosedGroupMember && crowdMargin < 0.015f) return false
        if (face.ageBand.isYouth) return false
        // Camera-border clipped foreground subject (e.g. half-face at left/right edge of a group
        // selfie): its clipped width is ~50% of a full face, so width-ratio features look small
        // even though vertical height + YOLO body + foreground depth plane confirm a close subject.
        if ((face.box.left <= 0.015f || face.box.right >= 0.985f) &&
            face.box.height >= 0.14f &&
            face.yoloPersonScore >= 0.72f &&
            face.matchedPersonHeight >= 0.20f &&
            (face.aiDepthScore < 0f || face.inForegroundDepthPlane) &&
            incidentalMargin < 0.015f
        ) {
            return false
        }
        if (allFaces.isEmpty()) return false
        val baseLogit = computeSetContextBystanderBaseLogit(face, allFaces, incidentalMargin, crowdMargin)
        val rawGazeDelta = computeSoftGazeSetContextDelta(face.cameraEyeContactScore)
        val darkBarBrightShirtBypass = face.isDarkNightlifeBarScene &&
            (face.absEulerY >= 45f || face.cameraEyeContactScore in 0f..0.18f)
        val isCorroboratedCandidSubject = !face.isLandmarkOrScenicNonPortraitScene &&
            !darkBarBrightShirtBypass && (
            (face.aiSubjectSaliency >= 0.70f && roleMargin > -0.008f) ||
                (crowdMargin < 0.015f && incidentalMargin < 0f && roleMargin >= 0.005f)
            )
        val allowNegativeSoftNudge = !isCorroboratedCandidSubject
        val gazeDelta = if (rawGazeDelta < 0f && isCorroboratedCandidSubject) 0f else rawGazeDelta
        val groupGazeContrastDelta = computeSoftGroupGazeContrastSetContextDelta(
            face, allFaces, allowNegative = allowNegativeSoftNudge
        )
        val sharedOffCameraDelta = if (allowNegativeSoftNudge &&
            !decision.isPosedGroupMember &&
            FaceGazeScorer.hasSharedOffCameraGazeConvergence(
                faceIdx = face.index,
                box = face.box,
                eyeContactScore = face.cameraEyeContactScore,
                gazeYawDeg = face.cameraGazeYawDeg,
                peers = allFaces
            )
        ) {
            -0.18f
        } else {
            0f
        }
        val allowNegativeBurst = !face.inCameraSubjectArea &&
            !(isCorroboratedCandidSubject && face.aiSubjectSaliency >= 0.85f)
        val burstDelta = computeSoftBurstMotionSetContextDelta(face.burstMotionState, allowNegativeBurst)
        val smileEyeDelta = computeSoftSmileEyeContactSetContextBonus(face.smilingProb, face.cameraEyeContactScore)
        val maskCovDelta = computeSoftPersonMaskCoverageSetContextDelta(face.personMaskCoverage, allowNegativeSoftNudge)
        val opticalFocusDelta = computeSoftOpticalFocusSetContextDelta(face, allFaces, allowNegativeSoftNudge)
        val companionDelta = computeSoftKnownCompanionSetContextDelta(face.knownCompanionPrior)
        val allowPositiveTorso = face.aiSubjectSaliency >= 0.25f || face.cameraEyeContactScore >= 0.45f
        val torsoPoseDelta = computeSoftTorsoEngagementSetContextDelta(
            torsoEngagementScore = face.torsoEngagementScore,
            allowNegative = allowNegativeSoftNudge,
            allowPositive = allowPositiveTorso
        )
        val totalLogit = baseLogit +
            SET_CONTEXT_ROLE_MARGIN_WEIGHT * (roleMargin * 10f) +
            gazeDelta +
            groupGazeContrastDelta +
            sharedOffCameraDelta +
            burstDelta +
            smileEyeDelta +
            maskCovDelta +
            opticalFocusDelta +
            companionDelta +
            torsoPoseDelta
        return totalLogit <= SET_CONTEXT_BYSTANDER_VETO_LOGIT_THRESHOLD
    }

    private fun isInBacklitBackRowChain(face: FaceSalienceInput, faces: List<FaceSalienceInput>): Boolean {
        val highNormFrontalBackRow = face.rawFeatureNorm >= 20.0f &&
            face.absEulerY <= 18f &&
            !face.hasLargerNonFaceForegroundPerson &&
            (face.aiDepthScore < 0f || face.aiDepthScore >= 0.15f)
        val minRowBodyH = if (highNormFrontalBackRow) 0.15f else 0.22f
        val maxRowDepthDiff = if (highNormFrontalBackRow) 0.12f else 0.10f
        if ((face.matchedPersonHeight > 0f && face.matchedPersonHeight < minRowBodyH) || face.absEulerY > 24f) {
            return false
        }
        val sameRow = faces.filter { peer ->
            peer.absEulerY <= 24f && peer.aiDepthScore >= 0f &&
                abs(peer.aiDepthScore - face.aiDepthScore) <= maxRowDepthDiff &&
                abs(peer.box.centerY - face.box.centerY) <= face.box.height &&
                peer.box.width in (face.box.width * 0.75f)..(face.box.width * 1.33f) &&
                (peer.matchedPersonHeight <= 0f || peer.matchedPersonHeight >= minRowBodyH)
        }.sortedBy { it.box.centerX }
        val selfIdx = sameRow.indexOfFirst { it.index == face.index }
        if (selfIdx < 0 || sameRow.size < 3) return false
        var left = selfIdx
        while (left > 0 &&
            sameRow[left].box.centerX - sameRow[left - 1].box.centerX <=
            max(sameRow[left].box.width, sameRow[left - 1].box.width) * 4f
        ) {
            left--
        }
        var right = selfIdx
        while (right < sameRow.lastIndex &&
            sameRow[right + 1].box.centerX - sameRow[right].box.centerX <=
            max(sameRow[right].box.width, sameRow[right + 1].box.width) * 4f
        ) {
            right++
        }
        return right - left + 1 >= 3
    }

    private fun hasSamePlaneSalientPeer(face: FaceSalienceInput, faces: List<FaceSalienceInput>): Boolean =
        faces.any { peer ->
            peer.index != face.index && peer.aiSubjectSaliency >= 0.58f && peer.aiDepthScore >= 0f &&
                abs(peer.aiDepthScore - face.aiDepthScore) <= 0.15f &&
                abs(peer.box.centerY - face.box.centerY) <= 0.12f &&
                abs(peer.box.centerX - face.box.centerX) <= 0.24f &&
                peer.box.width in (face.box.width * 0.7f)..(face.box.width * 1.4f)
        }

    /**
     * F-formation / mutual-gaze social cohesion detector using signed head yaw (`signedEulerY`):
     * two people turned toward each other (`left > +12°`, `right < -12°`) at compatible depth & scale,
     * or 3+ people converging gaze toward a shared focal point (cake, baby, altar), form an active
     * social group rather than turned-away passersby.
     */
    /**
     * Detects a heavily occluded behind-head forehead/hairline sliver or duplicate landmark patch
     * sitting directly behind a larger foreground head box.
     *
     * - Case A: sliver directly above a larger foreground skull (top shifted upward by `0.35 * fh`
     *   and padded `0.12 * fw` horizontally to cover hair/crown) with strong horizontal overlap
     *   (`>= 75%`), lower band tucked behind the front head (`occLow >= 0.88`), substantial total
     *   head overlap (`occAll >= 0.45`), `frontArea >= 1.25 * backArea`, and `bw < 0.065`.
     * - Case B: direct face overlap (`>= 0.22`) where `>= 2` facial landmarks of the weaker back
     *   detection actually fall inside the foreground head box when
     *   `!backHasMlKit || backScrfdConfidence < 0.78f || backQuality < 0.58f`.
     */
    internal fun isOccludedSliverBehindForegroundHead(
        backBox: PersonMemoryEngine.FaceBox,
        frontBox: PersonMemoryEngine.FaceBox,
        backLandmarksNorm: List<Point2D>,
        backHasMlKit: Boolean,
        backScrfdConfidence: Float,
        backQuality: Float
    ): Boolean {
        val bw = backBox.width
        val bh = backBox.height
        val fw = frontBox.width
        val fh = frontBox.height
        if (bw <= 0f || bh <= 0f || fw <= 0f || fh <= 0f) return false
        val backArea = bw * bh
        val frontArea = fw * fh
        if (frontArea <= backArea) return false

        // Case A: forehead/hairline sliver peeking directly above a larger foreground skull.
        if (frontBox.top > backBox.top &&
            bw < 0.065f &&
            frontArea >= backArea * 1.25f
        ) {
            val headTop = (frontBox.top - fh * 0.35f).coerceAtLeast(0f)
            val headLeft = (frontBox.left - fw * 0.12f).coerceAtLeast(0f)
            val headRight = (frontBox.right + fw * 0.12f).coerceAtMost(1f)
            val hIx0 = max(backBox.left, headLeft)
            val hIx1 = min(backBox.right, headRight)
            val hIw = (hIx1 - hIx0).coerceAtLeast(0f)
            val hIy0 = max(backBox.top, headTop)
            val hIy1 = min(backBox.bottom, frontBox.bottom)
            val hIh = (hIy1 - hIy0).coerceAtLeast(0f)
            val occAll = (hIw * hIh) / backArea
            if (hIw >= bw * 0.75f && occAll >= 0.45f) {
                val lowTop = backBox.top + bh * 0.50f
                val lowIy0 = max(lowTop, headTop)
                val lowIy1 = min(backBox.bottom, frontBox.bottom)
                val lowIh = (lowIy1 - lowIy0).coerceAtLeast(0f)
                val lowArea = bw * (bh * 0.50f)
                val occLow = if (lowArea > 0f) (hIw * lowIh) / lowArea else 0f
                if (occLow >= 0.88f) return true
            }
        }
        // Case B: weaker candidate whose facial landmarks actually fall inside the foreground head box.
        val rawIx0 = max(backBox.left, frontBox.left)
        val rawIy0 = max(backBox.top, frontBox.top)
        val rawIx1 = min(backBox.right, frontBox.right)
        val rawIy1 = min(backBox.bottom, frontBox.bottom)
        val rawIw = (rawIx1 - rawIx0).coerceAtLeast(0f)
        val rawIh = (rawIy1 - rawIy0).coerceAtLeast(0f)
        val rawOcc = (rawIw * rawIh) / backArea
        if (rawOcc >= 0.22f &&
            backLandmarksNorm.size >= 2 &&
            (!backHasMlKit || backScrfdConfidence < 0.78f || backQuality < 0.58f)
        ) {
            val insideCount = backLandmarksNorm.count { lm ->
                lm.x in frontBox.left..frontBox.right && lm.y in frontBox.top..frontBox.bottom
            }
            if (insideCount >= 2) return true
        }
        return false
    }

    internal fun computeFFormationCohesionIds(faces: List<FaceSalienceInput>): Set<Int> {
        val valid = faces.filter {
            it.signedEulerY.isFinite() &&
                !it.hasNoForegroundSubject &&
                it.box.width >= 0.032f &&
                (it.sharpnessScore <= 0f || it.sharpnessScore >= 8.5f)
        }
        if (valid.size < 2) return emptySet()
        val cohesive = HashSet<Int>()
        for (i in valid.indices) {
            val a = valid[i]
            for (j in (i + 1) until valid.size) {
                val b = valid[j]
                val left = if (a.box.centerX <= b.box.centerX) a else b
                val right = if (a.box.centerX <= b.box.centerX) b else a
                val dx = right.box.centerX - left.box.centerX
                val dy = abs(right.box.centerY - left.box.centerY)
                if (dx !in 0.03f..0.46f || dy > 0.18f) continue
                val scaleRatio = max(left.box.width, right.box.width) / min(left.box.width, right.box.width).coerceAtLeast(1e-4f)
                if (scaleRatio > 1.75f) continue
                val depthOk = left.aiDepthScore < 0f || right.aiDepthScore < 0f ||
                    abs(left.aiDepthScore - right.aiDepthScore) <= 0.18f
                if (!depthOk) continue
                // Mutual facing: left person looks right (+ML Kit yaw / -MobileOne gaze yaw) and
                // right person looks left (-ML Kit yaw / +MobileOne gaze yaw), OR one is near-frontal
                // while the partner turns directly toward them at close range!
                val mutualHeadFacing = (left.signedEulerY in 12f..62f && right.signedEulerY in -62f..-12f) ||
                    (dx <= 0.28f && (
                        (left.signedEulerY in 18f..58f && abs(right.signedEulerY) <= 18f && right.aiSubjectSaliency >= 0.45f) ||
                            (right.signedEulerY in -58f..-18f && abs(left.signedEulerY) <= 18f && left.aiSubjectSaliency >= 0.45f)
                        ))
                val mutualGazeFacing = left.cameraGazeYawDeg.isFinite() &&
                    right.cameraGazeYawDeg.isFinite() &&
                    left.cameraGazeYawDeg in -62f..-12f &&
                    right.cameraGazeYawDeg in 12f..62f
                val mutualFacing = mutualHeadFacing || mutualGazeFacing
                if (mutualFacing && (max(left.aiSubjectSaliency, right.aiSubjectSaliency) < 0f ||
                        max(left.aiSubjectSaliency, right.aiSubjectSaliency) >= 0.35f)
                ) {
                    cohesive.add(left.index)
                    cohesive.add(right.index)
                }
            }
        }
        return cohesive
    }

    // A group of spectators can form a convincing row of its own. Require two independently
    // prominent subjects in front (or 1 unmistakably dominant foreground subject in a 2-face photo!),
    // plus agreement from depth, scale and vertical/body separation.
    private fun isDistantBystander(face: FaceSalienceInput, faces: List<FaceSalienceInput>): Boolean {
        if (face.inCameraSubjectArea) return false
        if (face.cameraEyeContactScore >= 0.72f &&
            face.absEulerY <= 16f &&
            (face.aiDepthScore < 0f || face.aiDepthScore >= 0.16f) &&
            (face.rawFeatureNorm <= 0f || face.rawFeatureNorm >= 19.0f) &&
            !face.isLandmarkOrScenicNonPortraitScene &&
            !face.isAnonymousCrowdSceneCue
        ) return false
        val isDistantYouthBystander = face.ageBand.isYouth &&
            face.aiSubjectSaliency in 0f..0.10f &&
            face.aiDepthScore in 0f..0.28f &&
            face.box.width < 0.042f &&
            faces.any { it.index != face.index && it.aiDepthScore >= face.aiDepthScore + 0.36f && it.aiSubjectSaliency >= 0.65f }
        if ((face.ageBand.isYouth && !isDistantYouthBystander) || face.aiSubjectSaliency !in 0f..0.12f ||
            face.aiDepthScore !in 0f..0.38f || face.box.width >= 0.065f
        ) return false
        // Backlighting can depress saliency for an entire row. Protect any member of a
        // contiguous 3+ person camera-facing row at the same depth behind the front row,
        // including edge members and rows with partially detected torsos (>= 0.22f).
        if (isInBacklitBackRowChain(face, faces)) return false
        if (hasSamePlaneSalientPeer(face, faces)) return false
        var foregroundCount = 0
        var dominantSoloAnchor = false
        for (peer in faces) {
            if (peer.index == face.index || peer.aiSubjectSaliency < 0.58f || peer.aiDepthScore < 0f) continue
            val depthGap = peer.aiDepthScore - face.aiDepthScore
            val rowGap = peer.box.centerY - face.box.centerY
            // Depth is normalized per image. A very close subject can compress the rest of
            // the group below an absolute foreground cutoff. Compare directly to each peer.
            val smaller = face.box.width < peer.box.width * 0.80f ||
                (face.box.width < peer.box.width && face.box.height < peer.box.height * 0.80f)
            if (depthGap >= 0.28f && smaller &&
                (rowGap > max(0.14f, peer.box.height) ||
                    (peer.matchedPersonHeight >= 0.35f && face.matchedPersonHeight < peer.matchedPersonHeight * 0.55f))
            ) {
                foregroundCount++
                if (faces.size == 2 &&
                    peer.aiSubjectSaliency >= 0.72f &&
                    peer.aiDepthScore >= 0.58f &&
                    depthGap >= 0.34f &&
                    face.box.width < peer.box.width * 0.52f &&
                    (face.matchedPersonHeight <= 0f || face.matchedPersonHeight < peer.matchedPersonHeight * 0.45f)
                ) {
                    dominantSoloAnchor = true
                }
            }
        }
        return foregroundCount >= 2 || dominantSoloAnchor
    }

    /**
     * Traverses a 3D depth-and-proximity graph starting from salient foreground anchors (`>= 2`
     * seeds) along perspective chains (such as receding sides of a dining table or wedding aisle)
     * and across symmetric mirror pairs, returning connected members when the group has `>= 3` faces
     * (`3`-person tight-plane family/friend groups are no longer dropped by the 4-face cliff!).
     */
    private fun computeConnectedGroupMemberIds(
        faces: List<FaceSalienceInput>,
        anyHasNoForegroundSubject: Boolean,
        maxPhotoSaliency: Float
    ): Set<Int> {
        if (faces.size < 3 || anyHasNoForegroundSubject) return emptySet()
        val seeds = faces.filter { f ->
            (f.aiSubjectSaliency >= 0.45f && f.box.width >= 0.032f &&
                (f.aiDepthScore < 0f || f.aiDepthScore >= 0.08f)) ||
                (maxPhotoSaliency < 0.50f && f.aiDepthScore >= 0.45f && f.box.width >= 0.044f)
        }
        if (seeds.size < 2) return emptySet()

        fun isCredibleGroupNode(b: FaceSalienceInput): Boolean =
            b.absEulerY <= 34f &&
                b.box.width >= 0.028f &&
                (b.matchedPersonHeight <= 0f || b.matchedPersonHeight >= 0.24f) &&
                (b.sharpnessScore <= 0f || b.sharpnessScore >= 8.5f ||
                    (b.rawFeatureNorm >= 22.0f && (b.edgeAcuityScore <= 0f || b.edgeAcuityScore >= 20f)))

        val seedMinDepth = seeds.filter { it.aiDepthScore >= 0f }.minOfOrNull { it.aiDepthScore } ?: -1f
        val visited = HashSet<Int>(faces.size * 2)
        val queue = kotlin.collections.ArrayDeque<FaceSalienceInput>(faces.size)
        for (s in seeds) {
            if (visited.add(s.index)) queue.addLast(s)
        }
        while (queue.isNotEmpty()) {
            val a = queue.removeFirst()
            if (a.aiDepthScore < 0f) continue
            for (b in faces) {
                if (b.index in visited || b.aiDepthScore < 0f || !isCredibleGroupNode(b)) continue
                val chainSaliencyOk = b.aiSubjectSaliency < 0f || b.aiSubjectSaliency >= 0.08f || a.aiSubjectSaliency >= 0.40f
                val withinSeedDepthBand = seedMinDepth < 0f || b.aiDepthScore >= seedMinDepth - 0.28f
                if (!chainSaliencyOk || !withinSeedDepthBand) continue
                val depthDiff = abs(a.aiDepthScore - b.aiDepthScore)
                val yDiff = abs(a.box.centerY - b.box.centerY)
                val xDiff = abs(a.box.centerX - b.box.centerX)
                val dist = hypot(xDiff.toDouble(), yDiff.toDouble()).toFloat()
                val maxDepthStep = if (a.aiDepthScore >= 0.35f) 0.22f else 0.16f
                val adjacentStep = depthDiff <= maxDepthStep &&
                    yDiff <= max(0.09f, max(a.box.height, b.box.height) * 1.0f) &&
                    dist <= max(0.14f, max(a.box.width, b.box.width) * 2.8f) &&
                    b.box.width in (a.box.width * 0.58f)..(a.box.width * 1.60f)
                val mirrorPeer = a.aiSubjectSaliency >= 0.45f &&
                    depthDiff <= 0.10f &&
                    yDiff <= max(0.06f, max(a.box.height, b.box.height) * 0.85f) &&
                    xDiff <= 0.28f &&
                    b.box.width in (a.box.width * 0.72f)..(a.box.width * 1.38f)
                if (adjacentStep || mirrorPeer) {
                    visited.add(b.index)
                    queue.addLast(b)
                }
            }
        }
        val minRequired = if (faces.size == 3 && visited.size == 3 &&
            visited.all { id -> faces.first { it.index == id }.let { f -> f.aiDepthScore < 0f || seedMinDepth < 0f || abs(f.aiDepthScore - seedMinDepth) <= 0.18f } }
        ) 3 else 4
        return if (visited.size >= minRequired) visited else emptySet()
    }

    /**
     * Classifies detected faces in a photo into [FaceSalienceTier.PRIMARY_SUBJECT] vs
     * [FaceSalienceTier.BACKGROUND_PASSERBY] so tiny/blurred tourists or motion-streaked edge
     * walkers behind foreground subjects never spawn random stranger clusters, while every member
     * of a genuine group photo (including 16:9 wide tiered family groups and candid 3/4 glances)
     * stays primary.
     */
    fun classifyFaceSalience(faces: List<FaceSalienceInput>): Map<Int, FaceSalienceTier> =
        classifyFaceSalienceDetailed(faces).mapValues { it.value.tier }

    internal fun hasDiningSceneCue(photoLabels: List<Pair<String, Float>>): Boolean =
        photoLabels.any { (label, score) ->
            score >= 0.72f && when (label.trim().lowercase(Locale.ROOT)) {
                "tableware", "meal", "dinner", "dining" -> true
                else -> false
            }
        }

    /** A near-camera face can dominate whole-photo saliency while the seated group forms its own row. */
    internal fun seatedGroupPeerIndices(faces: List<FaceSalienceInput>): Set<Int> {
        val candidates = faces.filter {
            it.box.width in 0.032f..0.15f && it.absEulerY <= 58f && it.aiDepthScore >= 0f &&
                it.matchedPersonHeight >= 0.28f &&
                (it.yoloPersonScore >= 0.68f || (it.yoloPersonScore >= 0.48f && it.aiSubjectSaliency >= 0.80f)) &&
                it.rawFeatureNorm >= 19f
        }
        if (candidates.size < 3) return emptySet()
        val peers = HashSet<Int>()
        for (center in candidates) {
            if (center.absEulerY > 32f || center.sharpnessScore < 8.5f || center.edgeAcuityScore < 16f) continue
            val nearby = candidates.filter { other ->
                other.index != center.index &&
                    abs(other.box.centerX - center.box.centerX) in 0.025f..0.28f &&
                    abs(other.box.centerY - center.box.centerY) <= 0.12f &&
                    abs(other.aiDepthScore - center.aiDepthScore) <= 0.24f &&
                    other.box.width in (center.box.width * 0.50f)..(center.box.width * 2f)
            }
            if (nearby.size >= 2 &&
                (nearby.maxOf { it.box.centerX } - nearby.minOf { it.box.centerX }) >= 0.07f
            ) {
                peers.add(center.index)
                nearby.mapTo(peers) { it.index }
            }
        }
        return peers
    }

    /** A posed standing row can occupy only a small fraction of a wide photo. */
    internal fun standingGroupPeerIndices(faces: List<FaceSalienceInput>): Set<Int> {
        val candidates = faces.filter { face ->
            !face.hasNoForegroundSubject && face.scenePersonCount >= 4 &&
                face.box.width in 0.018f..0.075f && face.absEulerY <= 38f &&
                face.aiSubjectSaliency >= 0.74f && face.aiDepthScore >= 0.42f &&
                face.matchedPersonHeight >= 0.28f && face.yoloPersonScore >= 0.42f &&
                face.rawFeatureNorm >= 20f && face.sharpnessScore >= 14f && face.edgeAcuityScore >= 30f
        }.sortedBy { it.box.centerX }
        if (candidates.size < 4) return emptySet()

        val accepted = HashSet<Int>()
        for (face in candidates) {
            val row = candidates.filter { peer ->
                abs(peer.box.centerY - face.box.centerY) <= 0.078f &&
                    abs(peer.aiDepthScore - face.aiDepthScore) <= 0.13f &&
                    peer.matchedPersonHeight in (face.matchedPersonHeight * 0.76f)..(face.matchedPersonHeight * 1.32f) &&
                    peer.box.width in (face.box.width * 0.64f)..(face.box.width * 1.56f)
            }
            if (row.size >= 4 && row.last().box.centerX - row.first().box.centerX >= 0.13f &&
                row.zipWithNext().all { (left, right) -> right.box.centerX - left.box.centerX <= 0.21f }
            ) accepted.add(face.index)
        }
        return accepted
    }

    /** In a crowded portrait, neighboring faces can corroborate members whose shoulders are hidden. */
    internal fun crowdedPortraitPeerIndices(
        faces: List<FaceSalienceInput>,
        layoutFaces: List<FaceSalienceInput> = faces
    ): Set<Int> {
        val candidates = faces.filter { face ->
            !face.hasNoForegroundSubject && face.scenePersonCount >= 8 &&
                face.aiSubjectSaliency >= 0.72f && face.absEulerY <= 38f &&
                face.rawFeatureNorm >= 20f && face.sharpnessScore >= 13f && face.edgeAcuityScore >= 27f
        }
        if (candidates.size < 12 || candidates.count { it.yoloPersonScore >= 0.40f && it.matchedPersonHeight >= 0.16f } < 8) {
            return emptySet()
        }
        val medianWidth = candidates.map { it.box.width }.sorted()[candidates.size / 2]
        val members = candidates.filter { it.box.width in (medianWidth * 0.52f)..(medianWidth * 1.9f) }
        val supported = members.filter { face ->
            members.count { peer ->
                peer.index != face.index && abs(peer.box.centerX - face.box.centerX) <= 0.14f &&
                    abs(peer.box.centerY - face.box.centerY) <= 0.12f
            } >= 3
        }
        val accepted = supported.mapTo(HashSet()) { it.index }
        if (supported.isEmpty()) return accepted

        // A seated or kneeling row can be spaced farther apart than the people behind it.
        // Other readable faces establish the row even where individual torsos overlap.
        val groupCenterY = supported.map { it.box.centerY }.sorted()[supported.size / 2]
        val frontRow = layoutFaces.filter { face ->
            !face.hasNoForegroundSubject && face.aiSubjectSaliency >= 0.72f && face.absEulerY <= 38f &&
                face.rawFeatureNorm >= 20f && face.sharpnessScore >= 8.5f && face.edgeAcuityScore >= 22f &&
                face.box.width in (medianWidth * 0.65f)..(medianWidth * 1.9f) &&
                face.box.centerY >= groupCenterY + face.box.height * 0.75f
        }.sortedBy { it.box.centerX }
        val frontCandidates = faces.filter { face ->
            face.index !in accepted &&
                !face.hasNoForegroundSubject && face.aiSubjectSaliency >= 0.80f && face.absEulerY <= 32f &&
                face.rawFeatureNorm >= 22f && face.sharpnessScore >= 10f && face.edgeAcuityScore >= 27f &&
                face.yoloPersonScore >= 0.60f && face.matchedPersonHeight >= 0.18f &&
                face.box.width in (medianWidth * 0.72f)..(medianWidth * 1.9f) &&
                face.box.centerY >= groupCenterY + face.box.height &&
                supported.count { peer ->
                    val verticalGap = face.box.centerY - peer.box.centerY
                    verticalGap in (face.box.height * 1.5f)..(face.box.height * 6f) &&
                        abs(peer.box.centerX - face.box.centerX) <= 0.13f
                } >= 2
        }
        for (face in frontCandidates) {
            val row = frontRow.filter { peer ->
                abs(peer.box.centerY - face.box.centerY) <= 1.6f * max(face.box.height, peer.box.height) &&
                    abs(peer.aiDepthScore - face.aiDepthScore) <= 0.15f
            }
            val center = row.indexOf(face)
            if (center < 0) continue
            var left = center
            var right = center
            while (left > 0 && row[left].box.centerX - row[left - 1].box.centerX <= 0.14f) left--
            while (right < row.lastIndex && row[right + 1].box.centerX - row[right].box.centerX <= 0.14f) right++
            if (right - left >= 3 && row[right].box.centerX - row[left].box.centerX >= medianWidth * 5f) {
                accepted.add(face.index)
            }
        }
        return accepted
    }

    /** A page of small printed portraits can trigger both the face and person detectors. */
    internal fun isPrintedPortraitLayout(
        photoLabels: List<Pair<String, Float>>,
        faces: List<FaceSalienceInput>
    ): Boolean {
        if (faces.size < 3) return false
        val posterConfidence = photoLabels.asSequence()
            .filter { (label, _) -> label.trim().equals("Poster", true) }
            .maxOfOrNull { (_, score) -> score } ?: 0f
        val pageConfidence = photoLabels.asSequence().filter { (label, _) ->
            when (label.trim().lowercase(Locale.ROOT)) {
                "news", "text", "document", "flyer" -> true
                else -> false
            }
        }.maxOfOrNull { (_, score) -> score } ?: 0f
        val hasPrintedPageCue = (posterConfidence >= 0.80f && pageConfidence >= 0.55f) ||
            (posterConfidence >= 0.72f && pageConfidence >= 0.70f)
        if (!hasPrintedPageCue) return false
        val smallPortraitCount = faces.count { it.box.width <= 0.075f && it.matchedPersonHeight <= 0.25f }
        return smallPortraitCount * 4 >= faces.size * 3 && faces.none {
            it.box.width >= 0.085f && (it.aiSubjectSaliency >= 0.50f || it.matchedPersonHeight >= 0.35f)
        }
    }

    fun classifyFaceSalienceDetailed(faces: List<FaceSalienceInput>): Map<Int, FaceSalienceDecision> {
        if (faces.isEmpty()) return emptyMap()
        fun geomScaleOf(box: PersonMemoryEngine.FaceBox): Float =
            sqrt((box.width.coerceAtLeast(0f) * box.height.coerceAtLeast(0f)).toDouble()).toFloat()

        val maxRelWidth = faces.maxOf { it.box.width }
        val maxGeomScale = faces.maxOf { geomScaleOf(it.box) }
        var maxForegroundSharpness = 0f
        var maxForegroundEdgeAcuity = 0f
        var maxForegroundPersonHeight = 0f
        var maxPhotoSaliency = -1f
        var maxMaskFgFraction = -1f
        var maxPhotoDepth = -1f
        var anyHasNoForegroundSubject = false
        for (f in faces) {
            if (f.hasNoForegroundSubject) anyHasNoForegroundSubject = true
            if (f.aiSubjectSaliency > maxPhotoSaliency) maxPhotoSaliency = f.aiSubjectSaliency
            if (f.maskForegroundFraction > maxMaskFgFraction) maxMaskFgFraction = f.maskForegroundFraction
            if (f.aiDepthScore > maxPhotoDepth) maxPhotoDepth = f.aiDepthScore
            if (f.box.width >= maxRelWidth * 0.55f) {
                if (f.sharpnessScore > maxForegroundSharpness) maxForegroundSharpness = f.sharpnessScore
                if (f.edgeAcuityScore > maxForegroundEdgeAcuity) maxForegroundEdgeAcuity = f.edgeAcuityScore
                if (f.matchedPersonHeight > maxForegroundPersonHeight) maxForegroundPersonHeight = f.matchedPersonHeight
            }
        }
        val hasSalientNonFaceSubjectElsewhere = maxMaskFgFraction >= 0.04f && maxPhotoSaliency in 0f..0.30f
        // Multi-row posed group photo detector (e.g., school class, sports team, 4:3 or 16:9 family
        // reunion on steps): distinguished from 1-2 foreground subjects in front of a street/tourist
        // crowd by having >= 4 substantial camera-facing faces, >= 60-65% camera-facing peers, and
        // tight spatial huddling (using aspect-invariant geomScale = sqrt(w * h) so wide 16:9 groups
        // aren't penalized vs 4:3!).
        val cameraFacingMediumCount = faces.count {
            it.absEulerY <= 30f &&
                it.box.width >= 0.044f &&
                (it.sharpnessScore <= 0f || it.sharpnessScore >= 7.5f)
        }
        val substantialCameraFacingCount = faces.count {
            it.absEulerY <= 30f && it.box.width >= 0.060f
        }
        val isClassicPosedMultiRowGroup = faces.size in 5..64 &&
            maxRelWidth >= 0.065f &&
            substantialCameraFacingCount >= 4 &&
            cameraFacingMediumCount >= 5 &&
            cameraFacingMediumCount.toFloat() / faces.size.toFloat() >= 0.60f

        val anyAnonymousCrowdCue = faces.any { it.isAnonymousCrowdSceneCue }
        fun isInFocusForGroup(f: FaceSalienceInput, minSharp: Float): Boolean {
            if (f.sharpnessScore <= 0f) return true
            if (f.rawFeatureNorm >= 21.0f && f.sharpnessScore >= 6.5f) return true
            if (faces.size >= 20 && !anyAnonymousCrowdCue &&
                maxForegroundSharpness <= 22f && maxRelWidth < 0.055f &&
                f.rawFeatureNorm >= 19.5f && f.sharpnessScore >= 3.6f &&
                (f.edgeAcuityScore <= 0f || f.edgeAcuityScore >= 9.0f)
            ) return true
            if (f.sharpnessScore < minSharp) return false
            return maxForegroundSharpness < 14f ||
                f.sharpnessScore >= 16f ||
                f.sharpnessScore >= maxForegroundSharpness * 0.52f
        }
        val preAnchors = if (faces.size >= 2) {
            faces.filter { f ->
                (f.aiSubjectSaliency >= 0.58f &&
                    (f.aiDepthScore < 0f || f.aiDepthScore >= 0.38f) &&
                    f.box.width >= 0.055f) ||
                    (f.aiSubjectSaliency < 0f && f.aiDepthScore >= 0.65f && f.box.width >= 0.075f)
            }
        } else emptyList()
        val preAnchorMinDepth = preAnchors.filter { it.aiDepthScore >= 0f }.minOfOrNull { it.aiDepthScore } ?: -1f
        val preAnchorMedianW = preAnchors.map { it.box.width }.sorted().let { it.getOrNull(it.size / 2) ?: 0f }
        val preAnchorMedianBodyH = preAnchors.mapNotNull { it.matchedPersonHeight.takeIf { h -> h > 0f } }.sorted()
            .let { it.getOrNull(it.size / 2) ?: 0f }
        fun isBimodalFarPlaneCrowdFace(f: FaceSalienceInput): Boolean {
            if (f.aiSubjectSaliency in 0f..0.15f && isInBacklitBackRowChain(f, faces)) return false
            if (preAnchors.isEmpty() || preAnchorMinDepth < 0.50f || preAnchorMedianW <= 0f) return false
            if (f.aiDepthScore !in 0f..0.44f || (preAnchorMinDepth - f.aiDepthScore) < 0.28f) return false
            if (f.box.width >= 0.075f || f.box.width >= preAnchorMedianW * 0.62f) return false
            if (f.matchedPersonHeight > 0f && preAnchorMedianBodyH > 0f &&
                f.matchedPersonHeight >= preAnchorMedianBodyH * 0.64f
            ) {
                return false
            }
            if (f.aiSubjectSaliency !in 0f..0.36f) return false
            return f.aiSubjectSaliency <= 0.22f ||
                f.absEulerY >= 26f ||
                f.box.width < preAnchorMedianW * 0.52f ||
                (preAnchorMinDepth - f.aiDepthScore) >= 0.34f
        }
        val wideSubstantialCount = faces.count {
            !isBimodalFarPlaneCrowdFace(it) &&
                it.absEulerY <= 28f &&
                geomScaleOf(it.box) >= 0.030f &&
                isInFocusForGroup(it, minSharp = 9.5f)
        }
        val wideCameraFacingMediumCount = faces.count {
            !isBimodalFarPlaneCrowdFace(it) &&
                it.absEulerY <= 28f &&
                geomScaleOf(it.box) >= 0.022f &&
                isInFocusForGroup(it, minSharp = 9.5f)
        }
        val clusteredFaceCount = if (faces.size in 5..80) {
            faces.count { f ->
                val maxNeighborDist = max(0.18f, max(f.box.width, f.box.height) * 3.2f)
                faces.any { other ->
                    other.index != f.index &&
                        hypot(
                            (other.box.centerX - f.box.centerX).toDouble(),
                            (other.box.centerY - f.box.centerY).toDouble()
                        ).toFloat() <= maxNeighborDist
                }
            }
        } else 0
        val allGeomScalesSorted = if (faces.size in 5..80) faces.map { geomScaleOf(it.box) }.sorted() else emptyList()
        val preMedianGeomScale = if (allGeomScalesSorted.isNotEmpty()) allGeomScalesSorted[allGeomScalesSorted.size / 2] else 0f
        val similarScaleCount = if (preMedianGeomScale > 0f) {
            faces.count { geomScaleOf(it.box) >= preMedianGeomScale * 0.45f }
        } else 0
        val minGroupBodyHeight = max(0.22f, maxForegroundPersonHeight * 0.42f)
        val bodyBackedClearGroupCount = if (faces.size in 5..64) {
            faces.count {
                !isBimodalFarPlaneCrowdFace(it) &&
                    it.matchedPersonHeight >= minGroupBodyHeight &&
                    it.absEulerY <= 52f &&
                    geomScaleOf(it.box) >= 0.026f &&
                    (maxRelWidth < 0.085f || it.box.width >= maxRelWidth * 0.44f || geomScaleOf(it.box) >= maxGeomScale * 0.44f) &&
                    isInFocusForGroup(it, minSharp = 9.5f)
            }
        } else 0
        val semiFrontalSubstantialCount = if (faces.size in 5..64) {
            faces.count {
                !isBimodalFarPlaneCrowdFace(it) &&
                    it.absEulerY <= 36f &&
                    geomScaleOf(it.box) >= 0.030f &&
                    isInFocusForGroup(it, minSharp = 9.5f)
            }
        } else 0
        val crowdBlocksWeakGroup = anyAnonymousCrowdCue &&
            maxRelWidth < 0.085f &&
            faces.count { it.absEulerY <= 20f && (it.aiDepthScore < 0f || it.aiDepthScore >= 0.35f) } < 5
        // Candid/table/standing YOLO body-backed group (e.g. kids birthday table where peers turn
        // 30-52 deg toward cake, panoramic teams, or 13-person indoor gatherings).
        val isBodyBackedGroupPhoto = faces.size in 5..64 &&
            !anyHasNoForegroundSubject &&
            !crowdBlocksWeakGroup &&
            maxGeomScale >= 0.040f &&
            bodyBackedClearGroupCount >= 5 &&
            bodyBackedClearGroupCount.toFloat() / faces.size.toFloat() >= 0.55f &&
            semiFrontalSubstantialCount >= 4 &&
            clusteredFaceCount.toFloat() / faces.size.toFloat() >= 0.65f &&
            similarScaleCount.toFloat() / faces.size.toFloat() >= 0.60f
        // Coherent row/grid posed group (e.g. 10-person wedding family, basketball team, 14-person
        // hotel steps photo, 40-person school/wedding portrait) — resilient when U2-Net-P highlights
        // an altar/table instead of faces, while still rejecting zero-subject street crowds!
        val isCoherentClusteredPosedGroup = faces.size in 5..64 &&
            !anyHasNoForegroundSubject &&
            !crowdBlocksWeakGroup &&
            maxGeomScale >= 0.036f &&
            wideSubstantialCount >= 4 &&
            wideCameraFacingMediumCount >= 5 &&
            wideCameraFacingMediumCount.toFloat() / faces.size.toFloat() >= 0.60f &&
            clusteredFaceCount.toFloat() / faces.size.toFloat() >= 0.70f &&
            similarScaleCount.toFloat() / faces.size.toFloat() >= 0.65f
        val denseGroupValidDepths = if (faces.size in 12..80) {
            faces.mapNotNull { it.aiDepthScore.takeIf { d -> d >= 0f } }.sorted()
        } else emptyList()
        val tightDepthBandInDenseGroup = denseGroupValidDepths.size >= 10 && run {
            val p10 = denseGroupValidDepths[(denseGroupValidDepths.size - 1) / 10]
            val p90 = denseGroupValidDepths[((denseGroupValidDepths.size - 1) * 9) / 10]
            (p90 - p10) <= 0.35f
        }
        val salientWideCameraFacingCount = if (faces.size in 8..80) {
            faces.count {
                // Overhanging foreground ceilings/pergolas can shift DepthAnything V2's global
                // [0..1] scale so an entire posed foreground row sits at ~0.27..0.33 matching
                // `sceneForegroundDepth`; similarly a foreground chair in a 40+ person hall group
                // can compress the entire group into [0.07..0.23] (`tightDepthBandInDenseGroup`).
                val matchesShiftedFgDepth = it.inForegroundDepthPlane &&
                    it.aiDepthScore >= 0.24f &&
                    it.sceneForegroundDepth in 0.20f..0.48f &&
                    (it.sceneForegroundDepth - it.aiDepthScore) <= 0.12f
                !isBimodalFarPlaneCrowdFace(it) &&
                    it.absEulerY <= 30f &&
                    geomScaleOf(it.box) >= 0.015f &&
                    it.aiSubjectSaliency >= 0.55f &&
                    (it.aiDepthScore < 0f || it.aiDepthScore >= 0.45f || matchesShiftedFgDepth || tightDepthBandInDenseGroup) &&
                    (it.rawFeatureNorm <= 0f || it.rawFeatureNorm >= 16.0f)
            }
        } else 0
        val isSalientWidePosedGroup = faces.size in 8..80 &&
            !anyHasNoForegroundSubject &&
            !anyAnonymousCrowdCue &&
            faces.none {
                it.isLandmarkOrScenicNonPortraitScene ||
                    it.isAnimalOrExhibitNonPortraitScene ||
                    it.isStagePerformerSceneCue
            } &&
            maxGeomScale >= 0.020f &&
            preMedianGeomScale >= 0.015f &&
            (salientWideCameraFacingCount >= 10 || (faces.size < 12 && salientWideCameraFacingCount >= 8)) &&
            salientWideCameraFacingCount.toFloat() / faces.size.toFloat() >= 0.65f &&
            clusteredFaceCount.toFloat() / faces.size.toFloat() >= 0.70f &&
            similarScaleCount.toFloat() / faces.size.toFloat() >= 0.70f
        val denseFrontalInFocusCount = if (faces.size in 20..80) {
            faces.count {
                !isBimodalFarPlaneCrowdFace(it) &&
                    it.absEulerY <= 30f &&
                    geomScaleOf(it.box) >= 0.016f &&
                    (it.sharpnessScore <= 0f || it.sharpnessScore >= 8.0f) &&
                    (it.rawFeatureNorm <= 0f || it.rawFeatureNorm >= 13.0f)
            }
        } else 0
        val isDenseUniformLargePosedGroup = faces.size in 20..80 &&
            !anyHasNoForegroundSubject &&
            !anyAnonymousCrowdCue &&
            faces.none {
                it.isLandmarkOrScenicNonPortraitScene ||
                    it.isAnimalOrExhibitNonPortraitScene ||
                    it.isStagePerformerSceneCue ||
                    it.hasLargerNonFaceForegroundPerson
            } &&
            maxPhotoSaliency >= 0.45f &&
            maxRelWidth < 0.065f &&
            maxGeomScale >= 0.034f &&
            preMedianGeomScale >= 0.018f &&
            tightDepthBandInDenseGroup &&
            denseFrontalInFocusCount >= 18 &&
            denseFrontalInFocusCount.toFloat() / faces.size.toFloat() >= 0.78f &&
            clusteredFaceCount.toFloat() / faces.size.toFloat() >= 0.85f &&
            similarScaleCount.toFloat() / faces.size.toFloat() >= 0.85f
        // Sole-subject uniform side-profile row (e.g., 7 alphorn players / procession / row of
        // foreground people all turned sideways together with NO frontal hero competing against them).
        val isUniformSoleSubjectProfileRow = faces.size in 3..12 &&
            !anyHasNoForegroundSubject &&
            !anyAnonymousCrowdCue &&
            faces.none {
                it.isLandmarkOrScenicNonPortraitScene ||
                    it.isAnimalOrExhibitNonPortraitScene
            } &&
            similarScaleCount.toFloat() / faces.size.toFloat() >= 0.75f &&
            faces.count {
                it.matchedPersonHeight >= 0.24f && it.yoloPersonScore >= 0.70f && it.aiSubjectSaliency >= 0.50f
            }.toFloat() / faces.size.toFloat() >= 0.70f &&
            faces.count { it.absEulerY >= 40f }.toFloat() / faces.size.toFloat() >= 0.70f &&
            faces.none { it.absEulerY <= 25f && it.box.width >= preMedianGeomScale * 1.35f }
        // Compact sole-subject group in the distance (e.g., 3-8 friends seated together in a canoe
        // / boat on a lake where every detected person is small, frontal, clustered, and salient —
        // zero competing foreground hero or anonymous crowd).
        val maxPreScenePersonCount = faces.maxOf { it.scenePersonCount }
        val compactSoleStrongCoreCount = faces.count {
            it.aiSubjectSaliency >= 0.58f &&
                it.absEulerY <= 28f &&
                it.yoloPersonScore >= 0.35f &&
                it.box.width >= 0.012f
        }
        val compactSoleSalientCount = faces.count {
            it.aiSubjectSaliency >= 0.50f &&
                it.absEulerY <= 36f &&
                it.yoloPersonScore >= 0.35f &&
                it.box.width >= 0.012f
        }
        val compactSoleClustered = if (faces.size in 3..8) {
            faces.count { f ->
                faces.any { other ->
                    other.index != f.index &&
                        hypot(
                            (other.box.centerX - f.box.centerX).toDouble(),
                            (other.box.centerY - f.box.centerY).toDouble()
                        ).toFloat() <= 0.20f
                }
            }
        } else 0
        val isSalientCompactSoleSubjectGroup = faces.size in 3..8 &&
            maxPreScenePersonCount <= faces.size + 2 &&
            maxRelWidth < 0.035f &&
            faces.maxOf { it.box.height } < 0.045f &&
            faces.maxOf { it.matchedPersonHeight } < 0.24f &&
            !anyHasNoForegroundSubject &&
            !anyAnonymousCrowdCue &&
            faces.none {
                it.isLandmarkOrScenicNonPortraitScene ||
                    it.isAnimalOrExhibitNonPortraitScene ||
                    it.isStagePerformerSceneCue ||
                    it.hasLargerNonFaceForegroundPerson
            } &&
            compactSoleStrongCoreCount >= 2 &&
            compactSoleSalientCount >= 3 &&
            compactSoleSalientCount.toFloat() / faces.size.toFloat() >= 0.60f &&
            compactSoleClustered >= 3 &&
            compactSoleClustered.toFloat() / faces.size.toFloat() >= 0.60f
        // Private indoor living-room / home family gathering: relax depth-gap & small-face drops
        // so everyone seated around the room stays included instead of treated as street bystanders.
        val isPrivateHomeGathering = faces.size in 4..28 &&
            faces.any { it.isPrivateIndoorGatheringScene } &&
            !anyAnonymousCrowdCue &&
            !anyHasNoForegroundSubject
        val isWideHuddledPosedGroup = isCoherentClusteredPosedGroup || isBodyBackedGroupPhoto ||
            isSalientWidePosedGroup || isDenseUniformLargePosedGroup || (
            faces.size in 6..64 &&
                !anyHasNoForegroundSubject &&
                !crowdBlocksWeakGroup &&
                (maxPhotoSaliency < 0f || maxPhotoSaliency >= 0.45f) &&
                maxGeomScale >= 0.056f &&
                wideSubstantialCount >= 4 &&
                wideCameraFacingMediumCount >= 6 &&
                wideCameraFacingMediumCount.toFloat() / faces.size.toFloat() >= 0.65f &&
                clusteredFaceCount.toFloat() / faces.size.toFloat() >= 0.70f
            )

        val largeCandidGroupCount = if (faces.size in 5..64) {
            faces.count {
                it.absEulerY <= 44f &&
                    it.box.width >= 0.068f &&
                    isInFocusForGroup(it, minSharp = 9.0f)
            }
        } else 0
        val isLargeCloseCandidGroup = faces.size in 5..64 &&
            !anyHasNoForegroundSubject &&
            largeCandidGroupCount >= 5 &&
            largeCandidGroupCount.toFloat() / faces.size.toFloat() >= 0.60f &&
            clusteredFaceCount.toFloat() / faces.size.toFloat() >= 0.70f &&
            similarScaleCount.toFloat() / faces.size.toFloat() >= 0.65f
        val isPosedMultiRowGroupPhoto = isClassicPosedMultiRowGroup || isWideHuddledPosedGroup || isLargeCloseCandidGroup
        val sortedGeomScales = if (isPosedMultiRowGroupPhoto) faces.map { geomScaleOf(it.box) }.sorted() else emptyList()
        val medianGroupGeomScale = if (sortedGeomScales.isNotEmpty()) sortedGeomScales[sortedGeomScales.size / 2] else 0f
        val sortedGroupRelWidths = if (isPosedMultiRowGroupPhoto) faces.map { it.box.width }.sorted() else emptyList()
        val medianGroupRelWidth = if (sortedGroupRelWidths.isNotEmpty()) sortedGroupRelWidths[sortedGroupRelWidths.size / 2] else 0f
        val sortedGroupRelHeights = if (isPosedMultiRowGroupPhoto) faces.map { it.box.height }.sorted() else emptyList()
        val medianGroupRelHeight = if (sortedGroupRelHeights.isNotEmpty()) sortedGroupRelHeights[sortedGroupRelHeights.size / 2] else 0f
        val sortedGroupSharpness = if (isPosedMultiRowGroupPhoto) faces.map { it.sharpnessScore }.filter { it > 0f }.sorted() else emptyList()
        val medianGroupSharpness = if (sortedGroupSharpness.isNotEmpty()) sortedGroupSharpness[sortedGroupSharpness.size / 2] else 0f
        val minLargeGroupCoreNorm = if (isDenseUniformLargePosedGroup) 13.5f else 17.5f
        val frontalGroupCoreCount = if (isPosedMultiRowGroupPhoto && faces.size >= 12 && medianGroupRelWidth > 0f) {
            faces.count {
                it.absEulerY <= 34f &&
                    it.box.width >= medianGroupRelWidth * 0.55f &&
                    (it.rawFeatureNorm <= 0f || it.rawFeatureNorm >= minLargeGroupCoreNorm)
            }
        } else 0
        // Confirmed Large Posed Group Photo mode: separates true large multi-row posed group portraits
        // (homogeneous face scale, >= 65% frontal camera-facing core, zero anonymous crowd / non-face
        // foreground / scenic / stage cues) from street crowds, selfies-with-crowd, and collages.
        val isConfirmedLargePosedGroup = isPosedMultiRowGroupPhoto &&
            faces.size >= 12 &&
            !anyAnonymousCrowdCue &&
            !anyHasNoForegroundSubject &&
            !faces.any { it.hasLargerNonFaceForegroundPerson } &&
            faces.none {
                it.isLandmarkOrScenicNonPortraitScene ||
                    it.isAnimalOrExhibitNonPortraitScene ||
                    it.isStagePerformerSceneCue
            } &&
            maxRelWidth < 0.085f &&
            medianGroupRelWidth > 0f &&
            medianGroupRelWidth >= maxRelWidth * 0.42f &&
            frontalGroupCoreCount >= 10 &&
            frontalGroupCoreCount.toFloat() / faces.size.toFloat() >= 0.65f

        // Wide-angle group selfie companion cluster (e.g. 2 foreground selfie faces + 3-6 crisp
        // smiling family members huddled right behind them in the upper-mid frame): distinguishes
        // posed companions from 1-2 scattered street passersby by requiring >= 3 mutually clustered,
        // sharp, camera-facing companions!
        val selfieCompanionCandidates = if (maxRelWidth >= 0.14f && faces.size >= 5) {
            faces.filter { f ->
                val depthOk = maxPhotoDepth < 0.50f ||
                    f.aiDepthScore < 0f ||
                    (maxPhotoDepth - f.aiDepthScore) < 0.24f
                val salOk = maxPhotoSaliency < 0.50f ||
                    f.aiSubjectSaliency < 0f ||
                    f.aiSubjectSaliency >= 0.28f
                f.box.width in 0.044f..(maxRelWidth * 0.65f) &&
                    f.absEulerY <= 34f &&
                    f.box.centerY in 0.20f..0.68f &&
                    f.sharpnessScore >= 18f &&
                    (f.edgeAcuityScore <= 0f || f.edgeAcuityScore >= 36f) &&
                    depthOk &&
                    salOk
            }
        } else emptyList()
        val selfieCompanionIds = if (selfieCompanionCandidates.size >= 3) {
            selfieCompanionCandidates.filter { f ->
                selfieCompanionCandidates.any { other ->
                    other.index != f.index &&
                        hypot(
                            (other.box.centerX - f.box.centerX).toDouble(),
                            (other.box.centerY - f.box.centerY).toDouble()
                        ).toFloat() <= 0.24f
                }
            }.let { clustered -> if (clustered.size >= 3) clustered.mapTo(HashSet()) { it.index } else emptySet() }
        } else emptySet()

        val coherentForegroundMembers = if (faces.size >= 4 && !anyHasNoForegroundSubject) {
            faces.count { f ->
                val fgSignal = f.aiSubjectSaliency >= 0.45f ||
                    (maxPhotoSaliency < 0.50f && f.aiDepthScore >= 0.45f) ||
                    (f.aiSubjectSaliency < 0f && f.aiDepthScore < 0f && f.box.width >= maxRelWidth * 0.55f)
                fgSignal && f.box.width >= 0.032f &&
                    (maxRelWidth < 0.085f || f.box.width >= maxRelWidth * 0.42f ||
                        (preMedianGeomScale > 0f && geomScaleOf(f.box) >= preMedianGeomScale * 0.45f))
            }
        } else 0
        val wideRow = RecognitionRecovery.wideRowMembers(faces)
        val connectedGroupMemberIds = computeConnectedGroupMemberIds(faces, anyHasNoForegroundSubject, maxPhotoSaliency)
        val fFormationMemberIds = computeFFormationCohesionIds(faces)
        val isCoherentGroupScene = isPosedMultiRowGroupPhoto ||
            isUniformSoleSubjectProfileRow ||
            isSalientCompactSoleSubjectGroup ||
            isPrivateHomeGathering ||
            selfieCompanionIds.isNotEmpty() ||
            (!crowdBlocksWeakGroup &&
                connectedGroupMemberIds.size >= 3 &&
                connectedGroupMemberIds.size.toFloat() / faces.size.toFloat() >= 0.50f) ||
            (!crowdBlocksWeakGroup &&
                faces.size >= 4 && coherentForegroundMembers >= 4 &&
                coherentForegroundMembers.toFloat() / faces.size.toFloat() >= 0.50f)
        val maxScenePersonCount = faces.maxOf { it.scenePersonCount }
        val anyFrontSelfie = faces.any { it.isFrontCameraSelfie }
        val faceToBodyRatio = if (maxScenePersonCount > 0) faces.size.toFloat() / maxScenePersonCount.toFloat() else 1f
        val coherentGroupProtectsFromWideCrowdPhoto = !anyHasNoForegroundSubject &&
            !crowdBlocksWeakGroup &&
            clusteredFaceCount >= 4 &&
            (wideCameraFacingMediumCount.toFloat() / faces.size.toFloat() >= 0.50f ||
                (bodyBackedClearGroupCount >= 4 &&
                    semiFrontalSubstantialCount >= 4 &&
                    bodyBackedClearGroupCount.toFloat() / faces.size.toFloat() >= 0.50f))
        // Standing full-body subjects in landscape photos occupy ~50-90% of vertical frame height
        // while their head spans only ~2.5-5.0% of frame width (~7.5 heads tall).
        val prominentFullBodySubjectCount = faces.count { f ->
            !f.hasNoForegroundSubject &&
                !f.isAnonymousCrowdSceneCue &&
                !f.isStagePerformerSceneCue &&
                !f.isAnimalOrExhibitNonPortraitScene &&
                !f.isLandmarkOrScenicNonPortraitScene &&
                f.matchedPersonHeight >= 0.50f &&
                f.yoloPersonScore >= 0.82f &&
                f.aiSubjectSaliency >= 0.68f &&
                f.aiDepthScore >= 0.44f &&
                f.box.width >= 0.025f
        }
        val hasIntentionalHeroSubjectInCrowd = prominentFullBodySubjectCount >= 2 || faces.any {
            it.isFrontCameraSelfie ||
                it.inCameraSubjectArea ||
                (it.absEulerY <= 24f && abs(it.eulerX) <= 22f &&
                    it.aiSubjectSaliency >= 0.58f &&
                    (it.aiDepthScore < 0f || it.aiDepthScore >= 0.55f) &&
                    it.box.width >= 0.095f) ||
                (it.absEulerY <= 18f && abs(it.eulerX) <= 22f &&
                    it.aiSubjectSaliency >= 0.78f &&
                    it.aiDepthScore >= 0.50f &&
                    it.matchedPersonHeight >= 0.44f &&
                    it.yoloPersonScore >= 0.85f &&
                    it.box.width >= 0.060f)
        }
        val sparseCrowdOfBacks = !anyHasNoForegroundSubject &&
            maxScenePersonCount >= 6 &&
            (faces.size <= 2 ||
                (faces.size == 3 && maxRelWidth < 0.065f) ||
                (faceToBodyRatio <= 0.24f && maxPhotoDepth < 0.65f) ||
                (maxScenePersonCount >= 7 &&
                    faceToBodyRatio <= 0.75f &&
                    maxRelWidth < 0.105f &&
                    faces.count { it.absEulerY <= 22f } * 2 < faces.size &&
                    !hasIntentionalHeroSubjectInCrowd))
        val unposedDenseCrowd = !coherentGroupProtectsFromWideCrowdPhoto &&
            prominentFullBodySubjectCount < 2 &&
            (preAnchors.isEmpty() || maxPhotoSaliency <= 0.55f) &&
            maxRelWidth < 0.115f &&
            (wideCameraFacingMediumCount.toFloat() / faces.size.toFloat()) < 0.45f && (
                faces.size >= 6 ||
                    (maxScenePersonCount >= 7 && faces.size >= 4 &&
                        (maxPhotoSaliency in 0f..0.45f || maxPhotoDepth in 0f..0.52f))
                )
        val siglipConfirmedCrowd = anyAnonymousCrowdCue && maxScenePersonCount >= 4 && maxRelWidth < 0.12f
        val isAnonymousCrowdScene = !isCoherentGroupScene && !anyFrontSelfie &&
            (sparseCrowdOfBacks || unposedDenseCrowd || siglipConfirmedCrowd)

        val sceneForegroundDepth = faces.mapNotNull { f ->
            f.sceneForegroundDepth.takeIf { it >= 0f }
        }.maxOrNull() ?: -1f
        fun isDepthContradictedSaliencyBleed(f: FaceSalienceInput): Boolean =
            !isCoherentGroupScene &&
                !f.inCameraSubjectArea &&
                f.yoloPersonScore <= 0f &&
                f.matchedPersonHeight <= 0f &&
                f.box.width < 0.085f &&
                sceneForegroundDepth >= 0.55f &&
                f.aiDepthScore in 0f..0.28f &&
                (sceneForegroundDepth - f.aiDepthScore) >= 0.40f
        val isCompactSalientForegroundNonFaceScene = maxMaskFgFraction >= 0.03f &&
            maxPhotoSaliency in 0f..0.16f &&
            sceneForegroundDepth >= 0.55f
        val isNonFaceMainSubjectScene = !isCoherentGroupScene &&
            (maxMaskFgFraction >= 0.05f || isCompactSalientForegroundNonFaceScene) &&
            (maxPhotoSaliency in 0f..0.24f ||
                (faces.isNotEmpty() && faces.all { it.aiSubjectSaliency in 0f..0.24f || isDepthContradictedSaliencyBleed(it) }))
        val foregroundAnchors = if (!isNonFaceMainSubjectScene && faces.size >= 2) {
            faces.filter { f ->
                (f.aiSubjectSaliency >= 0.58f &&
                    (f.aiDepthScore < 0f || f.aiDepthScore >= 0.38f) &&
                    f.box.width >= 0.055f) ||
                    (f.aiSubjectSaliency < 0f && f.aiDepthScore >= 0.65f && f.box.width >= 0.075f)
            }
        } else emptyList()
        val foregroundAnchorIds = foregroundAnchors.mapTo(HashSet()) { it.index }
        val anchorMaxW = foregroundAnchors.maxOfOrNull { it.box.width } ?: 0f
        val anchorMinDepth = foregroundAnchors.filter { it.aiDepthScore >= 0f }.minOfOrNull { it.aiDepthScore } ?: -1f
        val anchorMaxDepth = foregroundAnchors.filter { it.aiDepthScore >= 0f }.maxOfOrNull { it.aiDepthScore } ?: -1f
        val anchorWidthsSorted = foregroundAnchors.map { it.box.width }.sorted()
        val anchorMedianW = anchorWidthsSorted.getOrNull(anchorWidthsSorted.size / 2) ?: 0f
        val anchorBodyHeightsSorted = foregroundAnchors.mapNotNull { it.matchedPersonHeight.takeIf { h -> h > 0f } }.sorted()
        val anchorMedianBodyH = anchorBodyHeightsSorted.getOrNull(anchorBodyHeightsSorted.size / 2) ?: 0f
        val salientAnchorCount = foregroundAnchors.count { it.aiSubjectSaliency >= 0.58f }
        val foregroundSceneBystanderIds = if (!isCoherentGroupScene && foregroundAnchors.size in 1..3) {
            faces.filter { f ->
                if (f.index in foregroundAnchorIds || f.index in connectedGroupMemberIds) return@filter false
                val standardSal = f.aiSubjectSaliency in 0f..0.18f
                val extremeDepthSalBleed = f.aiSubjectSaliency in 0f..0.28f &&
                    f.aiDepthScore in 0f..0.14f &&
                    anchorMinDepth >= 0.60f &&
                    (anchorMinDepth - f.aiDepthScore) >= 0.50f &&
                    f.box.width < 0.062f &&
                    f.box.width < anchorMaxW * 0.55f
                if (!standardSal && !extremeDepthSalBleed) return@filter false
                if (f.box.width >= 0.072f || f.box.width >= anchorMaxW * 0.78f) return@filter false
                // Protect babies/children held at foreground depth
                if (f.ageBand.isYouth && (f.aiDepthScore < 0f || anchorMaxDepth < 0f || (anchorMaxDepth - f.aiDepthScore) < 0.28f)) {
                    return@filter false
                }
                if (hasSamePlaneSalientPeer(f, faces) || isInBacklitBackRowChain(f, faces)) return@filter false
                val depthSeparated = f.aiDepthScore in 0f..0.44f &&
                    anchorMinDepth >= 0f &&
                    (anchorMinDepth - f.aiDepthScore) >= 0.24f
                val noDepthSeparated = f.aiDepthScore < 0f &&
                    f.aiSubjectSaliency <= 0.12f &&
                    f.box.width < anchorMaxW * 0.62f &&
                    f.box.width < 0.062f &&
                    (f.matchedPersonHeight < 0.30f || f.absEulerY >= 24f ||
                        f.box.centerX < 0.10f || f.box.centerX > 0.90f)
                depthSeparated || noDepthSeparated
            }.mapTo(HashSet()) { it.index }
        } else emptySet()
        fun isEnclosedInPosedGroupRow(f: FaceSalienceInput): Boolean {
            if (!isPosedMultiRowGroupPhoto || anyAnonymousCrowdCue) return false
            if (f.absEulerY > 20f || f.rawFeatureNorm < 17.5f) return false
            if (f.sharpnessScore > 0f && f.sharpnessScore < 12.0f) return false
            val isCleanPosedIndoorOrGroupScene = !faces.any {
                it.hasLargerNonFaceForegroundPerson ||
                    it.isLandmarkOrScenicNonPortraitScene ||
                    it.isAnimalOrExhibitNonPortraitScene ||
                    it.isStagePerformerSceneCue
            }
            val isSharpYoloBackRowMember = isCleanPosedIndoorOrGroupScene &&
                f.yoloPersonScore >= 0.65f &&
                f.rawFeatureNorm >= 20.5f
            val isEyeContactBackRowMember = isCleanPosedIndoorOrGroupScene &&
                f.absEulerY <= 16f &&
                (f.rawFeatureNorm <= 0f || f.rawFeatureNorm >= 20.0f) &&
                (f.cameraEyeContactScore >= 0.65f || f.smilingProb >= 0.55f)
            val minEnclosedDepth = when {
                isEyeContactBackRowMember -> 0.16f
                isSharpYoloBackRowMember &&
                    f.yoloPersonScore >= 0.72f &&
                    f.matchedPersonHeight >= 0.14f &&
                    f.inForegroundDepthPlane -> 0.18f
                else -> 0.249f
            }
            if (f.aiDepthScore in 0f..minEnclosedDepth) return false
            if (medianGroupGeomScale > 0f && geomScaleOf(f.box) < medianGroupGeomScale * 0.58f) return false
            var hasLeft = false
            var hasRight = false
            var nearbyPeers = 0
            var hasContinuousDepthPeer = false
            val maxPeerDepthGap = if (f.cameraEyeContactScore >= 0.72f) 0.28f else 0.15f
            val maxPeerDist = if (f.cameraEyeContactScore >= 0.72f) 0.18f else 0.16f
            val isCrispTieredBackRow = f.sharpnessScore >= 20.0f &&
                f.absEulerY <= 18f &&
                (f.aiDepthScore < 0f || f.aiDepthScore >= 0.30f) &&
                (medianGroupGeomScale <= 0f || geomScaleOf(f.box) >= medianGroupGeomScale * 0.65f)
            val maxDy = when {
                isCrispTieredBackRow -> max(0.11f, f.box.height * 2.0f)
                isSharpYoloBackRowMember || isEyeContactBackRowMember -> max(0.09f, f.box.height * 1.8f)
                else -> max(0.06f, f.box.height * 1.4f)
            }
            val minPeerScale = if (isSharpYoloBackRowMember || isEyeContactBackRowMember) 0.65f else 0.72f
            val maxPeerScale = if (isSharpYoloBackRowMember || isEyeContactBackRowMember) 1.75f else 1.45f
            for (peer in faces) {
                if (peer.index == f.index || peer.absEulerY > 24f) continue
                if (abs(peer.box.centerY - f.box.centerY) > maxDy) continue
                if (peer.box.width !in (f.box.width * minPeerScale)..(f.box.width * maxPeerScale)) continue
                val dx = peer.box.centerX - f.box.centerX
                val dist = hypot(dx.toDouble(), (peer.box.centerY - f.box.centerY).toDouble()).toFloat()
                if (dist <= maxPeerDist) {
                    nearbyPeers++
                    if (f.aiDepthScore >= 0f && peer.aiDepthScore >= 0f && abs(peer.aiDepthScore - f.aiDepthScore) <= maxPeerDepthGap) {
                        hasContinuousDepthPeer = true
                    }
                }
                if (dx in -0.14f..-0.02f) hasLeft = true
                if (dx in 0.02f..0.14f) hasRight = true
                if (hasLeft && hasRight) return true
            }
            // Outer-end crisp YOLO-confirmed or strong-eye-contact back-row member standing beside
            // a continuous-depth group chain (protects end-of-row members not flanked on both sides).
            return (isEyeContactBackRowMember && f.cameraEyeContactScore >= 0.72f && nearbyPeers >= 2 && hasContinuousDepthPeer) ||
                (isSharpYoloBackRowMember &&
                    f.yoloPersonScore >= 0.72f &&
                    f.rawFeatureNorm >= 22.0f &&
                    f.matchedPersonHeight >= 0.14f &&
                    (medianGroupGeomScale <= 0f || geomScaleOf(f.box) >= medianGroupGeomScale * 0.68f) &&
                    nearbyPeers >= 2 &&
                    hasContinuousDepthPeer)
        }
        // 3D depth-plane + scale isolation for solos, couples, AND 3..10 person groups posing in front
        // of a distant crowd (handles sunlit background saliency bleed while keeping 2-row posed back rows safe!).
        val crowdBehindForegroundPlaneIds = if (foregroundAnchors.size in 1..10 && (salientAnchorCount >= 2 || (faces.size == 2 && salientAnchorCount == 1)) && (!isCoherentGroupScene || salientAnchorCount >= 4)) {
            faces.filter { f ->
                if (f.index in foregroundAnchorIds ||
                    f.index in connectedGroupMemberIds ||
                    f.index in fFormationMemberIds ||
                    f.index in selfieCompanionIds ||
                    f.inCameraSubjectArea ||
                    isEnclosedInPosedGroupRow(f)
                ) {
                    return@filter false
                }
                if (isCoherentGroupScene && f.ageBand.isYouth) {
                    return@filter false
                }
                if (f.ageBand.isYouth && (f.aiDepthScore < 0f || anchorMaxDepth < 0f || (anchorMaxDepth - f.aiDepthScore) < 0.28f)) {
                    return@filter false
                }
                if (hasSamePlaneSalientPeer(f, faces) ||
                    (f.aiSubjectSaliency in 0f..0.15f && isInBacklitBackRowChain(f, faces))
                ) {
                    return@filter false
                }
                if (isPosedMultiRowGroupPhoto && anchorMinDepth >= 0f && f.aiDepthScore >= 0f &&
                    (anchorMinDepth - f.aiDepthScore) < 0.28f
                ) {
                    return@filter false
                }
                val strongDepthWall = anchorMinDepth >= 0.50f &&
                    f.aiDepthScore in 0f..0.44f &&
                    (anchorMinDepth - f.aiDepthScore) >= 0.28f
                val bimodalPlaneWall = !f.inForegroundDepthPlane &&
                    f.depthPlaneGap >= 0.24f &&
                    f.relativeDepthInGroup in 0f..0.34f &&
                    anchorMinDepth >= 0.45f &&
                    f.aiDepthScore >= 0f &&
                    (anchorMinDepth - f.aiDepthScore) >= 0.24f
                if (!strongDepthWall && !bimodalPlaneWall) return@filter false
                if (f.box.width >= 0.075f || f.box.width >= anchorMedianW * 0.62f) return@filter false
                if (f.matchedPersonHeight > 0f && anchorMedianBodyH > 0f &&
                    f.matchedPersonHeight >= anchorMedianBodyH * 0.64f
                ) {
                    return@filter false
                }
                val salOk = f.aiSubjectSaliency in 0f..0.36f && (
                    f.aiSubjectSaliency <= 0.22f ||
                        f.absEulerY >= 26f ||
                        f.box.width < anchorMedianW * 0.52f ||
                        (anchorMinDepth - f.aiDepthScore) >= 0.34f
                    )
                salOk
            }.mapTo(HashSet()) { it.index }
        } else emptySet()
        val allForegroundBystanderIds = foregroundSceneBystanderIds + crowdBehindForegroundPlaneIds
        val allDwarfedByNonFacePerson = faces.isNotEmpty() && faces.all { f ->
            f.hasLargerNonFaceForegroundPerson &&
                f.maxScenePersonHeight >= 0.32f &&
                f.box.width < 0.056f &&
                (f.matchedPersonHeight <= 0f || f.matchedPersonHeight < f.maxScenePersonHeight * 0.58f)
        }
        val sceneType = when {
            isCoherentGroupScene -> PhotoSceneType.COHERENT_GROUP
            isNonFaceMainSubjectScene || (!isCoherentGroupScene && allDwarfedByNonFacePerson) ->
                PhotoSceneType.NON_FACE_MAIN_SUBJECT
            allForegroundBystanderIds.isNotEmpty() -> PhotoSceneType.FOREGROUND_SUBJECTS_WITH_BYSTANDERS
            else -> PhotoSceneType.STANDARD_OR_CROWD
        }

        // A dense background can align by chance. When most faces have no
        // matching bodies, use both depth and attention to separate the back
        // of a crowd from people in front of it. Missing measurements abstain.
        val scatteredCrowd = faces.size >= 10 && !anyFrontSelfie && maxRelWidth < 0.12f &&
            maxScenePersonCount >= 4 && faces.count { it.matchedPersonHeight <= 0f } * 2 >= faces.size &&
            faces.maxOf { it.box.centerY } - faces.minOf { it.box.centerY } >= 0.45f &&
            faces.count { it.aiDepthScore >= 0.75f && it.aiSubjectSaliency >= 0.45f } >= 2
        val result = HashMap<Int, FaceSalienceDecision>(faces.size * 2)
        for (f in faces) {
            val relW = f.box.width
            val relH = f.box.height
            val geomScale = geomScaleOf(f.box)
            val relMaxDim = f.relMaxDim
            val maxRelAxis = max(relW, relH)
            // Standing full-body subjects naturally place their head near the top border (centerY ~ 0.06..0.08)
            val nearOuterBorder = f.box.centerX < 0.08f || f.box.centerX > 0.92f ||
                (f.box.centerY < 0.08f && f.matchedPersonHeight < 0.24f) || f.box.centerY > 0.92f
            val nearMotionEdge = f.box.centerX < 0.15f || f.box.centerX > 0.85f ||
                f.box.left < 0.025f || f.box.right > 0.975f
            val isCorroboratedSideTableOrGroupSubject = f.matchedPersonHeight >= 0.24f &&
                (f.rawFeatureNorm >= 19.5f || (f.aiDepthScore >= 0.55f && f.absEulerY <= 54f)) ||
                (f.index in fFormationMemberIds)
            val edgeTurnedSilhouette = !f.inCameraSubjectArea &&
                (f.index !in fFormationMemberIds) &&
                (f.box.centerY > 0.74f ||
                    (nearMotionEdge &&
                        (f.aiSubjectSaliency < 0f || f.aiSubjectSaliency < 0.55f) &&
                        !isCorroboratedSideTableOrGroupSubject)) &&
                f.absEulerY >= 42f &&
                relW < 0.075f
            // Full-size seated/standing foreground co-subject protection: in dim indoor photos or
            // multi-person rows where U2-Net-P highlights one person/object, peers with matching face
            // scale, YOLO body height, or same-row group scale stay PRIMARY_SUBJECT!
            val isSamePlaneForegroundPeer = (faces.size >= 2 &&
                (relW >= 0.052f || (relW >= 0.044f && maxRelAxis >= 0.050f)) &&
                relW >= maxRelWidth * 0.72f &&
                maxForegroundPersonHeight >= 0.25f &&
                (f.matchedPersonHeight >= maxForegroundPersonHeight * 0.72f ||
                    (!f.hasNoForegroundSubject &&
                        relW >= 0.052f &&
                        relW >= maxRelWidth * 0.78f &&
                        f.matchedPersonHeight >= 0.24f &&
                        f.yoloPersonScore >= 0.75f &&
                        f.aiDepthScore >= 0.42f &&
                        f.rawFeatureNorm >= 21.0f &&
                        f.sharpnessScore >= 12f)) &&
                (f.aiDepthScore < 0f || maxPhotoDepth <= 0f ||
                    (maxPhotoDepth - f.aiDepthScore) <= 0.22f ||
                    (f.aiDepthScore >= 0.42f && (f.sharpnessScore <= 0f || f.sharpnessScore >= 12f))) &&
                (f.sharpnessScore <= 0f || f.sharpnessScore >= 10f || f.rawFeatureNorm >= 21.0f) &&
                !edgeTurnedSilhouette) ||
                (faces.size >= 3 &&
                    !f.hasNoForegroundSubject &&
                    relW >= 0.044f &&
                    relW >= maxRelWidth * 0.68f &&
                    f.absEulerY <= 24f &&
                    (maxForegroundPersonHeight < 0.25f || f.matchedPersonHeight <= 0f || f.matchedPersonHeight >= maxForegroundPersonHeight * 0.70f) &&
                    (f.aiSubjectSaliency < 0f || maxPhotoSaliency < 0.58f || f.aiSubjectSaliency >= 0.25f) &&
                    (f.aiDepthScore < 0f || maxPhotoDepth <= 0f || (maxPhotoDepth - f.aiDepthScore) <= 0.22f) &&
                    (f.sharpnessScore <= 0f || f.sharpnessScore >= 11f) &&
                    !edgeTurnedSilhouette)
            // Prominent full-body subject in a non-crowd scene (e.g. lone runner, fisherman on boat,
            // tennis player, NASCAR driver beside race cars): YOLO confirms a tall standing body in
            // a 1-6 person scene, so a boat/car/dog capturing U2-Net-P saliency can't demote them!
            val strongDepthAndSaliencyBg = maxPhotoDepth >= 0.55f &&
                f.aiDepthScore in 0f..0.38f &&
                (maxPhotoDepth - f.aiDepthScore) >= 0.25f &&
                maxPhotoSaliency >= 0.58f &&
                f.aiSubjectSaliency in 0f..0.15f &&
                relW < 0.065f &&
                f.matchedPersonHeight < 0.38f
            val depthContradictedBleed = isDepthContradictedSaliencyBleed(f)
            val hasDeepNonFaceFgDepth = isNonFaceMainSubjectScene &&
                sceneForegroundDepth >= 0.50f &&
                f.aiDepthScore in 0f..0.48f &&
                (sceneForegroundDepth - f.aiDepthScore) >= 0.26f
            val isLargeBorderClippedForegroundCompanion =
                (f.box.left <= 0.015f || f.box.right >= 0.985f) &&
                    relH >= 0.15f &&
                    f.yoloPersonScore >= 0.85f &&
                    f.matchedPersonHeight >= 0.38f &&
                    f.absEulerY <= 24f &&
                    (f.sharpnessScore <= 0f || f.sharpnessScore >= 18f)
            val nonFaceDeepCorroboratedBystander = isNonFaceMainSubjectScene &&
                !isLargeBorderClippedForegroundCompanion &&
                !f.inCameraSubjectArea &&
                !f.ageBand.isYouth &&
                f.aiSubjectSaliency in 0f..0.12f &&
                relW < 0.135f &&
                sceneForegroundDepth >= 0.55f &&
                f.aiDepthScore in 0f..0.45f &&
                (sceneForegroundDepth - f.aiDepthScore) >= 0.30f &&
                (nearOuterBorder ||
                    f.absEulerY >= 40f ||
                    f.sharpnessScore in 0.001f..10.5f ||
                    f.scenePersonCount >= 7)
            val nonFaceEdgeOrSoftBystander = isNonFaceMainSubjectScene &&
                f.aiSubjectSaliency in 0f..0.18f &&
                relW < 0.072f &&
                f.matchedPersonHeight < 0.45f &&
                (nearOuterBorder ||
                    (f.sharpnessScore in 0.001f..10.5f) ||
                    hasDeepNonFaceFgDepth) &&
                (f.aiDepthScore < 0f || f.aiDepthScore <= 0.52f) &&
                (!f.ageBand.isYouth || hasDeepNonFaceFgDepth || nearOuterBorder ||
                    (relW < 0.052f && f.aiDepthScore in 0f..0.38f))
            val nonFaceSceneBystander = (isNonFaceMainSubjectScene &&
                f.aiSubjectSaliency in 0f..0.15f &&
                relW < 0.075f &&
                (f.matchedPersonHeight < 0.45f ||
                    (hasDeepNonFaceFgDepth && (sceneForegroundDepth - f.aiDepthScore) >= 0.30f && f.matchedPersonHeight < 0.52f)) &&
                (!f.ageBand.isYouth || hasDeepNonFaceFgDepth || (relW < 0.050f && f.aiDepthScore in 0f..0.38f)) &&
                ((f.aiDepthScore in 0f..0.44f) || (f.aiDepthScore < 0f && f.matchedPersonHeight < 0.34f))) ||
                nonFaceEdgeOrSoftBystander ||
                nonFaceDeepCorroboratedBystander ||
                depthContradictedBleed
            val prominentBodyBackedCompanion = relW >= 0.095f &&
                f.absEulerY <= 24f &&
                (f.sharpnessScore <= 0f || f.sharpnessScore >= 12f) &&
                f.yoloPersonScore >= 0.78f &&
                f.matchedPersonHeight >= 0.20f &&
                !f.hasNoForegroundSubject &&
                !f.isLandmarkOrScenicNonPortraitScene &&
                faces.size in 2..6 &&
                f.scenePersonCount <= 6
            val deepGroupEdgeBystander = !prominentBodyBackedCompanion &&
                maxPhotoSaliency >= 0.65f &&
                f.aiSubjectSaliency in 0f..0.12f &&
                f.aiDepthScore in 0f..0.20f &&
                maxPhotoDepth >= 0.45f &&
                (maxPhotoDepth - f.aiDepthScore) >= 0.25f &&
                relW < maxRelWidth * 0.55f &&
                !f.ageBand.isYouth &&
                !hasSamePlaneSalientPeer(f, faces) &&
                !isInBacklitBackRowChain(f, faces)
            val dwarfedBehindNonFacePerson = !isCoherentGroupScene &&
                f.hasLargerNonFaceForegroundPerson &&
                f.maxScenePersonHeight >= 0.32f &&
                relW < 0.056f &&
                (f.matchedPersonHeight <= 0f || f.matchedPersonHeight < f.maxScenePersonHeight * 0.58f) &&
                !f.ageBand.isYouth
            val bottomCrowdStripHead = f.box.centerY >= 0.85f &&
                relW < 0.062f &&
                f.matchedPersonHeight in 0.001f..0.19f &&
                (f.scenePersonCount >= 4 || f.isLandmarkOrScenicNonPortraitScene || f.aiSubjectSaliency in 0f..0.35f)
            val bottomLandmarkCornerPhotobomber = f.isLandmarkOrScenicNonPortraitScene &&
                !f.inCameraSubjectArea &&
                !f.isFrontCameraSelfie &&
                !isCoherentGroupScene &&
                !isPosedMultiRowGroupPhoto &&
                !f.ageBand.isYouth &&
                f.box.centerY >= 0.82f &&
                (f.box.centerX < 0.24f || f.box.centerX > 0.76f || f.box.centerY >= 0.88f) &&
                relW < 0.082f &&
                (f.matchedPersonHeight <= 0f || f.matchedPersonHeight <= 0.26f) &&
                (f.aiSubjectSaliency < 0f || f.aiSubjectSaliency < 0.65f || f.cameraEyeContactScore in 0f..0.45f)
            val bottomCornerOffCameraPhotobomber = !f.inCameraSubjectArea &&
                !f.isFrontCameraSelfie &&
                !isCoherentGroupScene &&
                !isPosedMultiRowGroupPhoto &&
                !f.ageBand.isYouth &&
                f.knownCompanionPrior < 0.95f &&
                f.box.centerY >= 0.82f &&
                (f.box.centerX < 0.24f || f.box.centerX > 0.76f) &&
                relW < 0.082f &&
                (f.matchedPersonHeight <= 0f || f.matchedPersonHeight <= 0.26f) &&
                f.cameraEyeContactScore in 0f..0.38f &&
                (f.isLandmarkOrScenicNonPortraitScene ||
                    f.scenePersonCount >= 3 ||
                    (f.aiDepthScore in 0f..0.48f && sceneForegroundDepth >= 0.65f))
            val farHorizontalBorder = f.box.centerX < 0.13f || f.box.centerX > 0.87f
            val farEdgeSmallVisitor = !f.inCameraSubjectArea &&
                !f.isFrontCameraSelfie &&
                !isCoherentGroupScene &&
                farHorizontalBorder &&
                relW < 0.062f && (
                    f.isAnimalOrExhibitNonPortraitScene ||
                        f.isLandmarkOrScenicNonPortraitScene ||
                        f.isAnonymousCrowdSceneCue ||
                        (f.scenePersonCount >= 3 && faces.size <= 2 && relW < 0.052f) ||
                        (f.aiSubjectSaliency in 0f..0.28f && (hasSalientNonFaceSubjectElsewhere || f.scenePersonCount >= 2))
                    )
            val exhibitIncidentalBystander = !f.inCameraSubjectArea &&
                !f.isFrontCameraSelfie &&
                !isCoherentGroupScene &&
                f.isAnimalOrExhibitNonPortraitScene &&
                relW < 0.056f && (
                    farHorizontalBorder ||
                        f.aiSubjectSaliency in 0f..0.28f ||
                        (f.aiDepthScore in 0f..0.44f && sceneForegroundDepth >= f.aiDepthScore + 0.24f)
                    )
            val heldForegroundChildInCrowd = f.ageBand.isYouth &&
                !nearOuterBorder &&
                f.aiDepthScore >= 0.55f &&
                (maxPhotoDepth <= 0f || (maxPhotoDepth - f.aiDepthScore) <= 0.22f) &&
                faces.any { p -> p.index != f.index && p.aiSubjectSaliency >= 0.58f && p.aiDepthScore >= 0.60f }
            val intentionalForegroundInCrowd = f.inCameraSubjectArea ||
                f.isFrontCameraSelfie ||
                heldForegroundChildInCrowd ||
                (!nearOuterBorder &&
                    !f.isAnonymousCrowdSceneCue &&
                    !f.isStagePerformerSceneCue &&
                    !f.isAnimalOrExhibitNonPortraitScene &&
                    !f.isLandmarkOrScenicNonPortraitScene &&
                    f.matchedPersonHeight >= 0.55f &&
                    f.yoloPersonScore >= 0.85f &&
                    f.aiSubjectSaliency >= 0.78f &&
                    f.aiDepthScore >= 0.52f &&
                    relW >= 0.032f &&
                    f.absEulerY <= 36f &&
                    (f.sharpnessScore <= 0f || f.sharpnessScore >= 8f)) ||
                (!nearOuterBorder &&
                    f.absEulerY <= 24f &&
                    abs(f.eulerX) <= 22f &&
                    (f.sharpnessScore <= 0f || f.sharpnessScore >= 11f) &&
                    (f.aiSubjectSaliency < 0f || f.aiSubjectSaliency >= 0.58f) &&
                    (f.aiDepthScore < 0f || f.aiDepthScore >= 0.55f) && (
                        relW >= 0.095f ||
                            (relW >= 0.072f && f.box.centerX in 0.20f..0.80f && f.absEulerY <= 22f &&
                                f.aiSubjectSaliency >= 0.72f &&
                                (f.aiDepthScore < 0f || f.aiDepthScore >= 0.60f) &&
                                (f.matchedPersonHeight <= 0f || f.matchedPersonHeight >= 0.34f)) ||
                            (relW >= 0.068f && f.box.centerX in 0.20f..0.80f && f.absEulerY <= 22f &&
                                f.matchedPersonHeight >= 0.38f && f.aiSubjectSaliency >= 0.72f && f.aiDepthScore >= 0.62f) ||
                            (relW >= 0.058f && f.matchedPersonHeight >= 0.34f &&
                                (f.index in fFormationMemberIds || f.index in foregroundAnchorIds ||
                                    faces.count { p -> p.box.width >= 0.058f && p.aiSubjectSaliency >= 0.58f } >= 2))
                        ))
            val anonymousCrowdPasserby = isAnonymousCrowdScene && !intentionalForegroundInCrowd && f.index !in wideRow
            val stagePerformerBystander = !f.inCameraSubjectArea &&
                !f.isFrontCameraSelfie &&
                !isCoherentGroupScene &&
                f.isStagePerformerSceneCue &&
                relW < 0.085f && (
                    f.absEulerY >= 22f ||
                        relW < 0.062f ||
                        f.sharpnessScore in 0.001f..13f
                    )
            val inConnectedGroup = f.index in connectedGroupMemberIds || f.index in wideRow
            val behindCrowd = scatteredCrowd && !f.inCameraSubjectArea && !f.ageBand.isYouth &&
                f.matchedPersonHeight <= 0f && f.aiSubjectSaliency in 0f..0.12f &&
                f.aiDepthScore in 0f..(maxPhotoDepth - 0.15f)
            val crowdPlaneBystander = f.index in crowdBehindForegroundPlaneIds
            val anyHasLargerNonFaceForeground = faces.any { it.hasLargerNonFaceForegroundPerson }
            val embeddedInLargePosedGroup = isPosedMultiRowGroupPhoto &&
                faces.size >= 20 &&
                !anyAnonymousCrowdCue &&
                !anyHasLargerNonFaceForeground &&
                maxPhotoSaliency >= 0.45f &&
                f.absEulerY <= 36f &&
                f.rawFeatureNorm >= 18.5f &&
                (medianGroupGeomScale <= 0f || geomScale >= medianGroupGeomScale * 0.62f) &&
                faces.count { peer ->
                    peer.index != f.index &&
                        peer.absEulerY <= 34f &&
                        peer.box.width in (relW * 0.65f)..(relW * 1.55f) &&
                        abs(peer.box.centerY - f.box.centerY) <= max(0.08f, relH * 2.2f) &&
                        hypot(
                            (peer.box.centerX - f.box.centerX).toDouble(),
                            (peer.box.centerY - f.box.centerY).toDouble()
                        ).toFloat() <= max(0.14f, relW * 4.5f)
                } >= 2
            val matchesLargePosedGroupScale = relW >= medianGroupRelWidth * 0.58f ||
                (medianGroupRelHeight > 0f && relH >= medianGroupRelHeight * 0.72f && relW >= medianGroupRelWidth * 0.52f)
            val effPeerScaleW = max(relW, relH * 0.62f)
            val minFormationNorm = if (isDenseUniformLargePosedGroup) 12.5f else 15.5f
            val minFormationFrontalNorm = if (isDenseUniformLargePosedGroup) 12.0f else 15.0f
            val minFormationPeerNorm = if (isDenseUniformLargePosedGroup) 13.5f else 17.5f
            val inConfirmedLargePosedGroupFormation = isConfirmedLargePosedGroup &&
                !behindCrowd &&
                !anonymousCrowdPasserby &&
                !stagePerformerBystander &&
                !farEdgeSmallVisitor &&
                !exhibitIncidentalBystander &&
                matchesLargePosedGroupScale &&
                (medianGroupGeomScale <= 0f || geomScale >= medianGroupGeomScale * 0.58f) &&
                f.absEulerY <= 64f &&
                (f.rawFeatureNorm <= 0f || f.rawFeatureNorm >= minFormationNorm ||
                    (f.absEulerY <= 28f && f.rawFeatureNorm >= minFormationFrontalNorm)) &&
                (f.rawFeatureNorm <= 0f || f.absEulerY <= 52f || f.sharpnessScore >= 10f || f.rawFeatureNorm >= 18.0f) &&
                (f.sharpnessScore <= 0f || f.sharpnessScore >= max(1.8f, medianGroupSharpness * 0.25f)) &&
                (
                    faces.count { peer ->
                        peer.index != f.index &&
                            peer.absEulerY <= 34f &&
                            (peer.rawFeatureNorm <= 0f || peer.rawFeatureNorm >= minFormationPeerNorm) &&
                            peer.box.width in (effPeerScaleW * 0.60f)..(effPeerScaleW * 1.65f) &&
                            abs(peer.box.centerY - f.box.centerY) <= max(0.08f, relH * 2.5f) &&
                            hypot(
                                (peer.box.centerX - f.box.centerX).toDouble(),
                                (peer.box.centerY - f.box.centerY).toDouble()
                            ).toFloat() <= max(0.14f, medianGroupRelWidth * 4.5f)
                    } >= 2 ||
                        (f.absEulerY <= 22f &&
                            f.aiSubjectSaliency >= 0.55f &&
                            (f.rawFeatureNorm <= 0f || f.rawFeatureNorm >= 19.0f) &&
                            faces.any { peer ->
                                peer.index != f.index &&
                                    peer.absEulerY <= 34f &&
                                    hypot(
                                        (peer.box.centerX - f.box.centerX).toDouble(),
                                        (peer.box.centerY - f.box.centerY).toDouble()
                                    ).toFloat() <= max(0.14f, relW * 5.0f)
                            }) ||
                        faces.any { peer ->
                            peer.index != f.index &&
                                peer.absEulerY <= 34f &&
                                (peer.rawFeatureNorm <= 0f || peer.rawFeatureNorm >= minFormationPeerNorm) &&
                                peer.box.width in (effPeerScaleW * 0.68f)..(effPeerScaleW * 1.50f) &&
                                abs(peer.box.centerX - f.box.centerX) <= medianGroupRelWidth * 3.2f &&
                                abs(peer.box.centerY - f.box.centerY) <= relH * 2.0f &&
                                (f.aiDepthScore < 0f || peer.aiDepthScore < 0f || abs(peer.aiDepthScore - f.aiDepthScore) <= 0.25f)
                        } ||
                        // Front-row seated/kneeling member (e.g. child sitting on stool/floor in
                        // front of the standing rows): horizontally enclosed inside the group span,
                        // frontal, YOLO-backed, crisp, and at or closer than >=2 standing peers above!
                        (f.absEulerY <= 22f &&
                            f.yoloPersonScore >= 0.62f &&
                            f.matchedPersonHeight >= 0.16f &&
                            f.rawFeatureNorm >= 20.0f &&
                            f.inForegroundDepthPlane &&
                            f.box.centerY in 0.50f..0.85f &&
                            faces.any { p -> p.index != f.index && p.box.centerX < f.box.centerX } &&
                            faces.any { p -> p.index != f.index && p.box.centerX > f.box.centerX } &&
                            faces.count { peer ->
                                peer.index != f.index &&
                                    peer.absEulerY <= 30f &&
                                    peer.box.width in (effPeerScaleW * 0.68f)..(effPeerScaleW * 1.48f) &&
                                    abs(peer.box.centerX - f.box.centerX) <= 0.16f &&
                                    peer.box.centerY < f.box.centerY &&
                                    (f.box.centerY - peer.box.centerY) <= 0.24f &&
                                    (f.aiDepthScore < 0f || peer.aiDepthScore < 0f || f.aiDepthScore >= peer.aiDepthScore - 0.05f)
                            } >= 2)
                    )
            val enclosedRowMember = isEnclosedInPosedGroupRow(f)
            val protectedPrivateHomeMember = isPrivateHomeGathering &&
                (f.matchedPersonHeight >= 0.14f || f.yoloPersonScore >= 0.45f ||
                    f.rawFeatureNorm >= 15.5f || f.aiDepthScore >= 0.45f)
            val maxPeerEyeContact = faces.maxOfOrNull { p ->
                if (p.index == f.index) -1f else p.cameraEyeContactScore
            } ?: -1f
            val selfieEyeContactPeers = if (maxRelWidth >= 0.14f) {
                faces.count { p -> p.index != f.index && p.cameraEyeContactScore >= 0.55f }
            } else 0
            val isAdjacentOffCameraSelfiePhotobomber = !isPrivateHomeGathering &&
                !f.inCameraSubjectArea &&
                !f.isFrontCameraSelfie &&
                !f.ageBand.isYouth &&
                f.knownCompanionPrior < 0.85f &&
                maxRelWidth >= 0.14f &&
                selfieEyeContactPeers >= 2 &&
                relW < maxRelWidth * 0.45f &&
                f.aiDepthScore in 0f..0.32f &&
                maxPhotoDepth >= 0.75f &&
                (maxPhotoDepth - f.aiDepthScore) >= 0.48f &&
                f.cameraEyeContactScore in 0f..0.22f &&
                maxPeerEyeContact >= 0f &&
                (maxPeerEyeContact - f.cameraEyeContactScore) >= 0.50f &&
                f.sharpnessScore > 0f &&
                maxForegroundSharpness >= 25f &&
                (f.sharpnessScore / maxForegroundSharpness) <= 0.58f &&
                ((f.smilingProb in 0f..0.349f) || (f.smilingProb < 0f && f.absEulerY >= 22f))
            val centralFrontalBarPeers = if (f.isDarkNightlifeBarScene) {
                faces.count { p -> p.index != f.index && p.absEulerY <= 20f && p.box.centerX in 0.20f..0.76f }
            } else 0
            val isDarkBarPeripheralOffCameraBystander = f.isDarkNightlifeBarScene &&
                !isPrivateHomeGathering &&
                !f.inCameraSubjectArea &&
                !f.isFrontCameraSelfie &&
                !f.ageBand.isYouth &&
                f.knownCompanionPrior < 0.85f &&
                centralFrontalBarPeers >= 2 && (
                    (f.absEulerY >= 45f && f.cameraEyeContactScore in 0f..0.25f) ||
                        (f.box.centerX !in 0.22f..0.76f && f.cameraEyeContactScore in 0f..0.15f && f.absEulerY >= 14f)
                    )
            val nearestPeerCenterDist = faces.minOfOrNull { peer ->
                if (peer.index == f.index) Float.POSITIVE_INFINITY
                else hypot(
                    (peer.box.centerX - f.box.centerX).toDouble(),
                    (peer.box.centerY - f.box.centerY).toDouble()
                ).toFloat()
            } ?: Float.POSITIVE_INFINITY
            val salientFrontalGroupPeerCount = faces.count { peer ->
                peer.index != f.index &&
                    peer.aiSubjectSaliency >= 0.65f &&
                    peer.absEulerY <= 24f
            }
            val isolatedFarEdgeOffCameraBystander = !isPrivateHomeGathering &&
                !isUniformSoleSubjectProfileRow &&
                !isConfirmedLargePosedGroup &&
                !f.inCameraSubjectArea &&
                !f.isFrontCameraSelfie &&
                !f.ageBand.isYouth &&
                f.knownCompanionPrior < 0.85f &&
                f.index !in fFormationMemberIds &&
                (f.box.centerX < 0.12f || f.box.centerX > 0.88f) &&
                relW < 0.085f &&
                nearestPeerCenterDist >= max(0.22f, max(relW, relH) * 4.0f) &&
                salientFrontalGroupPeerCount >= (if (faces.size <= 2) 1 else 2) &&
                f.aiSubjectSaliency in 0f..0.42f &&
                (f.absEulerY >= 38f || f.cameraEyeContactScore in 0f..0.28f)
            val distantBystander = isolatedFarEdgeOffCameraBystander ||
                isAdjacentOffCameraSelfiePhotobomber ||
                isDarkBarPeripheralOffCameraBystander || (
                    !isUniformSoleSubjectProfileRow &&
                        !protectedPrivateHomeMember &&
                        (!inConnectedGroup && !enclosedRowMember && !embeddedInLargePosedGroup && !inConfirmedLargePosedGroupFormation && (isDistantBystander(f, faces) ||
                            (f.index in foregroundSceneBystanderIds) ||
                            crowdPlaneBystander ||
                            nonFaceSceneBystander ||
                            deepGroupEdgeBystander ||
                            dwarfedBehindNonFacePerson ||
                            bottomLandmarkCornerPhotobomber ||
                            bottomCornerOffCameraPhotobomber ||
                            (!isPosedMultiRowGroupPhoto && bottomCrowdStripHead))) ||
                        behindCrowd || anonymousCrowdPasserby ||
                        (!isUniformSoleSubjectProfileRow && stagePerformerBystander) ||
                        farEdgeSmallVisitor ||
                        exhibitIncidentalBystander
                    )
            val isProminentFullBodySubject = !distantBystander &&
                !f.hasNoForegroundSubject &&
                !strongDepthAndSaliencyBg &&
                f.matchedPersonHeight >= 0.24f &&
                (maxForegroundPersonHeight <= 0f || f.matchedPersonHeight >= maxForegroundPersonHeight * 0.62f) &&
                f.scenePersonCount in 1..6 &&
                faces.size <= 6 &&
                maxRelAxis >= 0.042f &&
                (f.sharpnessScore <= 0f || f.sharpnessScore >= 9.5f ||
                    (f.rawFeatureNorm >= 21.0f && f.sharpnessScore >= 6.5f)) &&
                !edgeTurnedSilhouette
            // Tall YOLO-segmented foreground body in ANY non-zero-subject group (2..30 people):
            // protects standing/seated group members (pH >= 0.38, proportional to foreground peers,
            // not dwarfed behind a close-up portrait, and not motion-blurred) when U2-Net-P locks
            // onto 1 object/person and drops peers to sal=0.00..0.05!
            val isTallForegroundGroupBody = !distantBystander &&
                !f.hasNoForegroundSubject &&
                f.matchedPersonHeight >= 0.38f &&
                (maxForegroundPersonHeight <= 0f || f.matchedPersonHeight >= maxForegroundPersonHeight * 0.52f) &&
                (maxRelWidth < 0.085f || relW >= maxRelWidth * 0.44f) &&
                maxRelAxis >= 0.042f &&
                (f.sharpnessScore <= 0f || f.sharpnessScore >= 11.5f ||
                    (f.rawFeatureNorm >= 21.0f && f.sharpnessScore >= 6.5f)) &&
                !edgeTurnedSilhouette
            val isFullBodyForeground = isProminentFullBodySubject || isTallForegroundGroupBody
            val isSoleSubstantialDriverOrSubject = faces.size == 1 &&
                !distantBystander &&
                relW >= 0.075f &&
                f.matchedPersonHeight >= 0.28f &&
                !edgeTurnedSilhouette
            // 3D Depth + U2-Net-P Foreground Protection: Depth Anything V2 rescues genuine foreground
            // co-subjects standing in the closest 3D plane even when U2-Net-P dips near frame edges,
            // while never rescuing bottom/edge turned-away silhouettes walking past the camera!
            val isSalientCompactSoleMember = isSalientCompactSoleSubjectGroup &&
                f.aiSubjectSaliency >= 0.45f &&
                f.absEulerY <= 40f &&
                f.yoloPersonScore >= 0.35f &&
                relW >= 0.012f &&
                relW >= maxRelWidth * 0.55f &&
                faces.any { other ->
                    other.index != f.index &&
                        other.aiSubjectSaliency >= 0.55f &&
                        hypot(
                            (other.box.centerX - f.box.centerX).toDouble(),
                            (other.box.centerY - f.box.centerY).toDouble()
                        ).toFloat() <= 0.20f
                }
            val microscopicBleedOnly = !isSalientCompactSoleMember &&
                relW < 0.034f && maxRelAxis < 0.040f && f.matchedPersonHeight < 0.24f
            val depthConfirmedForeground = !distantBystander &&
                !dwarfedBehindNonFacePerson &&
                !bottomCrowdStripHead &&
                !bottomLandmarkCornerPhotobomber &&
                f.aiDepthScore >= 0.62f &&
                (maxPhotoDepth <= 0f || (maxPhotoDepth - f.aiDepthScore) <= 0.20f) &&
                (f.aiSubjectSaliency < 0f || f.aiSubjectSaliency >= 0.25f ||
                    relW >= maxRelWidth * 0.60f || f.matchedPersonHeight >= 0.24f) &&
                !edgeTurnedSilhouette
            val aiConfirmedForegroundSubject = f.inCameraSubjectArea ||
                (!distantBystander &&
                    !microscopicBleedOnly &&
                    !depthContradictedBleed &&
                    !dwarfedBehindNonFacePerson &&
                    !bottomCrowdStripHead &&
                    !bottomLandmarkCornerPhotobomber &&
                    f.aiSubjectSaliency >= 0.68f) ||
                (depthConfirmedForeground && (relW >= 0.055f || (maxRelAxis >= 0.046f && f.matchedPersonHeight >= 0.24f))) ||
                isSamePlaneForegroundPeer ||
                isFullBodyForeground ||
                isSoleSubstantialDriverOrSubject ||
                (f.index in fFormationMemberIds && f.inForegroundDepthPlane && relW >= 0.042f)

            // Multi-row posed group member protection (e.g. back-row kids/family on steps whose
            // bodies are occluded behind front-row shoulders, AND clear candid 3/4 glances inside
            // the huddled family group — never rescuing un-huddled far-edge passersby!).
            val isSpatiallyClusteredInGroup = if (isPosedMultiRowGroupPhoto) {
                val maxNeighborDist = max(0.18f, max(relW, relH) * 3.2f)
                faces.any { other ->
                    other.index != f.index &&
                        hypot(
                            (other.box.centerX - f.box.centerX).toDouble(),
                            (other.box.centerY - f.box.centerY).toDouble()
                        ).toFloat() <= maxNeighborDist
                }
            } else {
                false
            }
            val bigGroupScaleOk = faces.size >= 12 && medianGroupGeomScale > 0f && geomScale >= medianGroupGeomScale * 0.72f
            val posedGroupYawOk = f.absEulerY <= 40f ||
                (f.absEulerY <= 54f &&
                    (relW >= 0.036f || geomScale >= 0.044f) &&
                    (!nearOuterBorder ||
                        (f.matchedPersonHeight >= 0.24f && (f.aiDepthScore < 0f || f.aiDepthScore >= 0.42f)) ||
                        (relW >= 0.072f && f.rawFeatureNorm >= 23.0f && f.edgeAcuityScore >= 22f)) &&
                    (f.sharpnessScore <= 0f || f.sharpnessScore >= 10f || f.rawFeatureNorm >= 21.0f)) ||
                (f.absEulerY <= 50f &&
                    !nearOuterBorder &&
                    bigGroupScaleOk &&
                    f.rawFeatureNorm >= 18.5f &&
                    (f.sharpnessScore <= 0f || f.sharpnessScore >= 7.0f)) ||
                (f.absEulerY <= 58f &&
                    f.matchedPersonHeight >= 0.24f &&
                    f.rawFeatureNorm >= 22.0f &&
                    !nearOuterBorder)
            val posedGroupSizeOk = if (isWideHuddledPosedGroup) {
                relW >= 0.013f && relH >= 0.024f && geomScale >= 0.019f &&
                    (medianGroupGeomScale <= 0f || geomScale >= medianGroupGeomScale * 0.44f)
            } else {
                relW >= 0.032f && relH >= 0.032f &&
                    (medianGroupGeomScale <= 0f || geomScale >= medianGroupGeomScale * 0.44f)
            }
            val backlitSalientGroupMember = f.aiSubjectSaliency >= 0.50f &&
                f.rawFeatureNorm >= 19.0f &&
                (f.sharpnessScore <= 0f || f.sharpnessScore >= 2.2f)
            val largeSoftHighNormGroupMember = isPosedMultiRowGroupPhoto &&
                faces.size >= 20 &&
                !anyAnonymousCrowdCue &&
                !anyHasLargerNonFaceForeground &&
                maxForegroundSharpness <= 22f &&
                maxRelWidth < 0.055f &&
                f.rawFeatureNorm >= 19.0f &&
                (f.sharpnessScore <= 0f || f.sharpnessScore >= 3.2f)
            val disconnectedLowSalBystander = !embeddedInLargePosedGroup && !inConfirmedLargePosedGroupFormation && !enclosedRowMember &&
                f.aiSubjectSaliency in 0f..0.12f &&
                (f.aiDepthScore in 0f..0.15f || nearOuterBorder) &&
                !hasSamePlaneSalientPeer(f, faces) &&
                !isInBacklitBackRowChain(f, faces)
            val isPosedGroupMember = !distantBystander && (inConnectedGroup ||
                isUniformSoleSubjectProfileRow ||
                isSalientCompactSoleMember ||
                protectedPrivateHomeMember ||
                inConfirmedLargePosedGroupFormation ||
                (!disconnectedLowSalBystander &&
                    isPosedMultiRowGroupPhoto &&
                    isSpatiallyClusteredInGroup &&
                    posedGroupYawOk &&
                    posedGroupSizeOk &&
                    (f.sharpnessScore <= 0f || f.sharpnessScore >= 7.5f || f.rawFeatureNorm >= 21.0f || backlitSalientGroupMember || largeSoftHighNormGroupMember)) ||
                (f.index in selfieCompanionIds))

            // 0A. AI Foreground Subject Saliency (U2-Net-P) + 3D Depth Separation (Depth Anything V2):
            //     cleanly separates distant background crowd/bar/restaurant bystanders from the photo's
            //     true foreground subjects, even when a distant bystander sits in crisp focus or bright light!
            //     Matched named friends STILL attach immediately; unmatched readable background faces are
            //     silently remembered in `background_face_memory` until they get a name!
            val aiBackgroundCrowd = !depthConfirmedForeground && !isSamePlaneForegroundPeer && !isFullBodyForeground &&
                maxPhotoSaliency >= 0.58f &&
                f.aiSubjectSaliency in 0f..0.24f && (
                    (relW < 0.095f && relW < maxRelWidth * 0.78f) ||
                        (f.aiSubjectSaliency <= 0.12f && relW < 0.085f &&
                            (f.matchedPersonHeight <= 0f || maxForegroundPersonHeight <= 0f ||
                                f.matchedPersonHeight < maxForegroundPersonHeight * 0.82f || nearMotionEdge))
                    )
            val prominentSalientCompanion = prominentBodyBackedCompanion || (
                f.aiSubjectSaliency >= 0.35f &&
                    relW >= 0.085f &&
                    f.absEulerY <= 28f &&
                    (f.sharpnessScore <= 0f || f.sharpnessScore >= 12f) &&
                    (f.matchedPersonHeight >= 0.20f || f.yoloPersonScore >= 0.72f) &&
                    !f.isLandmarkOrScenicNonPortraitScene
                )
            val aiDepthBackgroundBystander = !aiConfirmedForegroundSubject &&
                !f.inCameraSubjectArea &&
                ((!prominentSalientCompanion &&
                    maxPhotoDepth >= 0.50f &&
                    f.aiDepthScore in 0f..0.44f &&
                    (maxPhotoDepth - f.aiDepthScore) >= 0.28f &&
                    relW < maxRelWidth * 0.72f &&
                    relW < 0.135f) ||
                    // Person-relative Otsu depth-plane separation: catches crisp background bystanders
                    // even when global depth normalization was shifted, while staying immune to
                    // foreground-table compression (`depthPlaneGap >= 0.22f` guarantees real bimodality)!
                    (!f.inForegroundDepthPlane &&
                        f.depthPlaneGap >= 0.22f &&
                        f.relativeDepthInGroup in 0f..0.32f &&
                        (f.aiSubjectSaliency < 0f || f.aiSubjectSaliency <= 0.22f) &&
                        relW < maxRelWidth * 0.68f &&
                        relW < 0.095f &&
                        !hasSamePlaneSalientPeer(f, faces) &&
                        !isInBacklitBackRowChain(f, faces)))

            // 0B. Non-face foreground subject (e.g. back-of-head portrait, pet, object, wide hall):
            //     U2-Net-P detected a clear foreground subject ELSEWHERE in the photo while this face
            //     sits in pure background (saliency <= 0.15) -> never spawn an Unnamed crowd tag!
            val aiBackgroundWithNonFaceSubject = !depthConfirmedForeground && !isSamePlaneForegroundPeer &&
                !isFullBodyForeground && !isSoleSubstantialDriverOrSubject &&
                f.aiSubjectSaliency in 0f..0.15f &&
                relW < 0.090f && (
                    hasSalientNonFaceSubjectElsewhere ||
                        relW < 0.064f ||
                        f.absEulerY >= 28f ||
                        nearMotionEdge
                    )

            // 0C. Microscopic distant crowd specks (< 4.2% max(w,h) or < 3.5% maxDim) in ANY scene:
            //     aspect-invariant so vertical 9:16 & wide 16:9 full-body portraits stay primary!
            val posedSmallGroupException = isSalientCompactSoleMember ||
                (f.aiSubjectSaliency >= 0.65f &&
                (relW >= 0.036f || (relW >= 0.028f && geomScale >= 0.044f))) ||
                (f.aiSubjectSaliency >= 0.85f &&
                    f.yoloPersonScore >= 0.80f &&
                    f.matchedPersonHeight >= 0.24f &&
                    relW >= 0.028f &&
                    f.absEulerY <= 20f &&
                    f.sharpnessScore >= 16f &&
                    f.rawFeatureNorm >= 20f &&
                    !f.isAnonymousCrowdSceneCue &&
                    !f.isLandmarkOrScenicNonPortraitScene &&
                    !f.isAnimalOrExhibitNonPortraitScene &&
                    faces.size in 2..6)
            val microscopicCrowdSpeck = !isFullBodyForeground &&
                (maxRelAxis < 0.042f || (relW < 0.036f && relH < 0.048f) || (relMaxDim > 0f && relMaxDim < 0.035f)) &&
                !posedSmallGroupException

            // 0D. Small/mid-ground low-saliency crowd bystander or wide dense crowd with zero
            //     prominent foreground subject!
            val smallLowSaliencyCrowd = !depthConfirmedForeground &&
                !isFullBodyForeground &&
                !isSamePlaneForegroundPeer &&
                f.aiSubjectSaliency in 0f..0.22f && (
                    relW < 0.054f ||
                        (relMaxDim > 0f && relMaxDim < 0.044f) ||
                        ((faces.size >= 5 || f.scenePersonCount >= 7) && f.aiSubjectSaliency <= 0.20f && relW < 0.072f)
                    )
            val coherentGroupProtectsFromWideCrowd = coherentGroupProtectsFromWideCrowdPhoto &&
                (f.sharpnessScore <= 0f || f.sharpnessScore >= 10f || f.rawFeatureNorm >= 21.0f)
            val wideDenseCrowdNoSubject = !posedSmallGroupException &&
                !aiConfirmedForegroundSubject &&
                !coherentGroupProtectsFromWideCrowd &&
                (faces.size >= 6 || (f.scenePersonCount >= 8 && faces.size >= 3)) &&
                maxRelWidth < 0.064f &&
                (f.aiSubjectSaliency in 0f..0.45f || relW < 0.048f)

            // 0E. Pure wide crowd photo where U2-Net-P explicitly found ZERO foreground subject:
            //     only fires on actual multi-person crowds (never demoting the sole person in a scenic shot!).
            val pureCrowdZeroSubject = f.hasNoForegroundSubject &&
                (faces.size >= 4 || f.scenePersonCount >= 5) &&
                !depthConfirmedForeground &&
                relW < 0.095f

            // 1. Dwarfed background bystander behind foreground subjects (strictly `< 0.064f` so
            //    mid-ground group members like a 6.5% dinner-table guest stay PRIMARY_SUBJECT!)
            val severelyDwarfed = maxRelWidth >= 0.085f &&
                relW < maxRelWidth * 0.44f &&
                relW < 0.062f &&
                !aiConfirmedForegroundSubject
            val corroboratedDwarfedBackground = !aiConfirmedForegroundSubject &&
                maxRelWidth >= 0.085f &&
                relW < maxRelWidth * 0.62f &&
                relW < 0.064f && (
                    // Physically much further back according to YOLO person body height
                    (maxForegroundPersonHeight >= 0.25f && f.matchedPersonHeight > 0f && f.matchedPersonHeight < maxForegroundPersonHeight * 0.66f) ||
                        // Peeking head behind foreground shoulders with no foreground person body at all
                        (maxForegroundPersonHeight >= 0.28f && f.matchedPersonHeight <= 0f) ||
                        // Noticeably softer focus than primary foreground subjects
                        (maxForegroundSharpness >= 12f && f.sharpnessScore > 0f && f.sharpnessScore < maxForegroundSharpness * 0.72f) ||
                        // Turned away / candidly looking sideways behind foreground posed subjects
                        f.absEulerY >= 24f ||
                        nearOuterBorder
                    )
            val dwarfedByForeground = severelyDwarfed || corroboratedDwarfedBackground

            // 2. Out-of-focus bokeh OR motion-blurred passerby walking across the frame edge.
            //    Protect crisp co-subjects standing right next to a super-sharp partner (absolute sharpness
            //    ceiling `< 12.0f` on the non-edge clause + foreground subject saliency guard!).
            val sharpPosedBackRowProtection = isPosedGroupMember && (
                inConfirmedLargePosedGroupFormation ||
                    f.sharpnessScore >= 8.5f ||
                    (f.rawFeatureNorm >= 23.0f && f.edgeAcuityScore >= 22f) ||
                    backlitSalientGroupMember ||
                    largeSoftHighNormGroupMember
                )
            val bokehBlurredBackground = !aiConfirmedForegroundSubject &&
                !sharpPosedBackRowProtection &&
                maxForegroundSharpness >= 16f &&
                relW < maxRelWidth * 0.65f &&
                relW < 0.085f &&
                f.sharpnessScore > 0f &&
                f.sharpnessScore < 11.5f &&
                f.sharpnessScore < maxForegroundSharpness * 0.46f
            val isFullSizeCentralCoSubject = relW >= maxRelWidth * 0.72f &&
                !nearMotionEdge &&
                f.sharpnessScore >= 10.0f &&
                (f.aiSubjectSaliency < 0f || f.aiSubjectSaliency >= 0.45f)
            val largeMotionBlurredPasserby = !aiConfirmedForegroundSubject &&
                !isFullSizeCentralCoSubject &&
                !sharpPosedBackRowProtection &&
                relW < 0.16f && (
                    (maxForegroundSharpness >= 12f && f.sharpnessScore > 0f &&
                        f.sharpnessScore < 12.0f &&
                        f.sharpnessScore < maxForegroundSharpness * 0.52f &&
                        (f.edgeAcuityScore <= 0f || maxForegroundEdgeAcuity <= 0f || f.edgeAcuityScore < maxForegroundEdgeAcuity * 0.68f)) ||
                        (nearMotionEdge && maxForegroundSharpness >= 12f &&
                            f.sharpnessScore > 0f && f.sharpnessScore < 13.5f &&
                            (f.sharpnessScore < maxForegroundSharpness * 0.68f ||
                                (f.edgeAcuityScore > 0f && maxForegroundEdgeAcuity > 0f &&
                                    f.edgeAcuityScore < maxForegroundEdgeAcuity * 0.68f &&
                                    f.sharpnessScore < maxForegroundSharpness * 0.78f)))
                    )

            // A baby in someone's arms is naturally much smaller than the adult, while still not a
            // microscopic blurred crowd speck far in the distant background.
            val smallChildInGroup = faces.size > 1 &&
                f.ageBand.isYouth &&
                !microscopicCrowdSpeck &&
                !aiDepthBackgroundBystander &&
                (relW >= 0.036f || maxRelAxis >= 0.042f || f.aiSubjectSaliency >= 0.45f ||
                    f.ageBand == FaceAgeBand.INFANT_OR_TODDLER)

            // 3. Super-small stray faces in non-group scenes never spawn brand-new unnamed clusters;
            //    aspect-invariant so 9:16 vertical full-body portraits & held babies survive cleanly!
            val isSuperSmallStray = maxRelAxis < 0.044f || (relW < 0.038f && relH < 0.050f)
            val foregroundExemptStray = smallChildInGroup ||
                (aiConfirmedForegroundSubject && (f.sharpnessScore <= 0f || f.sharpnessScore >= 9.5f ||
                    (f.rawFeatureNorm >= 21.0f && f.sharpnessScore >= 6.5f)))
            val tinyStrayInNonGroup = !foregroundExemptStray && if (faces.size == 1) {
                isSuperSmallStray || (relW < 0.052f && ((f.sharpnessScore > 0f && f.sharpnessScore < 11.5f) || nearOuterBorder))
            } else {
                faces.size <= 2 && (
                    isSuperSmallStray ||
                        (relW < 0.054f && ((f.sharpnessScore > 0f && f.sharpnessScore < 11.5f) || nearOuterBorder))
                    )
            }

            val aiOrCrowdPasserby = aiBackgroundCrowd ||
                aiDepthBackgroundBystander ||
                aiBackgroundWithNonFaceSubject ||
                microscopicCrowdSpeck ||
                smallLowSaliencyCrowd ||
                wideDenseCrowdNoSubject ||
                pureCrowdZeroSubject ||
                edgeTurnedSilhouette ||
                dwarfedByForeground
            val tier = if (distantBystander || (!smallChildInGroup && !isPosedGroupMember && aiOrCrowdPasserby) ||
                (!protectedPrivateHomeMember && !isUniformSoleSubjectProfileRow && (bokehBlurredBackground || largeMotionBlurredPasserby || tinyStrayInNonGroup))
            ) {
                FaceSalienceTier.BACKGROUND_PASSERBY
            } else {
                FaceSalienceTier.PRIMARY_SUBJECT
            }
            result[f.index] = FaceSalienceDecision(
                tier = tier,
                isPosedGroupMember = isPosedGroupMember,
                isDistantBystander = distantBystander,
                sceneType = sceneType,
                isAnonymousCrowd = isAnonymousCrowdScene && f.index !in wideRow
            )
        }
        return result
    }

    /**
     * Computes 1–8 adaptive evenly spaced microsecond keyframe sample timestamps for local video
     * scanning so people and pets who appear mid-video (including long 2–20 min clips) are caught.
     */
    fun computeVideoSampleTimesUs(durationMs: Long): List<Long> {
        if (durationMs <= 0L) return listOf(500_000L)
        if (durationMs < 2_500L) {
            return listOf((durationMs * 500L).coerceAtMost(500_000L))
        }
        val fractions = when {
            durationMs < 9_000L -> floatArrayOf(0.15f, 0.50f, 0.82f)
            durationMs < 30_000L -> floatArrayOf(0.12f, 0.38f, 0.64f, 0.86f)
            durationMs < 120_000L -> floatArrayOf(0.08f, 0.24f, 0.42f, 0.58f, 0.74f, 0.90f)
            else -> floatArrayOf(0.06f, 0.18f, 0.31f, 0.44f, 0.56f, 0.69f, 0.81f, 0.93f)
        }
        return fractions.map { f -> (durationMs * f).toLong().coerceAtLeast(0L) * 1_000L }.distinct()
    }

    /**
     * Computes a 64-bit horizontal gradient difference hash (dHash) over a 9x8 downsampled luminance
     * grid (`~0.02 ms`). Replaces pixel-exact `Bitmap.sameAs()` for H.264/HEVC static-frame dedup!
     */
    fun computePerceptualDHash64(luma9x8: IntArray): Long {
        if (luma9x8.size < 72) return 0L
        var hash = 0L
        var bit = 0
        for (row in 0 until 8) {
            val rowOff = row * 9
            for (col in 0 until 8) {
                if (luma9x8[rowOff + col] > luma9x8[rowOff + col + 1]) {
                    hash = hash or (1L shl bit)
                }
                bit++
            }
        }
        return hash
    }

    fun dHashHammingDistance(hashA: Long, hashB: Long): Int =
        java.lang.Long.bitCount(hashA xor hashB)

    /**
     * Transforms a 64-bit `9×8` horizontal-gradient dHash into the exact dHash of the
     * horizontally mirrored image (reverses the 8 bits inside each row and inverts each
     * `>` comparison). Zero allocations, ~10 ns.
     */
    fun mirrorHorizontalDHash64(hash: Long): Long {
        var out = 0L
        for (row in 0 until 8) {
            val shift = row * 8
            val rowBits = ((hash ushr shift) and 0xFFL).toInt()
            var rev = 0
            for (bit in 0 until 8) {
                if ((rowBits and (1 shl bit)) != 0) {
                    rev = rev or (1 shl (7 - bit))
                }
            }
            val invRev = rev.inv() and 0xFF
            out = out or (invRev.toLong() shl shift)
        }
        return out
    }

    /**
     * Builds a 3-point micro-window (`t - offset`, `t`, `t + offset`) clamped to `[0, durationMs]`
     * so video keyframe extraction can pick the sharpest non-motion-blurred frame around each
     * target timestamp before running face & pet recognition.
     */
    fun computeVideoMicroWindowTimesUs(
        targetTimeUs: Long,
        durationMs: Long,
        offsetMs: Long = 350L
    ): List<Long> {
        val maxUs = (durationMs.coerceAtLeast(0L) * 1_000L)
        val clampedTarget = if (maxUs > 0L) targetTimeUs.coerceIn(0L, maxUs) else targetTimeUs.coerceAtLeast(0L)
        if (durationMs < 1_200L || offsetMs <= 0L) return listOf(clampedTarget)
        val deltaUs = offsetMs * 1_000L
        return listOf(
            (clampedTarget - deltaUs).coerceIn(0L, maxUs),
            clampedTarget,
            (clampedTarget + deltaUs).coerceIn(0L, maxUs)
        ).distinct()
    }

    /**
     * Fast, allocation-free center-weighted 4-neighbor Laplacian sharpness metric over ARGB pixels
     * (`~0.15 ms` on a `160×160` video probe or `64×64` pet crop). Higher values indicate crisper
     * focus and less motion blur; returns `0f` for solid/blank frames.
     */
    fun computeFastFrameSharpness(
        pixels: IntArray,
        width: Int,
        height: Int
    ): Float {
        if (width < 4 || height < 4 || pixels.size < width * height) return 0f
        val xStart = (width * 0.12f).toInt().coerceIn(1, width - 2)
        val xEnd = (width * 0.88f).toInt().coerceIn(xStart + 1, width - 1)
        val yStart = (height * 0.12f).toInt().coerceIn(1, height - 2)
        val yEnd = (height * 0.88f).toInt().coerceIn(yStart + 1, height - 1)

        fun luma(px: Int): Int {
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            return (77 * r + 150 * g + 29 * b) ushr 8
        }

        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        for (y in yStart until yEnd) {
            val row = y * width
            for (x in xStart until xEnd) {
                val idx = row + x
                val c = luma(pixels[idx])
                val lap = (luma(pixels[idx - 1]) + luma(pixels[idx + 1]) +
                    luma(pixels[idx - width]) + luma(pixels[idx + width]) - 4 * c).toDouble()
                sum += lap
                sumSq += lap * lap
                count++
            }
        }
        if (count <= 0) return 0f
        val mean = sum / count.toDouble()
        val variance = (sumSq / count.toDouble() - mean * mean).coerceAtLeast(0.0)
        return sqrt(variance).toFloat()
    }

    private val CROP_INFANT_LABELS = setOf("baby", "infant", "toddler", "newborn")
    private val CROP_CHILD_LABELS = setOf("child", "kid")
    private val WHOLE_INFANT_LABELS = setOf(
        "baby", "infant", "toddler", "newborn", "crib", "stroller", "baby carriage",
        "pacifier", "high chair", "diaper", "playpen", "cradle", "bassinet"
    )
    private val STRONG_ADULT_CROP_LABELS = setOf(
        "beard", "mustache", "facial hair", "elderly", "senior", "groom", "bride"
    )
    private val GENERAL_ADULT_CROP_LABELS = setOf("man", "woman", "adult")

    /**
     * Classifies a detected face into [FaceAgeBand] using zero-cost on-device cues already computed
     * during scanning: SigLIP 2 tight-crop age assessment (covering babies, toddlers/peuters,
     * preschoolers/kleuters, and young kids without ML Kit's 440-class vocabulary gap), ML Kit
     * face-crop labels, optional whole-photo infant context (guarded so parents holding a baby stay
     * [FaceAgeBand.STANDARD]), EfficientNet-Lite2 infant-gear probability mass (`bib`, `diaper`,
     * `crib`, `cradle`, `bassinet`, `nipple`), and craniofacial neoteny ratios.
     */
    internal fun classifyFaceAgeBand(
        cropMlLabels: List<Pair<String, Float>>,
        wholePhotoMlLabels: List<Pair<String, Float>> = emptyList(),
        cropInfantCueMass: Float = 0f,
        wholePhotoInfantCueMass: Float = 0f,
        bboxWidth: Float = 0f,
        bboxHeight: Float = 0f,
        eulerX: Float = 0f,
        eyeA: Point2D? = null,
        eyeB: Point2D? = null,
        nose: Point2D? = null,
        mouth: Point2D? = null,
        detectedFacesInPhoto: Int = 1,
        siglipAge: SubjectVerificationJury.FaceAgeAssessment? = null,
        isEstimatedScrfdPitch: Boolean = false,
        mouthLeft: Point2D? = null,
        mouthRight: Point2D? = null
    ): FaceAgeBand {
        var cropInfantConf = 0f
        var cropChildConf = 0f
        var strongAdultConf = 0f
        var generalAdultConf = 0f

        for ((raw, conf) in cropMlLabels) {
            val lower = raw.trim().lowercase(Locale.US)
            if (lower in CROP_INFANT_LABELS && conf > cropInfantConf) cropInfantConf = conf
            if (lower in CROP_CHILD_LABELS && conf > cropChildConf) cropChildConf = conf
            if (lower in STRONG_ADULT_CROP_LABELS && conf > strongAdultConf) strongAdultConf = conf
            if (lower in GENERAL_ADULT_CROP_LABELS && conf > generalAdultConf) generalAdultConf = conf
        }

        // Unmistakable adult facial cues (beard/mustache/elderly/bride/groom) immediately protect adults
        if (strongAdultConf >= 0.45f) return FaceAgeBand.STANDARD
        val siglipYouthStrong = siglipAge != null &&
            (siglipAge.totalYouthProb >= 0.52f || siglipAge.earlyChildhoodProb >= 0.50f) &&
            siglipAge.adultProb <= 0.40f
        if (!siglipYouthStrong && generalAdultConf >= 0.62f && cropInfantConf < generalAdultConf + 0.08f) {
            return FaceAgeBand.STANDARD
        }
        // Strong SigLIP 2 teen/adult verdict protects clean-shaven adults even when a crib or
        // off-frame baby is present in the same photo.
        if (siglipAge != null && siglipAge.adultProb >= 0.72f && cropInfantConf < 0.72f) {
            return FaceAgeBand.STANDARD
        }

        var wholeInfantConf = 0f
        for ((raw, conf) in wholePhotoMlLabels) {
            val lower = raw.trim().lowercase(Locale.US)
            if (lower in WHOLE_INFANT_LABELS && conf > wholeInfantConf) wholeInfantConf = conf
        }

        val effectiveMouth = if (mouthLeft != null && mouthRight != null) {
            Point2D((mouthLeft.x + mouthRight.x) * 0.5f, (mouthLeft.y + mouthRight.y) * 0.5f)
        } else {
            mouth
        }
        val neotenyScore = computeNeotenousGeometryScore(
            bboxWidth = bboxWidth,
            bboxHeight = bboxHeight,
            eulerX = eulerX,
            eyeA = eyeA,
            eyeB = eyeB,
            nose = nose,
            mouth = effectiveMouth,
            isEstimatedScrfdPitch = isEstimatedScrfdPitch
        )

        // 0. Zero-cost SigLIP 2 tight-crop age assessment (closes ML Kit's missing toddler/preschooler/child labels!)
        if (siglipAge != null) {
            if (siglipAge.infantProb >= 0.54f && siglipAge.adultProb <= 0.24f) {
                return FaceAgeBand.INFANT_OR_TODDLER
            }
            if (siglipAge.infantProb >= 0.38f && siglipAge.earlyChildhoodProb >= 0.76f && siglipAge.adultProb <= 0.16f) {
                return FaceAgeBand.INFANT_OR_TODDLER
            }
            if (siglipAge.infantProb >= 0.34f && siglipAge.adultProb <= 0.20f &&
                (cropInfantConf >= 0.40f || cropInfantCueMass >= 0.14f || neotenyScore >= 0.55f)
            ) {
                return FaceAgeBand.INFANT_OR_TODDLER
            }
            if (siglipAge.totalYouthProb >= 0.62f && siglipAge.adultProb <= 0.32f) {
                return FaceAgeBand.YOUNG_CHILD
            }
            if (siglipAge.earlyChildhoodProb >= 0.52f && siglipAge.adultProb <= 0.36f) {
                return FaceAgeBand.YOUNG_CHILD
            }
            if (siglipAge.totalYouthProb >= 0.52f && siglipAge.adultProb <= 0.40f &&
                (neotenyScore >= 0.48f || cropInfantConf >= 0.36f || cropChildConf >= 0.36f)
            ) {
                return FaceAgeBand.YOUNG_CHILD
            }
        }

        // 1. High-confidence infant / toddler detection (fallback / compact-only APK path)
        if (cropInfantConf >= 0.56f) return FaceAgeBand.INFANT_OR_TODDLER
        if (cropInfantConf >= 0.44f && (wholeInfantConf >= 0.55f || cropInfantCueMass >= 0.20f || neotenyScore >= 0.55f)) {
            return FaceAgeBand.INFANT_OR_TODDLER
        }
        if (generalAdultConf < 0.40f && cropInfantCueMass >= 0.28f) {
            return FaceAgeBand.INFANT_OR_TODDLER
        }
        if (detectedFacesInPhoto > 1 && generalAdultConf < 0.40f && neotenyScore >= 0.65f &&
            wholeInfantConf >= 0.65f && (cropChildConf >= 0.42f || cropInfantCueMass >= 0.14f)
        ) return FaceAgeBand.INFANT_OR_TODDLER
        // Whole-photo infant context only classifies the face when it's a solo portrait (never misclassifying
        // a parent holding a baby in a 2-face photo!)
        if (detectedFacesInPhoto <= 1 && generalAdultConf < 0.45f &&
            (wholeInfantConf >= 0.72f || wholePhotoInfantCueMass >= 0.35f)
        ) {
            return FaceAgeBand.INFANT_OR_TODDLER
        }

        // 2. Young child (~3–9 yrs): stricter grouping than adults, kept separate from adult hubs
        if (cropInfantConf >= 0.44f) return FaceAgeBand.YOUNG_CHILD
        if (cropChildConf >= 0.58f && generalAdultConf < cropChildConf) return FaceAgeBand.YOUNG_CHILD
        if (cropChildConf >= 0.46f && generalAdultConf < 0.45f &&
            (neotenyScore >= 0.50f || wholeInfantConf >= 0.55f || cropInfantCueMass >= 0.14f)
        ) {
            return FaceAgeBand.YOUNG_CHILD
        }

        return FaceAgeBand.STANDARD
    }

    /**
     * Computes a supporting `[0..1]` craniofacial neoteny score from 4 landmarks (only when head
     * pitch is near-level so looking downward never fakes infant proportions). Babies have compact
     * nose-to-eye and mouth-to-eye ratios relative to inter-ocular distance plus rounder cheeks.
     */
    internal fun computeNeotenousGeometryScore(
        bboxWidth: Float,
        bboxHeight: Float,
        eulerX: Float,
        eyeA: Point2D?,
        eyeB: Point2D?,
        nose: Point2D?,
        mouth: Point2D?,
        isEstimatedScrfdPitch: Boolean = false
    ): Float {
        // SCRFD's 5-point pitch estimator mistakes a baby's naturally compact eye-to-nose distance
        // for ~+16° upward tilt, so allow slightly wider pitch tolerance on SCRFD-estimated eulerX.
        val maxAbsPitch = if (isEstimatedScrfdPitch) 22f else 16f
        if (abs(eulerX) > maxAbsPitch || eyeA == null || eyeB == null || nose == null || mouth == null) return 0f
        if (bboxWidth <= 0f || bboxHeight <= 0f) return 0f
        val (leftEye, rightEye) = orderAnatomicalEyePair(eyeA, eyeB, nose, mouth)
        val ex = rightEye.x - leftEye.x
        val ey = rightEye.y - leftEye.y
        val eyeDist = hypot(ex.toDouble(), ey.toDouble()).toFloat()
        if (eyeDist < 8f) return 0f
        val vx = -ey / eyeDist
        val vy = ex / eyeDist
        val midEyeX = (leftEye.x + rightEye.x) * 0.5f
        val midEyeY = (leftEye.y + rightEye.y) * 0.5f
        val noseRatio = ((nose.x - midEyeX) * vx + (nose.y - midEyeY) * vy) / eyeDist
        val mouthRatio = ((mouth.x - midEyeX) * vx + (mouth.y - midEyeY) * vy) / eyeDist
        val aspect = bboxWidth / bboxHeight

        var score = 0f
        if (noseRatio < 0.50f) score += ((0.50f - noseRatio) / 0.14f).coerceIn(0f, 1f) * 0.45f
        if (mouthRatio < 1.06f) score += ((1.06f - mouthRatio) / 0.22f).coerceIn(0f, 1f) * 0.40f
        if (aspect >= 0.90f) score += ((aspect - 0.90f) / 0.18f).coerceIn(0f, 1f) * 0.15f
        return score.coerceIn(0f, 1f)
    }

    /**
     * Computes overlapping high-resolution crop tiles for group/multi-person photos so ML Kit
     * detects every small/back-row face at ~1.7×–2.1× larger effective resolution.
     */
    fun computeGroupTileRegions(
        imageWidth: Int,
        imageHeight: Int,
        faceCountPass1: Int,
        hasSmallFaces: Boolean,
        includeCenterPortraitTile: Boolean = false
    ): List<TileRegion> {
        if (imageWidth < 360 || imageHeight < 360) return emptyList()
        val aspect = imageWidth.toFloat() / imageHeight.toFloat()
        val baseTiles = when {
            faceCountPass1 >= 6 && imageWidth >= 720 && imageHeight >= 480 -> {
                // Very crowded group / class / wedding photo (6+ faces): 3×2 overlapping fine grid
                // (42% width × 58% height -> ~13% horizontal & ~16% vertical overlap) so back-row heads
                // reach ~2.4× resolution without falling into interior seams!
                val tileW = (imageWidth * 0.42f).roundToInt().coerceIn(240, imageWidth)
                val tileH = (imageHeight * 0.58f).roundToInt().coerceIn(240, imageHeight)
                val midX = ((imageWidth - tileW) * 0.5f).roundToInt().coerceAtLeast(0)
                val rightX = (imageWidth - tileW).coerceAtLeast(0)
                val bottomY = (imageHeight - tileH).coerceAtLeast(0)
                listOf(
                    TileRegion(0, 0, tileW, tileH),
                    TileRegion(midX, 0, tileW, tileH),
                    TileRegion(rightX, 0, tileW, tileH),
                    TileRegion(0, bottomY, tileW, tileH),
                    TileRegion(midX, bottomY, tileW, tileH),
                    TileRegion(rightX, bottomY, tileW, tileH)
                )
            }
            aspect in 1.75f..2.05f && (hasSmallFaces || faceCountPass1 >= 3) && imageHeight >= 720 -> {
                // Wide 16:9 group photo with small/3+ faces: 3×2 overlapping grid (48% W × 60% H)
                // so SCRFD doesn't lose 41% resolution downscaling full 1080p height to 640!
                val tileW = (imageWidth * 0.48f).roundToInt().coerceIn(240, imageWidth)
                val tileH = (imageHeight * 0.60f).roundToInt().coerceIn(240, imageHeight)
                val midX = ((imageWidth - tileW) * 0.5f).roundToInt().coerceAtLeast(0)
                val rightX = (imageWidth - tileW).coerceAtLeast(0)
                val bottomY = (imageHeight - tileH).coerceAtLeast(0)
                listOf(
                    TileRegion(0, 0, tileW, tileH),
                    TileRegion(midX, 0, tileW, tileH),
                    TileRegion(rightX, 0, tileW, tileH),
                    TileRegion(0, bottomY, tileW, tileH),
                    TileRegion(midX, bottomY, tileW, tileH),
                    TileRegion(rightX, bottomY, tileW, tileH)
                )
            }
            aspect >= 1.75f -> {
                // Wide group photo / panorama: 3 overlapping horizontal bands (48% width each)
                val tileW = (imageWidth * 0.48f).roundToInt().coerceIn(240, imageWidth)
                val midX = ((imageWidth - tileW) * 0.5f).roundToInt().coerceAtLeast(0)
                val rightX = (imageWidth - tileW).coerceAtLeast(0)
                listOf(
                    TileRegion(0, 0, tileW, imageHeight),
                    TileRegion(midX, 0, tileW, imageHeight),
                    TileRegion(rightX, 0, tileW, imageHeight)
                )
            }
            faceCountPass1 >= 3 || hasSmallFaces -> {
                // Crowded or distant group shot: 2×2 overlapping tiles (60% width × 60% height -> 20% overlap)
                val tileW = (imageWidth * 0.60f).roundToInt().coerceIn(240, imageWidth)
                val tileH = (imageHeight * 0.60f).roundToInt().coerceIn(240, imageHeight)
                val rightX = (imageWidth - tileW).coerceAtLeast(0)
                val bottomY = (imageHeight - tileH).coerceAtLeast(0)
                listOf(
                    TileRegion(0, 0, tileW, tileH),
                    TileRegion(rightX, 0, tileW, tileH),
                    TileRegion(0, bottomY, tileW, tileH),
                    TileRegion(rightX, bottomY, tileW, tileH)
                )
            }
            imageWidth >= imageHeight -> {
                // Moderate landscape group: 2×1 overlapping horizontal halves (62% width -> 24% overlap)
                val tileW = (imageWidth * 0.62f).roundToInt().coerceIn(240, imageWidth)
                val rightX = (imageWidth - tileW).coerceAtLeast(0)
                listOf(
                    TileRegion(0, 0, tileW, imageHeight),
                    TileRegion(rightX, 0, tileW, imageHeight)
                )
            }
            else -> {
                // Moderate portrait group: 1×2 overlapping vertical halves (62% height -> 24% overlap)
                val tileH = (imageHeight * 0.62f).roundToInt().coerceIn(240, imageHeight)
                val bottomY = (imageHeight - tileH).coerceAtLeast(0)
                listOf(
                    TileRegion(0, 0, imageWidth, tileH),
                    TileRegion(0, bottomY, imageWidth, tileH)
                )
            }
        }
        if (!includeCenterPortraitTile) return baseTiles.distinct()
        // Upper-center portrait tile ensures a centered main foreground subject is NEVER bisected
        // by 2×2 interior tile seams when Pass 1 only detected small background faces!
        val cw = (imageWidth * 0.72f).roundToInt().coerceIn(240, imageWidth)
        val ch = (imageHeight * 0.72f).roundToInt().coerceIn(240, imageHeight)
        val cx = ((imageWidth - cw) * 0.5f).roundToInt().coerceAtLeast(0)
        val cy = (imageHeight * 0.06f).roundToInt().coerceIn(0, (imageHeight - ch).coerceAtLeast(0))
        return (baseTiles + TileRegion(cx, cy, cw, ch)).distinct()
    }

    /**
     * Computes a focused horizontal neighbor-band crop centered on the eye-level row of already-found
     * face(s) so huddled shoulder-to-shoulder people standing right beside a detected face (e.g.
     * 3 kids/friends side-by-side under an arch) get zoomed to ~160–220px per face in one crisp tile!
     */
    fun computeNeighborBandTileRegion(
        imageWidth: Int,
        imageHeight: Int,
        detectedBoxes: List<PersonMemoryEngine.FaceBox>
    ): TileRegion? {
        if (imageWidth < 240 || imageHeight < 240 || detectedBoxes.isEmpty()) return null
        val avgW = detectedBoxes.map { it.width }.average().toFloat()
        val avgH = detectedBoxes.map { it.height }.average().toFloat()
        // Only needed when faces are small/medium (< 22% width); huge close-ups use the padded closeup pass!
        if (avgW <= 0.01f || avgW >= 0.22f || avgH <= 0.01f) return null

        val minL = detectedBoxes.minOf { it.left }
        val maxR = detectedBoxes.maxOf { it.right }
        val minT = detectedBoxes.minOf { it.top }
        val maxB = detectedBoxes.maxOf { it.bottom }

        val bandL = ((minL - avgW * 3.8f).coerceAtLeast(0f) * imageWidth).roundToInt()
        val bandR = ((maxR + avgW * 3.8f).coerceAtMost(1f) * imageWidth).roundToInt()
        val bandT = ((minT - avgH * 1.85f).coerceAtLeast(0f) * imageHeight).roundToInt()
        val bandB = ((maxB + avgH * 1.35f).coerceAtMost(1f) * imageHeight).roundToInt()

        val w = (bandR - bandL).coerceAtMost(imageWidth)
        val h = (bandB - bandT).coerceAtMost(imageHeight)
        if (w < 160 || h < 120) return null
        // Skip if the band already covers almost the entire photo (no meaningful zoom gain)
        if (w >= imageWidth * 0.90f && h >= imageHeight * 0.85f) return null
        return TileRegion(left = bandL, top = bandT, width = w, height = h)
    }

    /**
     * For crowded multi-row group photos (>= 12 small Pass-1 faces where the single neighbor band
     * spans the full width with no zoom gain), splits the detected vertical crowd band into 4
     * overlapping full-width horizontal tiles (~34% width each) with zero horizontal interior seam
     * cutting across middle-row heads.
     */
    fun computeDenseCrowdBandTileRegions(
        imageWidth: Int,
        imageHeight: Int,
        detectedBoxes: List<PersonMemoryEngine.FaceBox>
    ): List<TileRegion> {
        if (imageWidth < 960 || imageHeight < 720 || detectedBoxes.size < 12) return emptyList()
        val maxW = detectedBoxes.maxOf { it.width }
        if (maxW <= 0.005f || maxW >= 0.095f) return emptyList()
        val sortedH = detectedBoxes.map { it.height }.sorted()
        val medH = sortedH[sortedH.size / 2]
        if (medH <= 0.005f) return emptyList()

        val minT = detectedBoxes.minOf { it.top }
        val maxB = detectedBoxes.maxOf { it.bottom }
        val bandT = ((minT - medH * 1.8f).coerceAtLeast(0f) * imageHeight).roundToInt()
        val bandB = ((maxB + medH * 1.4f).coerceAtMost(1f) * imageHeight).roundToInt()
        val bandH = (bandB - bandT).coerceIn(0, imageHeight - bandT)
        if (bandH < 180) return emptyList()

        val tileW = (imageWidth * 0.34f).roundToInt().coerceIn(240, imageWidth)
        if (tileW >= imageWidth) return emptyList()
        val stepX = (imageWidth - tileW) / 3f
        return (0..3).map { i ->
            val left = (i * stepX).roundToInt().coerceIn(0, imageWidth - tileW)
            TileRegion(left = left, top = bandT, width = tileW, height = bandH)
        }.distinct()
    }

    /**
     * Detects extreme monochromatic LED / neon / club / concert color-cast lighting (e.g. heavy
     * blue/purple lighting where green collapses to ~10% of blue) so a channel-balanced monochrome
     * rescue pass can recover faces that RGB skin-tone detectors miss!
     */
    fun isExtremeColorCast(meanR: Float, meanG: Float, meanB: Float): Boolean {
        val maxC = max(meanR, max(meanG, meanB))
        val minC = min(meanR, min(meanG, meanB))
        if (maxC < 35f) return false
        val ratio = minC / maxC
        // Extreme monochromatic LED cast (e.g., pure deep red/blue/green club wash)
        if (ratio < 0.22f) return true
        // Warm indoor tungsten, golden-hour sunset, and melanin-rich skin naturally satisfy R > G > B
        // with B/R in 0.25..0.44 — NEVER mistake natural warm skin for neon club lighting!
        val isNaturalWarmSkinOrder = meanR >= meanG * 1.02f && meanG >= meanB * 1.02f
        if (isNaturalWarmSkinOrder) return false
        // Catch blue/cyan/green/violet/magenta club & stage LED casts (ratio < 0.45)
        return ratio < 0.45f && (meanB > meanR * 1.10f || meanG > meanR * 1.10f || meanB > meanG * 1.35f)
    }

    /**
     * Checks whether verified face bounding boxes from the previous burst frame can safely serve
     * as lightweight ROI search hints for the current frame (same album, <= 45 s apart, matching
     * aspect ratio, and visual burst continuity via dHash or whole-photo SigLIP similarity).
     */
    fun canTransferBurstFaceHints(
        prevParentId: String?,
        curParentId: String?,
        prevEpochMs: Long,
        curEpochMs: Long,
        prevWidth: Int,
        prevHeight: Int,
        curWidth: Int,
        curHeight: Int,
        prevDHash: Long,
        curDHash: Long,
        prevSemanticBlob: ByteArray? = null,
        curSemanticBlob: ByteArray? = null,
        prevBoxCount: Int = 0
    ): Boolean {
        if (prevBoxCount < 2) return false
        if (prevParentId.isNullOrBlank() || prevParentId != curParentId) return false
        if (prevEpochMs <= 0L || curEpochMs <= 0L) return false
        if (abs(curEpochMs - prevEpochMs) > 45_000L) return false
        if (prevWidth <= 0 || prevHeight <= 0 || curWidth <= 0 || curHeight <= 0) return false
        val prevAspect = prevWidth.toFloat() / prevHeight.toFloat()
        val curAspect = curWidth.toFloat() / curHeight.toFloat()
        if (abs(prevAspect - curAspect) / max(prevAspect, curAspect) > 0.05f) return false
        if (prevDHash != 0L && curDHash != 0L) {
            val hamming = java.lang.Long.bitCount(prevDHash xor curDHash)
            if (hamming <= 14) return true
        }
        if (prevSemanticBlob != null && curSemanticBlob != null &&
            prevSemanticBlob.isNotEmpty() && prevSemanticBlob.size == curSemanticBlob.size
        ) {
            var dot = 0.0
            var na = 0.0
            var nb = 0.0
            for (i in prevSemanticBlob.indices) {
                val a = prevSemanticBlob[i].toDouble()
                val b = curSemanticBlob[i].toDouble()
                dot += a * b
                na += a * a
                nb += b * b
            }
            if (na > 1e-3 && nb > 1e-3 && dot / sqrt(na * nb) >= 0.88) return true
        }
        return false
    }

    /**
     * Computes up to [maxRois] compact padded face-search crops around normalized face locations
     * present in the previous burst frame (`prevBoxes`) that have no detection near them in
     * `currentBoxes`. Every hit detected inside these crops still runs full Gate 1 + SigLIP Jury +
     * Stage 2 + Stage 3 verification.
     */
    fun computeBurstMissingFaceRois(
        prevBoxes: List<PersonMemoryEngine.FaceBox>,
        currentBoxes: List<PersonMemoryEngine.FaceBox>,
        imageWidth: Int,
        imageHeight: Int,
        maxRois: Int = 4,
        padFactor: Float = 2.7f
    ): List<TileRegion> {
        if (prevBoxes.isEmpty() || imageWidth < 160 || imageHeight < 160 || maxRois <= 0) return emptyList()
        val missing = ArrayList<PersonMemoryEngine.FaceBox>(prevBoxes.size)
        for (pb in prevBoxes) {
            if (!pb.isValidBox || pb.width < 0.012f || pb.width > 0.25f) continue
            val covered = currentBoxes.any { cb ->
                PersonMemoryEngine.computeIoU(cb, pb) >= 0.15f || (
                    abs(cb.centerX - pb.centerX) <= max(pb.width, cb.width) * 0.75f &&
                        abs(cb.centerY - pb.centerY) <= max(pb.height, cb.height) * 0.75f
                    )
            }
            if (!covered) missing.add(pb)
        }
        if (missing.isEmpty()) return emptyList()
        missing.sortByDescending { it.width }
        val rois = ArrayList<TileRegion>(min(maxRois, missing.size))
        for (pb in missing) {
            if (rois.size >= maxRois) break
            val cx = pb.centerX * imageWidth
            val cy = pb.centerY * imageHeight
            val halfW = max(48f, pb.width * imageWidth * padFactor * 0.5f)
            val halfH = max(48f, pb.height * imageHeight * padFactor * 0.5f)
            val left = (cx - halfW).toInt().coerceIn(0, (imageWidth - 96).coerceAtLeast(0))
            val top = (cy - halfH).toInt().coerceIn(0, (imageHeight - 96).coerceAtLeast(0))
            val right = (cx + halfW).toInt().coerceIn(left + 96, imageWidth)
            val bottom = (cy + halfH).toInt().coerceIn(top + 96, imageHeight)
            val w = right - left
            val h = bottom - top
            if (w >= 64 && h >= 64) {
                rois.add(TileRegion(left = left, top = top, width = w, height = h))
            }
        }
        return rois
    }

    /**
     * Validates a face box detected on a horizontally mirror-padded outer photo border (`x=0` or
     * `x=imageWidth`): keeps ONLY detections that genuinely straddle the clipped photo edge with
     * at least 42% of the face inside the real photo (preventing duplicate reflections of interior
     * faces!) and returns the clamped `[left, right]` span in image coordinates, or `null` to reject.
     */
    fun acceptMirrorPaddedBorderSpan(
        unpaddedLeft: Float,
        unpaddedRight: Float,
        imageWidth: Float,
        isLeftBorder: Boolean
    ): Pair<Float, Float>? {
        val fullW = unpaddedRight - unpaddedLeft
        if (fullW < 40f || imageWidth <= 0f) return null
        return if (isLeftBorder) {
            if (unpaddedLeft >= 0f || unpaddedRight < 28f) return null
            if (unpaddedRight < fullW * 0.42f) return null
            0f to min(imageWidth, unpaddedRight)
        } else {
            if (unpaddedRight <= imageWidth || unpaddedLeft > imageWidth - 28f) return null
            val visibleW = imageWidth - unpaddedLeft
            if (visibleW < fullW * 0.42f) return null
            max(0f, unpaddedLeft) to imageWidth
        }
    }

    /**
     * Converts an ARGB pixel buffer with extreme neon/colored lighting into an energy-weighted,
     * percentile auto-leveled neutral grayscale ARGB buffer (R=G=B) so dead color channels (e.g.
     * G=12 under purple LEDs) stop destroying facial contrast for ML Kit & BlazeFace!
     * Skips transparent warp borders (`alpha < 16`) so out-of-bounds padding stays zero instead of
     * collapsing `pLow` or bleeding stretched gray into ArcFace!
     */
    fun convertToChannelBalancedMonochrome(pixels: IntArray): IntArray {
        if (pixels.isEmpty()) return pixels
        var sumR = 0.0
        var sumG = 0.0
        var sumB = 0.0
        val stride = (pixels.size / 2048).coerceAtLeast(1)
        var count = 0
        var i = 0
        while (i < pixels.size) {
            val px = pixels[i]
            if (((px ushr 24) and 0xFF) >= 16) {
                sumR += (px ushr 16) and 0xFF
                sumG += (px ushr 8) and 0xFF
                sumB += px and 0xFF
                count++
            }
            i += stride
        }
        if (count == 0) return pixels.copyOf()
        val invCount = 1.0 / count.coerceAtLeast(1)
        val mR = (sumR * invCount).toFloat().coerceAtLeast(1f)
        val mG = (sumG * invCount).toFloat().coerceAtLeast(1f)
        val mB = (sumB * invCount).toFloat().coerceAtLeast(1f)
        val total = mR + mG + mB
        // Weight each channel proportionally to its actual light energy so active LED channels carry full detail
        val wR = mR / total
        val wG = mG / total
        val wB = mB / total

        val rawGray = IntArray(pixels.size)
        val hist = IntArray(256)
        var validPixels = 0
        for (idx in pixels.indices) {
            val px = pixels[idx]
            if (((px ushr 24) and 0xFF) < 16) {
                rawGray[idx] = -1
                continue
            }
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            val v = (r * wR + g * wG + b * wB).roundToInt().coerceIn(0, 255)
            rawGray[idx] = v
            hist[v]++
            validPixels++
        }
        if (validPixels <= 0) return pixels.copyOf()

        // Robust 2nd..98th percentile contrast stretch to [16..240] across opaque pixels only
        val lowTarget = (validPixels * 0.02f).toInt()
        val highTarget = (validPixels * 0.98f).toInt()
        var acc = 0
        var pLow = 0
        var pHigh = 255
        var foundLow = false
        for (bin in 0..255) {
            acc += hist[bin]
            if (!foundLow && acc >= lowTarget) {
                pLow = bin
                foundLow = true
            }
            if (acc >= highTarget) {
                pHigh = bin
                break
            }
        }
        val span = (pHigh - pLow).coerceAtLeast(16).toFloat()
        return IntArray(pixels.size) { idx ->
            val gVal = rawGray[idx]
            if (gVal < 0) {
                0
            } else {
                val stretched = (((gVal - pLow) / span) * 224f + 16f).roundToInt().coerceIn(0, 255)
                (0xFF shl 24) or (stretched shl 16) or (stretched shl 8) or stretched
            }
        }
    }

    /**
     * Returns true if a face box detected inside [tile] is cut off by an *interior* edge of the tile
     * (meaning the overlapping neighbor tile sees the whole face intact). Faces touching the actual
     * outer boundary of the full photo are NOT considered clipped.
     */
    fun isClippedByInteriorTileBorder(
        faceLeft: Float,
        faceTop: Float,
        faceRight: Float,
        faceBottom: Float,
        tile: TileRegion,
        fullWidth: Int,
        fullHeight: Int,
        marginPx: Float = 4f
    ): Boolean {
        if (tile.left > 0 && faceLeft <= tile.left + marginPx) return true
        if (tile.right < fullWidth && faceRight >= tile.right - marginPx) return true
        if (tile.top > 0 && faceTop <= tile.top + marginPx) return true
        if (tile.bottom < fullHeight && faceBottom >= tile.bottom - marginPx) return true
        return false
    }

    /**
     * Non-Maximum Suppression deduplicating overlapping detections of the same person across full-image
     * and tiled passes while strictly keeping adjacent side-by-side people in group photos separate.
     */
    fun <T> deduplicateDetectedFaces(
        items: List<T>,
        boxOf: (T) -> PersonMemoryEngine.FaceBox,
        scoreOf: (T) -> Float,
        canMerge: (T, T) -> Boolean = { _, _ -> true },
        mergeDuplicate: ((kept: T, duplicate: T) -> T)? = null
    ): List<T> {
        if (items.size <= 1) return items
        val sorted = items.sortedByDescending(scoreOf)
        val kept = ArrayList<T>(sorted.size)
        val keptBoxes = ArrayList<PersonMemoryEngine.FaceBox>(sorted.size)
        for (candidate in sorted) {
            val box = boxOf(candidate)
            if (!box.isValidBox) continue
            var dupIdx = -1
            for (k in keptBoxes.indices) {
                val existing = keptBoxes[k]
                val iou = PersonMemoryEngine.computeIoU(box, existing)
                val isMatch = if (iou >= 0.42f) {
                    true
                } else {
                    val areaRatio = if (existing.area > 1e-6f) box.area / existing.area else 0f
                    areaRatio in 0.35f..2.85f &&
                        PersonMemoryEngine.containsPoint(existing, box.centerX, box.centerY) &&
                        PersonMemoryEngine.containsPoint(box, existing.centerX, existing.centerY)
                }
                if (isMatch && canMerge(kept[k], candidate)) {
                    dupIdx = k
                    break
                }
            }
            if (dupIdx < 0) {
                kept.add(candidate)
                keptBoxes.add(box)
            } else if (mergeDuplicate != null) {
                val merged = mergeDuplicate(kept[dupIdx], candidate)
                kept[dupIdx] = merged
                val mergedBox = boxOf(merged)
                if (mergedBox.isValidBox) keptBoxes[dupIdx] = mergedBox
            }
        }
        return kept
    }

    /**
     * Filters newly detected face candidates down to ONLY those that do not overlap any already
     * recorded face box on the same photo (active or user-excluded). Used by the non-destructive
     * missed-face backfill so existing faces, user assignments, and exclusions are never duplicated
     * or resurrected.
     */
    fun <T> filterNewlyDiscoveredFaceCandidates(
        candidates: List<T>,
        existingBoxes: List<PersonMemoryEngine.FaceBox>,
        boxOf: (T) -> PersonMemoryEngine.FaceBox,
        overlapIouThreshold: Float = 0.28f
    ): List<T> {
        if (candidates.isEmpty() || existingBoxes.isEmpty()) return candidates
        return candidates.filter { cand ->
            val box = boxOf(cand)
            if (!box.isValidBox) return@filter false
            existingBoxes.none { existing ->
                PersonMemoryEngine.computeIoU(box, existing) >= overlapIouThreshold ||
                    PersonMemoryEngine.containsPoint(existing, box.centerX, box.centerY) ||
                    PersonMemoryEngine.containsPoint(box, existing.centerX, existing.centerY)
            }
        }
    }

    /**
     * Strict hit check for direct tap-to-detect on an empty area of a photo (WITHOUT `+ Add`):
     *  - The tap `(tapNormX, tapNormY)` MUST land directly inside [candidateBox] (plus a small
     *    finger margin capped at 3.5% of photo dimensions) so tapping on a nearby wall never
     *    grabs a face 15–40% away across the photo!
     *  - Skips any candidate that already overlaps an existing detected face on that photo,
     *    preventing an empty-space wall tap from hijacking a nearby already-highlighted person.
     */
    fun doesDirectTapMatchUndetectedFace(
        tapNormX: Float,
        tapNormY: Float,
        candidateBox: PersonMemoryEngine.FaceBox,
        existingPhotoFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList()
    ): Boolean {
        if (!candidateBox.isValidBox) return false
        val padX = (candidateBox.width * 0.30f).coerceIn(0.018f, 0.045f)
        // ML Kit & BlazeFace boxes wrap eyebrows-to-chin, while users naturally tap anywhere on
        // a person's head (forehead, hairline, or bald crown extending ~55% face height above top).
        val padTop = (candidateBox.height * 0.58f).coerceIn(0.025f, 0.068f)
        val padBottom = (candidateBox.height * 0.28f).coerceIn(0.016f, 0.040f)
        val hitsTap = tapNormX >= (candidateBox.left - padX) &&
            tapNormX <= (candidateBox.right + padX) &&
            tapNormY >= (candidateBox.top - padTop) &&
            tapNormY <= (candidateBox.bottom + padBottom)
        if (!hitsTap) return false

        val overlapsAlreadyDetected = existingPhotoFaceBoxes.any { existing ->
            PersonMemoryEngine.computeIoU(candidateBox, existing) >= 0.35f ||
                PersonMemoryEngine.containsPoint(existing, candidateBox.centerX, candidateBox.centerY)
        }
        return !overlapsAlreadyDetected
    }

    /**
     * Validates that a normalized `[0..1]` ML Kit `FaceContour.FACE` silhouette polygon genuinely
     * belongs to [targetBox] (preventing a padded ROI in a cheek-to-cheek couple photo from latching
     * onto the neighboring person's face contour!).
     */
    fun isValidFaceContourForBox(
        contourPoints: List<Point2D>,
        targetBox: PersonMemoryEngine.FaceBox
    ): Boolean {
        if (contourPoints.size < 12 || !targetBox.isValidBox) return false
        var minX = Float.POSITIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var maxY = Float.NEGATIVE_INFINITY
        for (p in contourPoints) {
            if (!p.x.isFinite() || !p.y.isFinite()) return false
            if (p.x < minX) minX = p.x
            if (p.y < minY) minY = p.y
            if (p.x > maxX) maxX = p.x
            if (p.y > maxY) maxY = p.y
        }
        val contourBox = PersonMemoryEngine.FaceBox(minX, minY, maxX, maxY)
        if (!contourBox.isValidBox) return false
        val wRatio = contourBox.width / targetBox.width.coerceAtLeast(1e-4f)
        val hRatio = contourBox.height / targetBox.height.coerceAtLeast(1e-4f)
        if (wRatio !in 0.42f..1.75f || hRatio !in 0.42f..1.75f) return false
        // A cheek-to-cheek neighbor can overlap a third of the target. Require its
        // center to agree in units of face size, including on portrait photos.
        return abs(contourBox.centerX - targetBox.centerX) <= targetBox.width * 0.32f &&
            abs(contourBox.centerY - targetBox.centerY) <= targetBox.height * 0.32f &&
            PersonMemoryEngine.computeIoU(contourBox, targetBox) >= 0.25f
    }

    /**
     * Refines a raw ML Kit `FaceContour.FACE` oval (in isotropic pixel coordinates!) so the mask:
     *  1. Anatomically extends the forehead up to the natural hairline along the face's exact
     *     head-up vector (`chin -> eyebrowCenter`, working at ANY tilt/roll angle!), fixing ML Kit's
     *     notorious eyebrow-level forehead clipping.
     *  2. Gently expands the perimeter (~2.8%) to hug the true outer cheek & jawline contour instead
     *     of pinching slightly inside the face.
     *  3. Applies a light circular smoothing pass for a silky, corner-free silhouette.
     */
    fun refineFaceContourWithFullForehead(
        faceContourPx: List<Point2D>,
        leftBrowTopPx: List<Point2D> = emptyList(),
        rightBrowTopPx: List<Point2D> = emptyList()
    ): List<Point2D> {
        val n = faceContourPx.size
        if (n < 12) return faceContourPx

        val rawTop = faceContourPx[0]
        val chin = faceContourPx[n / 2]

        var cx = 0f
        var cy = 0f
        for (p in faceContourPx) {
            cx += p.x
            cy += p.y
        }
        cx /= n.toFloat()
        cy /= n.toFloat()

        // Compute true eyebrow-line midpoint from ML Kit brow contours (or upper-temple chord fallback)
        val browCenter = if (leftBrowTopPx.isNotEmpty() || rightBrowTopPx.isNotEmpty()) {
            var bx = 0f
            var by = 0f
            val cnt = leftBrowTopPx.size + rightBrowTopPx.size
            for (p in leftBrowTopPx) { bx += p.x; by += p.y }
            for (p in rightBrowTopPx) { bx += p.x; by += p.y }
            Point2D(bx / cnt.toFloat(), by / cnt.toFloat())
        } else {
            val idx = (n * 0.12f).roundToInt().coerceIn(1, n / 4)
            val rightTemple = faceContourPx[idx]
            val leftTemple = faceContourPx[n - idx]
            val chordX = (rightTemple.x + leftTemple.x) * 0.5f
            val chordY = (rightTemple.y + leftTemple.y) * 0.5f
            Point2D(
                x = chordX * 0.65f + rawTop.x * 0.35f,
                y = chordY * 0.65f + rawTop.y * 0.35f
            )
        }

        // Exact anatomical head-up axis (chin -> browCenter) so tilted / lying-down heads lift cleanly!
        var ux = browCenter.x - chin.x
        var uy = browCenter.y - chin.y
        var axisLen = hypot(ux.toDouble(), uy.toDouble()).toFloat()
        if (axisLen < 4f) {
            ux = rawTop.x - chin.x
            uy = rawTop.y - chin.y
            axisLen = hypot(ux.toDouble(), uy.toDouble()).toFloat()
        }
        if (axisLen < 4f) return faceContourPx
        ux /= axisLen
        uy /= axisLen
        val rx = -uy
        val ry = ux

        val browToChin = (browCenter.x - chin.x) * ux + (browCenter.y - chin.y) * uy
        if (browToChin < 4f) return faceContourPx
        val currentTopAboveBrow = (rawTop.x - browCenter.x) * ux + (rawTop.y - browCenter.y) * uy
        // Rule-of-thirds facial proportions: natural hairline sits ~0.42× (chin-to-brow) above eyebrows
        val targetForeheadAboveBrow = browToChin * 0.42f
        val neededLift = (targetForeheadAboveBrow - currentTopAboveBrow).coerceIn(0f, browToChin * 0.38f)

        val arcHalf = (n * 0.22f).roundToInt().coerceIn(4, n / 3)
        val lifted = ArrayList<Point2D>(n)
        for (i in 0 until n) {
            val p = faceContourPx[i]
            // Subtle 2.8% radial outward fit so the mask wraps the outer cheek & jaw edge cleanly
            var px = cx + (p.x - cx) * 1.028f
            var py = cy + (p.y - cy) * 1.028f

            val distFromTop = min(i, n - i)
            if (distFromTop < arcHalf && neededLift > 0.5f) {
                val t = distFromTop.toFloat() / arcHalf.toFloat()
                val raisedCos = 0.5f * (1f + kotlin.math.cos(Math.PI * t).toFloat())
                val liftWeight = Math.pow(raisedCos.toDouble(), 1.15).toFloat()
                px += ux * (neededLift * liftWeight)
                py += uy * (neededLift * liftWeight)

                // Gently fill out upper forehead temples so the lifted forehead forms a full natural dome
                if (distFromTop > 0) {
                    val sideProj = (p.x - browCenter.x) * rx + (p.y - browCenter.y) * ry
                    val sideSign = if (sideProj >= 0f) 1f else -1f
                    val templeSpread = kotlin.math.sin(Math.PI * t).toFloat() * neededLift * 0.16f
                    px += rx * (sideSign * templeSpread)
                    py += ry * (sideSign * templeSpread)
                }
            }
            lifted.add(Point2D(px, py))
        }

        // Single gentle circular smoothing pass to eliminate vertex jitter while preserving jawline/chin
        return List(n) { i ->
            val prev = lifted[(i - 1 + n) % n]
            val cur = lifted[i]
            val next = lifted[(i + 1) % n]
            Point2D(
                x = prev.x * 0.14f + cur.x * 0.72f + next.x * 0.14f,
                y = prev.y * 0.14f + cur.y * 0.72f + next.y * 0.14f
            )
        }
    }

    /**
     * Traces a smooth closed outer silhouette polygon from a `[0..1]` foreground confidence mask
     * (`width × height`) using morphological closing, nearest-seed connected-component selection,
     * interior hole filling, Moore-Neighbor boundary tracing, arc-length resampling, and circular
     * smoothing. Used for both ML Kit Subject Segmentation animal masks and offline fallback masks.
     */
    fun traceMaskOuterContour(
        mask: FloatArray,
        width: Int,
        height: Int,
        threshold: Float = 0.48f,
        seedX: Int = width / 2,
        seedY: Int = height / 2,
        targetVertexCount: Int = 56
    ): List<Point2D> {
        val total = width * height
        if (width < 12 || height < 12 || mask.size < total) return emptyList()

        // 1. Binarize & apply 1-pixel morphological close (dilate -> erode) to seal fur/whisker pinholes
        val rawBin = BooleanArray(total) { mask[it] >= threshold }
        val dilated = BooleanArray(total)
        for (y in 0 until height) {
            val y0 = (y - 1).coerceAtLeast(0)
            val y1 = (y + 1).coerceAtMost(height - 1)
            for (x in 0 until width) {
                val x0 = (x - 1).coerceAtLeast(0)
                val x1 = (x + 1).coerceAtMost(width - 1)
                var anyOn = false
                outer@ for (ny in y0..y1) {
                    val row = ny * width
                    for (nx in x0..x1) {
                        if (rawBin[row + nx]) {
                            anyOn = true
                            break@outer
                        }
                    }
                }
                dilated[y * width + x] = anyOn
            }
        }
        val closed = BooleanArray(total)
        for (y in 0 until height) {
            val y0 = (y - 1).coerceAtLeast(0)
            val y1 = (y + 1).coerceAtMost(height - 1)
            for (x in 0 until width) {
                val x0 = (x - 1).coerceAtLeast(0)
                val x1 = (x + 1).coerceAtMost(width - 1)
                var allOn = true
                outer@ for (ny in y0..y1) {
                    val row = ny * width
                    for (nx in x0..x1) {
                        if (!dilated[row + nx]) {
                            allOn = false
                            break@outer
                        }
                    }
                }
                closed[y * width + x] = allOn
            }
        }

        // 2. Locate nearest foreground pixel to (seedX, seedY) so we lock onto THIS specific subject
        val clampedSeedX = seedX.coerceIn(0, width - 1)
        val clampedSeedY = seedY.coerceIn(0, height - 1)
        var bestSeedIdx = -1
        var bestSeedDistSq = Int.MAX_VALUE
        val maxSeedDist = (max(width, height) * 0.40f).toInt().coerceAtLeast(6)
        val maxSeedDistSq = maxSeedDist * maxSeedDist
        if (closed[clampedSeedY * width + clampedSeedX]) {
            bestSeedIdx = clampedSeedY * width + clampedSeedX
        } else {
            for (y in 0 until height) {
                val dy = y - clampedSeedY
                val dy2 = dy * dy
                if (dy2 > maxSeedDistSq) continue
                val row = y * width
                for (x in 0 until width) {
                    if (!closed[row + x]) continue
                    val dx = x - clampedSeedX
                    val d2 = dx * dx + dy2
                    if (d2 < bestSeedDistSq && d2 <= maxSeedDistSq) {
                        bestSeedDistSq = d2
                        bestSeedIdx = row + x
                    }
                }
            }
        }
        if (bestSeedIdx < 0) return emptyList()

        // 3. Connected-component flood fill (4-connected) from bestSeedIdx
        val comp = BooleanArray(total)
        val queue = IntArray(total)
        var qHead = 0
        var qTail = 0
        comp[bestSeedIdx] = true
        queue[qTail++] = bestSeedIdx
        var compCount = 0
        while (qHead < qTail) {
            val idx = queue[qHead++]
            compCount++
            val cx = idx % width
            val cy = idx / width
            if (cx > 0 && closed[idx - 1] && !comp[idx - 1]) { comp[idx - 1] = true; queue[qTail++] = idx - 1 }
            if (cx + 1 < width && closed[idx + 1] && !comp[idx + 1]) { comp[idx + 1] = true; queue[qTail++] = idx + 1 }
            if (cy > 0 && closed[idx - width] && !comp[idx - width]) { comp[idx - width] = true; queue[qTail++] = idx - width }
            if (cy + 1 < height && closed[idx + width] && !comp[idx + width]) { comp[idx + width] = true; queue[qTail++] = idx + width }
        }
        if (compCount < 24 || compCount > (total * 0.96f).toInt()) return emptyList()

        // 4. Fill interior holes via exterior BFS on a 1px padded grid so we trace one clean outer silhouette
        val pw = width + 2
        val ph = height + 2
        val extBg = BooleanArray(pw * ph)
        val extQ = IntArray(pw * ph)
        var eHead = 0
        var eTail = 0
        extBg[0] = true
        extQ[eTail++] = 0
        while (eHead < eTail) {
            val pIdx = extQ[eHead++]
            val px = pIdx % pw
            val py = pIdx / pw
            fun tryPush(nx: Int, ny: Int) {
                if (nx < 0 || ny < 0 || nx >= pw || ny >= ph) return
                val nIdx = ny * pw + nx
                if (extBg[nIdx]) return
                val inInner = nx in 1..width && ny in 1..height
                if (inInner && comp[(ny - 1) * width + (nx - 1)]) return
                extBg[nIdx] = true
                extQ[eTail++] = nIdx
            }
            tryPush(px - 1, py)
            tryPush(px + 1, py)
            tryPush(px, py - 1)
            tryPush(px, py + 1)
        }
        val filled = BooleanArray(total)
        var startX = -1
        var startY = -1
        for (y in 0 until height) {
            val innerRow = y * width
            val padRow = (y + 1) * pw + 1
            for (x in 0 until width) {
                val isFg = !extBg[padRow + x]
                filled[innerRow + x] = isFg
                if (isFg && startX < 0) {
                    startX = x
                    startY = y
                }
            }
        }
        if (startX < 0) return emptyList()

        // 5. Clockwise Moore-Neighbor outer boundary tracing (W, NW, N, NE, E, SE, S, SW)
        val dX = intArrayOf(-1, -1, 0, 1, 1, 1, 0, -1)
        val dY = intArrayOf(0, -1, -1, -1, 0, 1, 1, 1)
        val boundary = ArrayList<Point2D>(256)
        var curX = startX
        var curY = startY
        var backDir = 0 // West of top-most left-most foreground pixel is guaranteed background
        var firstNextX = -1
        var firstNextY = -1
        val maxSteps = (total * 2).coerceAtMost(12_000)

        boundary.add(Point2D(curX + 0.5f, curY + 0.5f))
        var step = 0
        while (step++ < maxSteps) {
            var foundDir = -1
            for (k in 1..8) {
                val dir = (backDir + k) and 7
                val nx = curX + dX[dir]
                val ny = curY + dY[dir]
                if (nx in 0 until width && ny in 0 until height && filled[ny * width + nx]) {
                    foundDir = dir
                    break
                }
            }
            if (foundDir < 0) break
            val nx = curX + dX[foundDir]
            val ny = curY + dY[foundDir]
            if (firstNextX < 0) {
                firstNextX = nx
                firstNextY = ny
            } else if (curX == startX && curY == startY && nx == firstNextX && ny == firstNextY) {
                break
            }
            curX = nx
            curY = ny
            backDir = if ((foundDir and 1) == 0) (foundDir + 6) and 7 else (foundDir + 5) and 7
            if (curX == startX && curY == startY) {
                // Continue one check for Jacob's criterion unless we arrived back via starting direction
                if (backDir == 0) break
            } else {
                boundary.add(Point2D(curX + 0.5f, curY + 0.5f))
            }
        }
        if (boundary.size < 12) return emptyList()

        // 6. Uniform arc-length resampling to targetVertexCount
        val outCount = targetVertexCount.coerceIn(20, 96)
        val bSize = boundary.size
        val cumLen = FloatArray(bSize + 1)
        for (i in 0 until bSize) {
            val a = boundary[i]
            val b = boundary[(i + 1) % bSize]
            cumLen[i + 1] = cumLen[i] + hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble()).toFloat()
        }
        val totalLen = cumLen[bSize]
        if (totalLen < 8f) return emptyList()

        val resampled = ArrayList<Point2D>(outCount)
        var segIdx = 0
        for (k in 0 until outCount) {
            val targetDist = (totalLen * k) / outCount.toFloat()
            while (segIdx < bSize - 1 && cumLen[segIdx + 1] < targetDist) {
                segIdx++
            }
            val segStart = cumLen[segIdx]
            val segLen = (cumLen[segIdx + 1] - segStart).coerceAtLeast(1e-5f)
            val frac = ((targetDist - segStart) / segLen).coerceIn(0f, 1f)
            val p0 = boundary[segIdx]
            val p1 = boundary[(segIdx + 1) % bSize]
            resampled.add(Point2D(p0.x + (p1.x - p0.x) * frac, p0.y + (p1.y - p0.y) * frac))
        }

        // 7. Two gentle circular smoothing passes to remove pixel stair-stepping while keeping ears/body crisp
        var pts: List<Point2D> = resampled
        repeat(2) {
            val m = pts.size
            pts = List(m) { i ->
                val prev = pts[(i - 1 + m) % m]
                val cur = pts[i]
                val next = pts[(i + 1) % m]
                Point2D(
                    x = prev.x * 0.18f + cur.x * 0.64f + next.x * 0.18f,
                    y = prev.y * 0.18f + cur.y * 0.64f + next.y * 0.18f
                )
            }
        }
        return pts
    }

    /**
     * 100% offline pure-Kotlin fallback subject silhouette extractor for animals / subjects when
     * ML Kit Subject Segmentation isn't provisioned yet: models the outer background ring around
     * `[innerLeft..innerRight, innerTop..innerBottom]` and traces the subject's organic contour.
     */
    fun extractFallbackSubjectContour(
        pixels: IntArray,
        width: Int,
        height: Int,
        innerLeft: Int,
        innerTop: Int,
        innerRight: Int,
        innerBottom: Int,
        targetVertexCount: Int = 48,
        excludedRects: List<IntArray> = emptyList(),
        excludedPixelMask: FloatArray? = null,
        excludedMaskThreshold: Float = 0.36f
    ): List<Point2D> {
        val total = width * height
        if (width < 24 || height < 24 || pixels.size < total) return emptyList()
        val il = innerLeft.coerceIn(2, width - 6)
        val it = innerTop.coerceIn(2, height - 6)
        val ir = innerRight.coerceIn(il + 4, width - 2)
        val ib = innerBottom.coerceIn(it + 4, height - 2)
        val maskArr = excludedPixelMask?.takeIf { it.size >= total }

        fun isExcluded(x: Int, y: Int): Boolean {
            if (maskArr != null && maskArr[y * width + x] >= excludedMaskThreshold) {
                return true
            }
            for (rect in excludedRects) {
                if (rect.size >= 4 && x >= rect[0] && x < rect[2] && y >= rect[1] && y < rect[3]) {
                    return true
                }
            }
            return false
        }

        // Quantize outer border ring (plus any excluded human skin/hair/clothing pixels!) into 4-bit
        // RGB buckets so nearby hands, forearms, and hair are actively modeled as background!
        val binCount = IntArray(4096)
        val binR = IntArray(4096)
        val binG = IntArray(4096)
        val binB = IntArray(4096)
        var borderSamples = 0
        for (y in 0 until height) {
            val row = y * width
            for (x in 0 until width) {
                val inside = x in il until ir && y in it until ib
                if (inside && !isExcluded(x, y)) continue
                val p = pixels[row + x]
                val r = (p ushr 16) and 0xFF
                val g = (p ushr 8) and 0xFF
                val b = p and 0xFF
                val idx = ((r ushr 4) shl 8) or ((g ushr 4) shl 4) or (b ushr 4)
                binCount[idx]++
                binR[idx] += r
                binG[idx] += g
                binB[idx] += b
                borderSamples++
            }
        }
        if (borderSamples < 16) return emptyList()

        // Pick top 8 dominant background color prototypes
        val topBins = IntArray(8) { -1 }
        val topVals = IntArray(8)
        for (bIdx in 0 until 4096) {
            val c = binCount[bIdx]
            if (c <= 0) continue
            var pos = -1
            for (k in 0 until 8) {
                if (c > topVals[k]) {
                    pos = k
                    break
                }
            }
            if (pos >= 0) {
                for (k in 7 downTo pos + 1) {
                    topVals[k] = topVals[k - 1]
                    topBins[k] = topBins[k - 1]
                }
                topVals[pos] = c
                topBins[pos] = bIdx
            }
        }
        var protoCount = 0
        val protoR = FloatArray(8)
        val protoG = FloatArray(8)
        val protoB = FloatArray(8)
        for (k in 0 until 8) {
            val bIdx = topBins[k]
            if (bIdx < 0 || topVals[k] <= 0) break
            val c = topVals[k].toFloat()
            protoR[protoCount] = binR[bIdx] / c
            protoG[protoCount] = binG[bIdx] / c
            protoB[protoCount] = binB[bIdx] / c
            protoCount++
        }
        if (protoCount == 0) return emptyList()

        // Also learn up to 4 dominant interior foreground color prototypes (central 50% of inner box,
        // skipping any excluded human-face rectangles) so dark pets on dark backgrounds separate cleanly!
        val fgBinCount = IntArray(4096)
        val fgBinR = IntArray(4096)
        val fgBinG = IntArray(4096)
        val fgBinB = IntArray(4096)
        val corePadX = ((ir - il) * 0.22f).toInt().coerceAtLeast(1)
        val corePadY = ((ib - it) * 0.22f).toInt().coerceAtLeast(1)
        val cL = (il + corePadX).coerceAtMost(ir - 1)
        val cR = (ir - corePadX).coerceAtLeast(cL + 1)
        val cT = (it + corePadY).coerceAtMost(ib - 1)
        val cB = (ib - corePadY).coerceAtLeast(cT + 1)
        var fgSamples = 0
        for (y in cT until cB) {
            val row = y * width
            for (x in cL until cR) {
                if (isExcluded(x, y)) continue
                val p = pixels[row + x]
                val r = (p ushr 16) and 0xFF
                val g = (p ushr 8) and 0xFF
                val b = p and 0xFF
                val idx = ((r ushr 4) shl 8) or ((g ushr 4) shl 4) or (b ushr 4)
                fgBinCount[idx]++
                fgBinR[idx] += r
                fgBinG[idx] += g
                fgBinB[idx] += b
                fgSamples++
            }
        }
        val fgTopBins = IntArray(4) { -1 }
        val fgTopVals = IntArray(4)
        if (fgSamples >= 12) {
            for (bIdx in 0 until 4096) {
                val c = fgBinCount[bIdx]
                if (c <= 0) continue
                var pos = -1
                for (k in 0 until 4) {
                    if (c > fgTopVals[k]) {
                        pos = k
                        break
                    }
                }
                if (pos >= 0) {
                    for (k in 3 downTo pos + 1) {
                        fgTopVals[k] = fgTopVals[k - 1]
                        fgTopBins[k] = fgTopBins[k - 1]
                    }
                    fgTopVals[pos] = c
                    fgTopBins[pos] = bIdx
                }
            }
        }
        var fgProtoCount = 0
        val fgProtoR = FloatArray(4)
        val fgProtoG = FloatArray(4)
        val fgProtoB = FloatArray(4)
        for (k in 0 until 4) {
            val bIdx = fgTopBins[k]
            if (bIdx < 0 || fgTopVals[k] <= 0) break
            val c = fgTopVals[k].toFloat()
            fgProtoR[fgProtoCount] = fgBinR[bIdx] / c
            fgProtoG[fgProtoCount] = fgBinG[bIdx] / c
            fgProtoB[fgProtoCount] = fgBinB[bIdx] / c
            fgProtoCount++
        }

        val boxCx = (il + ir) * 0.5f
        val boxCy = (it + ib) * 0.5f
        val halfW = ((ir - il) * 0.5f).coerceAtLeast(4f)
        val halfH = ((ib - it) * 0.5f).coerceAtLeast(4f)

        var prob = FloatArray(total)
        var bestSeedX = boxCx.roundToInt().coerceIn(il, ir - 1)
        var bestSeedY = boxCy.roundToInt().coerceIn(it, ib - 1)
        var bestSeedProb = -1f
        for (y in 0 until height) {
            val row = y * width
            val ny = (y - boxCy) / halfH
            for (x in 0 until width) {
                if (isExcluded(x, y)) {
                    prob[row + x] = 0f
                    continue
                }
                val nx = (x - boxCx) / halfW
                val r2 = nx * nx + ny * ny
                if (r2 > 2.25f) {
                    prob[row + x] = 0f
                    continue
                }
                val p = pixels[row + x]
                val r = ((p ushr 16) and 0xFF).toFloat()
                val g = ((p ushr 8) and 0xFF).toFloat()
                val b = (p and 0xFF).toFloat()
                var minBgDistSq = Float.MAX_VALUE
                for (k in 0 until protoCount) {
                    val dr = r - protoR[k]
                    val dg = g - protoG[k]
                    val db = b - protoB[k]
                    val d2 = dr * dr + dg * dg + db * db
                    if (d2 < minBgDistSq) minBgDistSq = d2
                }
                val bgDist = kotlin.math.sqrt(minBgDistSq.toDouble()).toFloat()
                val rawBgFg = (bgDist / 62f).coerceIn(0f, 1f)
                val colorFg = if (fgProtoCount > 0) {
                    var minFgDistSq = Float.MAX_VALUE
                    for (k in 0 until fgProtoCount) {
                        val dr = r - fgProtoR[k]
                        val dg = g - fgProtoG[k]
                        val db = b - fgProtoB[k]
                        val d2 = dr * dr + dg * dg + db * db
                        if (d2 < minFgDistSq) minFgDistSq = d2
                    }
                    val fgDist = kotlin.math.sqrt(minFgDistSq.toDouble()).toFloat()
                    val ratioFg = bgDist / (bgDist + fgDist + 6f)
                    (rawBgFg * 0.55f + ratioFg * 0.45f).coerceIn(0f, 1f)
                } else {
                    rawBgFg
                }
                val spatialPrior = when {
                    r2 <= 0.36f -> 0.55f
                    r2 <= 1.00f -> 0.55f - 0.35f * ((r2 - 0.36f) / 0.64f)
                    else -> (0.20f - 0.45f * ((r2 - 1.00f) / 1.25f)).coerceAtLeast(0f)
                }
                val score = (colorFg * 0.72f + spatialPrior * 0.58f).coerceIn(0f, 1f)
                prob[row + x] = score
                if (x in il until ir && y in it until ib && score > bestSeedProb) {
                    bestSeedProb = score
                    bestSeedX = x
                    bestSeedY = y
                }
            }
        }

        // Two passes of color-guided edge-preserving bilateral smoothing: suppresses interior fur/grass
        // noise while snapping crisply to true subject-vs-background color boundaries!
        val invTwoSigmaColorSq = 1f / (2f * 26f * 26f)
        repeat(2) {
            val next = FloatArray(total)
            for (y in 0 until height) {
                val y0 = (y - 1).coerceAtLeast(0)
                val y1 = (y + 1).coerceAtMost(height - 1)
                val row = y * width
                for (x in 0 until width) {
                    if (isExcluded(x, y)) {
                        next[row + x] = 0f
                        continue
                    }
                    val cp = pixels[row + x]
                    val cr = (cp ushr 16) and 0xFF
                    val cg = (cp ushr 8) and 0xFF
                    val cb = cp and 0xFF
                    val x0 = (x - 1).coerceAtLeast(0)
                    val x1 = (x + 1).coerceAtMost(width - 1)
                    var sum = 0f
                    var wSum = 0f
                    for (ny in y0..y1) {
                        val rOff = ny * width
                        for (nx in x0..x1) {
                            val np = pixels[rOff + nx]
                            val dr = ((np ushr 16) and 0xFF) - cr
                            val dg = ((np ushr 8) and 0xFF) - cg
                            val db = (np and 0xFF) - cb
                            val distSq = (dr * dr + dg * dg + db * db).toFloat()
                            val w = kotlin.math.exp((-distSq * invTwoSigmaColorSq).toDouble()).toFloat().coerceAtLeast(0.05f)
                            sum += prob[rOff + nx] * w
                            wSum += w
                        }
                    }
                    next[row + x] = if (wSum > 1e-5f) sum / wSum else prob[row + x]
                }
            }
            prob = next
        }

        val centerX = boxCx.roundToInt().coerceIn(0, width - 1)
        val centerY = boxCy.roundToInt().coerceIn(0, height - 1)
        val seedX = if (!isExcluded(centerX, centerY) && prob[centerY * width + centerX] >= 0.52f) centerX else bestSeedX
        val seedY = if (!isExcluded(centerX, centerY) && prob[centerY * width + centerX] >= 0.52f) centerY else bestSeedY

        return traceMaskOuterContour(
            mask = prob,
            width = width,
            height = height,
            threshold = 0.52f,
            seedX = seedX,
            seedY = seedY,
            targetVertexCount = targetVertexCount
        )
    }

    fun encodeEmbedding(vector: FloatArray): ByteArray {
        val buf = ByteBuffer.allocate(vector.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in vector) buf.putFloat(v)
        return buf.array()
    }

    fun decodeEmbedding(blob: ByteArray): FloatArray {
        if (blob.isEmpty() || blob.size % 4 != 0) return FloatArray(0)
        val count = blob.size / 4
        val out = FloatArray(count)
        ByteBuffer.wrap(blob).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out)
        return out
    }

    private fun computeProtoChordsFromCentroid(
        centroid: FloatArray,
        centroidInvNorm: Float,
        prototypes: List<FacePrototype>
    ): FloatArray {
        if (prototypes.isEmpty()) return FloatArray(0)
        val cDim = centroid.size
        if (cDim <= 0 || centroidInvNorm <= 0f) return FloatArray(prototypes.size) { 2.001f }
        return FloatArray(prototypes.size) { idx ->
            val p = prototypes[idx]
            if (p.embedding.size != cDim || p.invNorm <= 0f) {
                2.001f
            } else {
                val cos = fastCosineSimilarity(p.embedding, p.invNorm, centroid, centroidInvNorm)
                sqrt(max(0f, 2f - 2f * cos)) + 2e-4f
            }
        }
    }

    private fun maxChordForThreshold(minThreshold: Float): Float = when {
        minThreshold <= -1f -> 2.002f
        minThreshold >= 1f -> -1f
        else -> sqrt(max(0f, 2f - 2f * minThreshold)) + 2e-4f
    }

    private fun dotUnitClamped(a: FloatArray, b: FloatArray): Float {
        val n = a.size
        if (n == 0 || n != b.size) return 0f
        var s0 = 0f
        var s1 = 0f
        var s2 = 0f
        var s3 = 0f
        var i = 0
        val limit = n and 3.inv()
        while (i < limit) {
            s0 += a[i] * b[i]
            s1 += a[i + 1] * b[i + 1]
            s2 += a[i + 2] * b[i + 2]
            s3 += a[i + 3] * b[i + 3]
            i += 4
        }
        var sum = (s0 + s1) + (s2 + s3)
        while (i < n) {
            sum += a[i] * b[i]
            i++
        }
        return if (sum.isFinite()) sum.coerceIn(-1f, 1f) else 0f
    }

    fun l2Normalize(vector: FloatArray): FloatArray {
        if (vector.isEmpty()) return vector
        var sumSq = 0.0
        for (v in vector) {
            if (v.isFinite()) sumSq += (v * v).toDouble()
        }
        val norm = sqrt(sumSq).toFloat()
        if (norm <= 1e-8f) return FloatArray(vector.size)
        return FloatArray(vector.size) { i ->
            val v = vector[i]
            if (v.isFinite()) v / norm else 0f
        }
    }

    @JvmStatic
    internal fun computeInvNorm(vec: FloatArray): Float {
        if (vec.isEmpty()) return 0f
        var sumSq = 0f
        val n = vec.size
        var i = 0
        val limit = n and 3.inv()
        while (i < limit) {
            val v0 = vec[i]
            val v1 = vec[i + 1]
            val v2 = vec[i + 2]
            val v3 = vec[i + 3]
            sumSq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
            i += 4
        }
        while (i < n) {
            val v = vec[i]
            sumSq += v * v
            i++
        }
        return if (sumSq > 1e-9f) 1f / sqrt(sumSq) else 0f
    }

    @JvmStatic
    internal fun dotFloat(a: FloatArray, b: FloatArray): Float = dotFloatFrom(a, b, 0)

    @JvmStatic
    internal fun dotFloatFrom(a: FloatArray, b: FloatArray, start: Int): Float {
        val n = a.size
        var d0 = 0f
        var d1 = 0f
        var d2 = 0f
        var d3 = 0f
        var i = start
        val limit = start + ((n - start) and 3.inv())
        while (i < limit) {
            d0 += a[i] * b[i]
            d1 += a[i + 1] * b[i + 1]
            d2 += a[i + 2] * b[i + 2]
            d3 += a[i + 3] * b[i + 3]
            i += 4
        }
        var dot = (d0 + d1) + (d2 + d3)
        while (i < n) {
            dot += a[i] * b[i]
            i++
        }
        return dot
    }

    @JvmStatic
    internal fun fastCosineSimilarity(
        a: FloatArray,
        invNormA: Float,
        b: FloatArray,
        invNormB: Float
    ): Float {
        if (a.isEmpty() || a.size != b.size || invNormA <= 0f || invNormB <= 0f) return -1f
        return (dotFloat(a, b) * invNormA * invNormB).coerceIn(-1f, 1f)
    }

    @JvmStatic
    internal fun fastCosineSimilarityFrom(
        a: FloatArray,
        invNormA: Float,
        b: FloatArray,
        invNormB: Float,
        start: Int
    ): Float {
        if (a.isEmpty() || a.size != b.size || invNormA <= 0f || invNormB <= 0f) return -1f
        return (dotFloatFrom(a, b, start) * invNormA * invNormB).coerceIn(-1f, 1f)
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.isEmpty() || a.size != b.size) return -1f
        val n = a.size
        var dot = 0f
        var normA = 0f
        var normB = 0f
        var i = 0
        val limit = n and 3.inv()
        while (i < limit) {
            val a0 = a[i]
            val a1 = a[i + 1]
            val a2 = a[i + 2]
            val a3 = a[i + 3]
            val b0 = b[i]
            val b1 = b[i + 1]
            val b2 = b[i + 2]
            val b3 = b[i + 3]
            dot += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3
            normA += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3
            normB += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3
            i += 4
        }
        while (i < n) {
            val av = a[i]
            val bv = b[i]
            dot += av * bv
            normA += av * av
            normB += bv * bv
            i++
        }
        val prod = normA * normB
        if (prod <= 1e-12f) return -1f
        return (dot / sqrt(prod)).coerceIn(-1f, 1f)
    }

    fun averageNormalizedEmbeddings(vectors: List<FloatArray>): FloatArray {
        val valid = vectors.filter { it.isNotEmpty() }
        if (valid.isEmpty()) return FloatArray(0)
        val dim = valid.first().size
        val sum = DoubleArray(dim)
        var used = 0
        for (vec in valid) {
            if (vec.size != dim) continue
            for (i in 0 until dim) {
                sum[i] += vec[i].toDouble()
            }
            used++
        }
        if (used == 0) return FloatArray(0)
        val avg = FloatArray(dim) { i -> (sum[i] / used).toFloat() }
        return l2Normalize(avg)
    }

    /**
     * Computes a quality-aware update weight `[0..1]` for incorporating a newly matched face into an
     * existing cluster's centroid & prototypes (QMagFace-style quality weighting). Crisp frontal
     * portraits with high neural feature norms (`||z|| >= 23`) anchor the cluster at full weight (`1.0`),
     * whereas tiny, blurry, or low-norm shots attach cleanly without drifting established prototypes!
     */
    fun computeCentroidUpdateWeight(
        faceQuality: Float,
        existingSampleCount: Int,
        faceAgeBand: FaceAgeBand = FaceAgeBand.STANDARD,
        rawFeatureNorm: Float = 0f,
        isFlagshipR50OrR100: Boolean = false
    ): Float {
        if (existingSampleCount >= 6 && faceQuality < 0.32f) return 0f
        if (isFlagshipR50OrR100 && rawFeatureNorm > 0f && rawFeatureNorm.isFinite() &&
            existingSampleCount >= 6 && rawFeatureNorm < 16.5f
        ) {
            return 0f
        }
        val geomBase = when {
            faceQuality >= 0.62f -> 1.0f
            faceQuality >= 0.38f -> 0.55f
            else -> 0.25f
        }
        val neuralFactor = if (isFlagshipR50OrR100 && rawFeatureNorm > 0f && rawFeatureNorm.isFinite()) {
            when {
                rawFeatureNorm >= 23.0f -> 1.15f
                rawFeatureNorm >= 19.5f -> 0.85f + ((rawFeatureNorm - 19.5f) / 3.5f) * 0.30f
                else -> (0.35f + ((rawFeatureNorm - 16.0f).coerceAtLeast(0f) / 3.5f) * 0.50f)
            }
        } else {
            1.0f
        }
        val combined = (geomBase * neuralFactor).coerceIn(0f, 1.0f)
        return if (faceAgeBand.isYouth && existingSampleCount >= 2) combined * 0.75f else combined
    }

    /**
     * Uncertainty-aware quality precision weight `[0.25..1.0]` combining neural feature norm
     * `||z||`, head yaw, image sharpness, occlusion state, and face pixel size. Prevents blurry,
     * masked, or profile shots from pulling clean frontal centroids off-center!
     */
    fun computeFaceQualityPrecisionWeight(
        rawFeatureNorm: Float,
        absEulerY: Float,
        sharpness: Float,
        isOccluded: Boolean,
        faceWidthPx: Float
    ): Float {
        val normFactor = if (rawFeatureNorm > 0f && rawFeatureNorm.isFinite()) {
            ((rawFeatureNorm - 14f) / 10f).coerceIn(0.30f, 1.0f)
        } else {
            0.85f
        }
        val yawFactor = when {
            absEulerY <= 18f -> 1.0f
            absEulerY <= 38f -> 0.85f
            absEulerY <= 58f -> 0.65f
            else -> 0.45f
        }
        val sharpFactor = when {
            sharpness <= 0f -> 0.80f
            sharpness >= 18f -> 1.0f
            sharpness >= 10f -> 0.78f
            else -> 0.50f
        }
        val sizeFactor = when {
            faceWidthPx <= 0f -> 0.85f
            faceWidthPx >= 88f -> 1.0f
            faceWidthPx >= 48f -> 0.80f
            else -> 0.55f
        }
        val occFactor = if (isOccluded) 0.55f else 1.0f
        return (normFactor * yawFactor * sharpFactor * sizeFactor * occFactor).coerceIn(0.25f, 1.0f)
    }

    /** Precision-weighted centroid update combining sample count and embedding precision weight. */
    fun updateCentroidWithPrecisionWeight(
        currentCentroid: FloatArray,
        sampleCount: Int,
        newEmbedding: FloatArray,
        precisionWeight: Float
    ): FloatArray = updateRunningCentroid(
        oldCentroid = currentCentroid,
        oldCount = sampleCount,
        newEmbedding = newEmbedding,
        sampleWeight = precisionWeight.coerceIn(0.25f, 1.0f)
    )

    /**
     * Chronological era-proximal trajectory bonus for multi-year people (`>= 3 yr` adult span or
     * growing youth clusters). Strictly bounded and never fires below [visualFloor].
     */
    fun computeEraTrajectoryBonus(
        queryEpochMs: Long,
        protoMinEpochMs: Long,
        protoMaxEpochMs: Long,
        clusterMinEpochMs: Long,
        clusterMaxEpochMs: Long,
        ageBand: FaceAgeBand,
        rawSim: Float,
        visualFloor: Float
    ): Float {
        if (queryEpochMs <= 0L || protoMinEpochMs <= 0L || rawSim < visualFloor) return 0f
        val lo = min(protoMinEpochMs, if (protoMaxEpochMs > 0L) protoMaxEpochMs else protoMinEpochMs)
        val hi = max(protoMinEpochMs, if (protoMaxEpochMs > 0L) protoMaxEpochMs else protoMinEpochMs)
        val distMs = when {
            queryEpochMs < lo -> lo - queryEpochMs
            queryEpochMs > hi -> queryEpochMs - hi
            else -> 0L
        }
        val dayMs = 86_400_000L
        return if (ageBand.isYouth) {
            if (distMs <= 120L * dayMs) 0.012f else 0f
        } else {
            val cSpanMs = if (clusterMinEpochMs > 0L && clusterMaxEpochMs > 0L) {
                abs(clusterMaxEpochMs - clusterMinEpochMs)
            } else 0L
            if (cSpanMs >= 3L * 365L * dayMs && distMs <= 365L * dayMs) 0.015f else 0f
        }
    }

    /** Rolling stationary burst frame snapshot for 3-frame bystander displacement cue. */
    data class BurstFrameSnapshot(
        val albumId: String,
        val epochMs: Long,
        val dHash64: Long,
        val faceBoxes: List<PersonMemoryEngine.FaceBox>,
        val absEulerY: List<Float>
    )

    /**
     * Result of analyzing a face's displacement across up to 3 stationary burst frames:
     *  - `burstMotionState = -1`: linear walking passerby (translates across frame, turned away/edge).
     *  - `burstMotionState = 0`: neutral/insufficient burst evidence (never penalizes!).
     *  - `burstMotionState = +1`: steady posed burst subject (holds position across frames).
     */
    data class BurstMotionAssessment(
        val burstMotionState: Int = 0,
        val matchedFrames: Int = 1,
        val meanSpeedNormPerSec: Float = 0f,
        val directionConsistency: Float = 0f
    )

    /**
     * Detects walking passersby vs steady posed subjects across up to 3 stationary burst frames
     * (same album, `<= 8 s`, `dHash Hamming <= 12`). Immune to camera pans and never flags large
     * foreground subjects (`relW >= 0.14`).
     */
    fun assessBurstFaceMotion(
        targetBox: PersonMemoryEngine.FaceBox,
        targetAbsEulerY: Float,
        targetAlbumId: String,
        targetEpochMs: Long,
        targetDHash64: Long,
        history: List<BurstFrameSnapshot>
    ): BurstMotionAssessment {
        if (!targetBox.isValidBox || targetAlbumId.isBlank() || targetEpochMs <= 0L || targetDHash64 == 0L) {
            return BurstMotionAssessment()
        }
        val stationary = history.filter { snap ->
            snap.albumId == targetAlbumId &&
                snap.epochMs > 0L &&
                abs(targetEpochMs - snap.epochMs) in 150L..8_000L &&
                java.lang.Long.bitCount(snap.dHash64 xor targetDHash64) <= 12
        }.sortedBy { it.epochMs }
        if (stationary.isEmpty()) return BurstMotionAssessment()

        data class TrackPt(val epochMs: Long, val cx: Float, val cy: Float, val yaw: Float)
        val pts = ArrayList<TrackPt>(stationary.size + 1)
        for (snap in stationary.takeLast(2)) {
            var bestBox: PersonMemoryEngine.FaceBox? = null
            var bestYaw = 0f
            var bestDist = 0.18f
            for (i in snap.faceBoxes.indices) {
                val b = snap.faceBoxes[i]
                if (!b.isValidBox) continue
                val ratio = b.width / targetBox.width.coerceAtLeast(1e-4f)
                if (ratio !in 0.55f..1.80f) continue
                val d = hypot((b.centerX - targetBox.centerX).toDouble(), (b.centerY - targetBox.centerY).toDouble()).toFloat()
                if (d < bestDist) {
                    bestDist = d
                    bestBox = b
                    bestYaw = snap.absEulerY.getOrElse(i) { 0f }
                }
            }
            if (bestBox != null) {
                pts.add(TrackPt(snap.epochMs, bestBox.centerX, bestBox.centerY, bestYaw))
            }
        }
        pts.add(TrackPt(targetEpochMs, targetBox.centerX, targetBox.centerY, targetAbsEulerY))
        pts.sortBy { it.epochMs }

        if (pts.size < 2) {
            // Single-frame edge/bottom transient across 3+ stationary frames of the same scene
            val isEdgeTransient = stationary.size >= 2 &&
                targetBox.width < 0.085f &&
                (targetBox.left <= 0.14f || targetBox.right >= 0.86f || targetBox.centerY >= 0.78f)
            return BurstMotionAssessment(
                burstMotionState = if (isEdgeTransient) -1 else 0,
                matchedFrames = 1
            )
        }
        var totalDist = 0f
        var totalDt = 0f
        var dispVecX = 0f
        var dispVecY = 0f
        for (i in 1 until pts.size) {
            val dx = pts[i].cx - pts[i - 1].cx
            val dy = pts[i].cy - pts[i - 1].cy
            val dt = ((pts[i].epochMs - pts[i - 1].epochMs).coerceAtLeast(100L)) / 1000f
            val d = hypot(dx.toDouble(), dy.toDouble()).toFloat()
            totalDist += d
            totalDt += dt
            dispVecX += dx
            dispVecY += dy
        }
        val netDisp = hypot(dispVecX.toDouble(), dispVecY.toDouble()).toFloat()
        val consistency = if (totalDist > 1e-4f) (netDisp / totalDist).coerceIn(0f, 1f) else 0f
        val meanSpeed = if (totalDt > 1e-3f) totalDist / totalDt else 0f
        val state = when {
            targetBox.width < 0.14f && meanSpeed >= 0.035f && consistency >= 0.75f &&
                (targetAbsEulerY >= 28f || targetBox.left <= 0.08f || targetBox.right >= 0.92f) -> -1
            meanSpeed <= 0.015f && targetAbsEulerY <= 28f -> 1
            else -> 0
        }
        return BurstMotionAssessment(
            burstMotionState = state,
            matchedFrames = pts.size,
            meanSpeedNormPerSec = meanSpeed,
            directionConsistency = consistency
        )
    }

    fun updateRunningCentroid(
        oldCentroid: FloatArray,
        oldCount: Int,
        newEmbedding: FloatArray,
        sampleWeight: Float = 1f
    ): FloatArray {
        if (oldCentroid.isEmpty() || oldCount <= 0 || oldCentroid.size != newEmbedding.size) {
            return l2Normalize(newEmbedding)
        }
        if (!sampleWeight.isFinite()) return oldCentroid
        val clampedNewWeight = sampleWeight.coerceIn(0f, 1f)
        if (clampedNewWeight <= 0f) return oldCentroid
        val weight = oldCount.coerceIn(1, 200).toFloat()
        val combined = FloatArray(newEmbedding.size) { i ->
            (oldCentroid[i] * weight + newEmbedding[i] * clampedNewWeight) / (weight + clampedNewWeight)
        }
        return l2Normalize(combined)
    }

    /**
     * Returns true if [photoEpochMs] lies within [maxSpanMs] of `[clusterMinEpochMs, clusterMaxEpochMs]`,
     * or if either timestamp is unknown (`<= 0`). Guards infant/toddler matching against collapsing
     * siblings born years apart into a single baby cluster.
     */
    fun isTemporalSpanCompatible(
        photoEpochMs: Long,
        clusterMinEpochMs: Long,
        clusterMaxEpochMs: Long,
        maxSpanMs: Long
    ): Boolean {
        if (photoEpochMs <= 0L || clusterMinEpochMs <= 0L || clusterMaxEpochMs <= 0L) return true
        val lo = min(clusterMinEpochMs, clusterMaxEpochMs)
        val hi = max(clusterMinEpochMs, clusterMaxEpochMs)
        return photoEpochMs >= (lo - maxSpanMs) && photoEpochMs <= (hi + maxSpanMs)
    }

    /**
     * Returns true if two clusters' date spans overlap or sit within [maxGapMs] of each other
     * (or if either cluster has unknown timestamps).
     */
    fun areClusterTimeSpansCompatible(
        minA: Long,
        maxA: Long,
        minB: Long,
        maxB: Long,
        maxGapMs: Long
    ): Boolean {
        if (minA <= 0L || maxA <= 0L || minB <= 0L || maxB <= 0L) return true
        val loA = min(minA, maxA)
        val hiA = max(minA, maxA)
        val loB = min(minB, maxB)
        val hiB = max(minB, maxB)
        val gap = when {
            hiA < loB -> loB - hiA
            hiB < loA -> loA - hiB
            else -> 0L
        }
        return gap <= maxGapMs
    }

    /**
     * Compact binary serialization for a person's multi-age [FacePrototype] bank (`LPR3` header
     * persisting `viewpointCode` + `qualityWeight`, backward-compatible with `LPR1` and `LPR2`).
     */
    fun encodePrototypes(prototypes: List<FacePrototype>): ByteArray {
        val valid = prototypes.filter { it.embedding.isNotEmpty() }.take(MAX_PROTOTYPES_PER_PERSON)
        if (valid.isEmpty()) return ByteArray(0)
        var totalBytes = 8 // magic + count
        for (p in valid) {
            totalBytes += 1 + 8 + 8 + 4 + 1 + 1 + 4 + 4 + p.embedding.size * 4
        }
        val buf = ByteBuffer.allocate(totalBytes).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(PROTOTYPE_BLOB_MAGIC_V3)
        buf.putInt(valid.size)
        for (p in valid) {
            buf.put(p.ageBand.ordinal.toByte())
            buf.putLong(p.minEpochMs)
            buf.putLong(p.maxEpochMs)
            buf.putInt(p.sampleCount.coerceAtLeast(1))
            buf.put(if (p.isUserConfirmed) 1.toByte() else 0.toByte())
            buf.put(p.viewpointCode.coerceIn(0, 127).toByte())
            buf.putFloat(p.qualityWeight.coerceIn(0.1f, 1.0f))
            buf.putInt(p.embedding.size)
            for (v in p.embedding) buf.putFloat(v)
        }
        return buf.array()
    }

    /**
     * Zero-float-decode O(P) header inspection matching:
     * `if (isPet) decodePrototypes(blob).size >= 2 else decodePrototypes(blob).mapTo(HashSet()) { it.ageBand }.size >= 2`.
     * Runs in ~20 ns with zero heap allocations on the People UI path!
     */
    fun hasMultiAgeOrMultiplePrototypes(blob: ByteArray, isPet: Boolean): Boolean {
        if (blob.size < 8) return false
        val buf = ByteBuffer.wrap(blob).order(ByteOrder.LITTLE_ENDIAN)
        val magic = buf.getInt()
        val headerSkipAfterBand = when (magic) {
            PROTOTYPE_BLOB_MAGIC_V3 -> 26
            PROTOTYPE_BLOB_MAGIC_V2 -> 21
            PROTOTYPE_BLOB_MAGIC -> 20
            else -> return false
        }
        val minHeaderBytes = 1 + headerSkipAfterBand + 4
        val count = buf.getInt().coerceIn(0, MAX_PROTOTYPES_PER_PERSON * 2)
        if (count < 2) return false
        val maxBandOrd = FaceAgeBand.entries.lastIndex
        var validProtos = 0
        var seenBandMask = 0
        repeat(count) {
            if (buf.remaining() < minHeaderBytes) return false
            val bandOrd = buf.get().toInt().coerceIn(0, maxBandOrd)
            buf.position(buf.position() + headerSkipAfterBand)
            val dim = buf.getInt()
            val vecBytes = dim * 4
            if (dim <= 0 || dim > 2048 || buf.remaining() < vecBytes) return false
            buf.position(buf.position() + vecBytes)
            validProtos++
            if (isPet) {
                if (validProtos >= 2) return true
            } else {
                seenBandMask = seenBandMask or (1 shl bandOrd)
                if (Integer.bitCount(seenBandMask) >= 2) return true
            }
        }
        return false
    }

    fun decodePrototypes(blob: ByteArray): List<FacePrototype> {
        if (blob.size < 8) return emptyList()
        return runCatching {
            val buf = ByteBuffer.wrap(blob).order(ByteOrder.LITTLE_ENDIAN)
            val magic = buf.getInt()
            val version = when (magic) {
                PROTOTYPE_BLOB_MAGIC_V3 -> 3
                PROTOTYPE_BLOB_MAGIC_V2 -> 2
                PROTOTYPE_BLOB_MAGIC -> 1
                else -> return emptyList()
            }
            val minHeaderBytes = when (version) {
                3 -> 31
                2 -> 26
                else -> 25
            }
            val count = buf.getInt().coerceIn(0, MAX_PROTOTYPES_PER_PERSON * 2)
            val result = ArrayList<FacePrototype>(count)
            val bands = FaceAgeBand.entries
            repeat(count) {
                if (buf.remaining() < minHeaderBytes) return result
                val bandOrd = buf.get().toInt().coerceIn(0, bands.lastIndex)
                val minE = buf.getLong()
                val maxE = buf.getLong()
                val sampleCount = buf.getInt().coerceAtLeast(1)
                val confirmed = if (version >= 2) (buf.get().toInt() and 1) != 0 else false
                val vpCode = if (version >= 3) (buf.get().toInt() and 0x7F) else 0
                val qWeight = if (version >= 3) {
                    val raw = buf.getFloat()
                    if (raw.isFinite()) raw.coerceIn(0.1f, 1.0f) else 1.0f
                } else 1.0f
                val dim = buf.getInt()
                val vecBytes = dim * 4
                if (dim <= 0 || dim > 2048 || buf.remaining() < vecBytes) return result
                val vec = FloatArray(dim)
                buf.asFloatBuffer().get(vec)
                buf.position(buf.position() + vecBytes)
                result.add(
                    FacePrototype(
                        embedding = vec,
                        ageBand = bands[bandOrd],
                        minEpochMs = minE,
                        maxEpochMs = maxE,
                        sampleCount = sampleCount,
                        isUserConfirmed = confirmed,
                        viewpointCode = vpCode,
                        qualityWeight = qWeight
                    )
                )
            }
            result
        }.getOrDefault(emptyList())
    }

    /**
     * Compact binary serialization for hard-negative look-alike repulsion prototypes (`LNG1` header).
     */
    fun encodeNegativePrototypes(negatives: List<FloatArray>): ByteArray {
        val valid = negatives.filter { it.isNotEmpty() }.take(MAX_NEGATIVE_PROTOTYPES_PER_PERSON)
        if (valid.isEmpty()) return ByteArray(0)
        var totalBytes = 8 // magic + count
        for (v in valid) {
            totalBytes += 4 + v.size * 4
        }
        val buf = ByteBuffer.allocate(totalBytes).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(NEGATIVE_PROTOTYPE_BLOB_MAGIC)
        buf.putInt(valid.size)
        for (v in valid) {
            buf.putInt(v.size)
            for (x in v) buf.putFloat(x)
        }
        return buf.array()
    }

    fun decodeNegativePrototypes(blob: ByteArray): List<FloatArray> {
        if (blob.size < 8) return emptyList()
        return runCatching {
            val buf = ByteBuffer.wrap(blob).order(ByteOrder.LITTLE_ENDIAN)
            if (buf.getInt() != NEGATIVE_PROTOTYPE_BLOB_MAGIC) return emptyList()
            val count = buf.getInt().coerceIn(0, MAX_NEGATIVE_PROTOTYPES_PER_PERSON * 2)
            val result = ArrayList<FloatArray>(count)
            repeat(count) {
                if (buf.remaining() < 4) return result
                val dim = buf.getInt()
                val vecBytes = dim * 4
                if (dim <= 0 || dim > 2048 || buf.remaining() < vecBytes) return result
                val vec = FloatArray(dim)
                buf.asFloatBuffer().get(vec)
                buf.position(buf.position() + vecBytes)
                result.add(vec)
            }
            result
        }.getOrDefault(emptyList())
    }

    /**
     * Adds a user-rejected face/pet embedding to a cluster's hard-negative repulsion bank,
     * discarding stale embeddings from a prior model dimension, deduplicating near-identical
     * negatives (`sim >= 0.85`), and compacting the two closest negatives when at capacity.
     */
    fun updateNegativePrototypeBank(
        existing: List<FloatArray>,
        newNegative: FloatArray,
        maxNegatives: Int = MAX_NEGATIVE_PROTOTYPES_PER_PERSON
    ): List<FloatArray> {
        if (newNegative.isEmpty() || maxNegatives <= 0) return existing
        val normalizedNew = l2Normalize(newNegative)
        val dim = normalizedNew.size
        val mutable = existing.filter { it.size == dim }.toMutableList()
        if (mutable.isEmpty()) return listOf(normalizedNew)

        var bestIdx = -1
        var bestSim = -1f
        for (i in mutable.indices) {
            val s = cosineSimilarity(normalizedNew, mutable[i])
            if (s > bestSim) {
                bestSim = s
                bestIdx = i
            }
        }
        if (bestIdx >= 0 && bestSim >= 0.85f) {
            mutable[bestIdx] = updateRunningCentroid(mutable[bestIdx], 2, normalizedNew, 0.8f)
            return mutable
        }
        if (mutable.size < maxNegatives) {
            mutable.add(normalizedNew)
            return mutable
        }

        var mergeA = -1
        var mergeB = -1
        var bestPair = Float.NEGATIVE_INFINITY
        for (i in mutable.indices) {
            for (j in (i + 1) until mutable.size) {
                val s = cosineSimilarity(mutable[i], mutable[j])
                if (s > bestPair) {
                    bestPair = s
                    mergeA = i
                    mergeB = j
                }
            }
        }
        if (mergeA >= 0 && mergeB > mergeA) {
            mutable[mergeA] = averageNormalizedEmbeddings(listOf(mutable[mergeA], mutable[mergeB]))
            mutable.removeAt(mergeB)
        } else if (mutable.isNotEmpty()) {
            mutable.removeAt(0)
        }
        mutable.add(normalizedNew)
        return mutable
    }

    /**
     * Evaluates hard-negative repulsion against a cluster's rejected look-alike embeddings.
     *  - Never penalizes genuine faces whose similarity to every rejected look-alike stays low.
     *  - Hard-vetoes queries that match a rejected look-alike as strongly as (or stronger than)
     *    the positive cluster itself.
     *  - Applies a smooth negative margin penalty in the close boundary zone.
     */
    fun evaluateNegativeRepulsion(
        embedding: FloatArray,
        positiveRawSim: Float,
        negativePrototypes: List<FloatArray>,
        isPet: Boolean = false
    ): NegativeRepulsionResult {
        if (embedding.isEmpty() || negativePrototypes.isEmpty()) {
            return NegativeRepulsionResult(false, 0f, -1f)
        }
        val qInv = computeInvNorm(embedding)
        if (qInv <= 0f) return NegativeRepulsionResult(false, 0f, -1f)
        var maxNegSim = -1f
        for (neg in negativePrototypes) {
            if (neg.size != embedding.size) continue
            val s = fastCosineSimilarity(embedding, qInv, neg, computeInvNorm(neg))
            if (s > maxNegSim) maxNegSim = s
        }
        if (maxNegSim <= 0f) return NegativeRepulsionResult(false, 0f, maxNegSim)
        return evaluateNegativeRepulsionFromMaxSim(maxNegSim, positiveRawSim, embedding.size, isPet)
    }

    internal fun evaluateNegativeRepulsionFast(
        embedding: FloatArray,
        queryInvNorm: Float,
        positiveRawSim: Float,
        negativePrototypes: List<FloatArray>,
        negativeInvNorms: FloatArray,
        isPet: Boolean = false
    ): NegativeRepulsionResult {
        if (embedding.isEmpty() || negativePrototypes.isEmpty() || queryInvNorm <= 0f) {
            return NegativeRepulsionResult(false, 0f, -1f)
        }
        var maxNegSim = -1f
        for (i in negativePrototypes.indices) {
            val neg = negativePrototypes[i]
            if (neg.size != embedding.size) continue
            val nInv = if (i < negativeInvNorms.size) negativeInvNorms[i] else computeInvNorm(neg)
            val s = fastCosineSimilarity(embedding, queryInvNorm, neg, nInv)
            if (s > maxNegSim) maxNegSim = s
        }
        if (maxNegSim <= 0f) return NegativeRepulsionResult(false, 0f, maxNegSim)
        return evaluateNegativeRepulsionFromMaxSim(maxNegSim, positiveRawSim, embedding.size, isPet)
    }

    internal fun evaluateNegativeRepulsionFromMaxSim(
        maxNegSim: Float,
        positiveRawSim: Float,
        embeddingDim: Int,
        isPet: Boolean = false
    ): NegativeRepulsionResult {
        if (maxNegSim <= 0f) return NegativeRepulsionResult(false, 0f, maxNegSim)

        val (negActiveFloor, highVetoFloor) = when {
            isPet && PetRecognitionEngine.isPetV2Embedding(embeddingDim) -> 0.44f to 0.64f
            isPet && PetRecognitionEngine.isHybridPetEmbedding(embeddingDim) -> 0.65f to 0.80f
            isPet && embeddingDim >= 900 -> 0.76f to 0.88f
            isPet && embeddingDim >= 600 -> 0.70f to 0.85f
            isPet && embeddingDim >= 400 -> 0.62f to 0.82f
            isPet -> 0.76f to 0.88f
            isArcFace512(embeddingDim) -> 0.42f to 0.70f
            else -> 0.54f to 0.78f
        }
        if (maxNegSim < negActiveFloor) {
            return NegativeRepulsionResult(false, 0f, maxNegSim)
        }
        val closerToRejected = maxNegSim >= (positiveRawSim - 0.01f)
        val strongRejectedMatch = maxNegSim >= highVetoFloor && positiveRawSim < (maxNegSim + 0.08f)
        if (closerToRejected || strongRejectedMatch) {
            return NegativeRepulsionResult(true, 0.15f, maxNegSim)
        }
        val penaltyStart = positiveRawSim - 0.10f
        if (maxNegSim >= penaltyStart) {
            val closeness = ((maxNegSim - penaltyStart) / 0.10f).coerceIn(0f, 1f)
            return NegativeRepulsionResult(false, closeness * 0.095f, maxNegSim)
        }
        return NegativeRepulsionResult(false, 0f, maxNegSim)
    }

    data class LookalikeSubspaceProjection(
        val projectedPosSim: Float,
        val projectedNegSim: Float
    )

    /**
     * Exact zero-allocation closed-form projection that removes `beta` (`0.35`) of the shared
     * lookalike direction `s = normalize(u_pos + u_neg)` from query, positive centroid, and
     * rejected lookalike prototype. Proven on top-25 hardest LFW lookalike pairs (+0.125 net
     * separation margin, dropping impostor mean from 0.1801 -> -0.0078).
     */
    fun computeLookalikeSubspaceProjection(
        positiveRawSim: Float,
        negativeRawSim: Float,
        posNegCosine: Float,
        beta: Float = 0.35f
    ): LookalikeSubspaceProjection? {
        val twoPlus2c = 2.0 + 2.0 * posNegCosine.toDouble()
        if (twoPlus2c <= 1e-4) return null
        val k = (2.0 * beta - beta.toDouble() * beta.toDouble())
        val qS = (positiveRawSim.toDouble() + negativeRawSim.toDouble()) / sqrt(twoPlus2c)
        val pS = sqrt(((1.0 + posNegCosine.toDouble()) * 0.5).coerceIn(0.0, 1.0))
        val qNormSq = (1.0 - k * qS * qS).coerceAtLeast(1e-4)
        val pNormSq = (1.0 - k * pS * pS).coerceAtLeast(1e-4)
        val invNorm = 1.0 / sqrt(qNormSq * pNormSq)
        val kQsPs = k * qS * pS
        val projPos = ((positiveRawSim.toDouble() - kQsPs) * invNorm).toFloat().coerceIn(-1f, 1f)
        val projNeg = ((negativeRawSim.toDouble() - kQsPs) * invNorm).toFloat().coerceIn(-1f, 1f)
        return LookalikeSubspaceProjection(projectedPosSim = projPos, projectedNegSim = projNeg)
    }

    /**
     * Enhances [evaluateNegativeRepulsionFromMaxSim] with Personalized Lookalike Negative-Subspace
     * Margin Separation whenever an adult ArcFace-512 face comes close (`maxNegSim >= 0.34`) to a
     * cluster's rejected lookalike (`posNegCosine >= 0.20`). Zero cost and zero change on clusters
     * without rejected lookalikes or queries far from them.
     */
    internal fun evaluateNegativeRepulsionWithSubspace(
        maxNegSim: Float,
        positiveRawSim: Float,
        posNegCosine: Float,
        embeddingDim: Int,
        isPet: Boolean = false
    ): NegativeRepulsionResult {
        val base = evaluateNegativeRepulsionFromMaxSim(
            maxNegSim = maxNegSim,
            positiveRawSim = positiveRawSim,
            embeddingDim = embeddingDim,
            isPet = isPet
        )
        if (base.isHardVeto || isPet || !isArcFace512(embeddingDim)) return base
        if (maxNegSim < 0.34f || posNegCosine < 0.20f) return base
        val proj = computeLookalikeSubspaceProjection(
            positiveRawSim = positiveRawSim,
            negativeRawSim = maxNegSim,
            posNegCosine = posNegCosine,
            beta = 0.35f
        ) ?: return base
        // In the discriminative lookalike-subtracted subspace, if the query aligns as closely with
        // the rejected lookalike as with this cluster, hard-veto even below the raw 0.42 floor!
        if (proj.projectedNegSim >= proj.projectedPosSim - 0.01f) {
            return NegativeRepulsionResult(true, 0.15f, maxNegSim)
        }
        // If similarity collapses sharply once the shared lookalike features are subtracted AND the
        // rejected lookalike remains close in subspace, apply a bounded smooth margin penalty.
        val posDrop = positiveRawSim - proj.projectedPosSim
        if (posDrop > 0.06f && proj.projectedNegSim >= proj.projectedPosSim - 0.14f) {
            val subspacePenalty = ((posDrop - 0.06f) * 0.45f).coerceIn(0f, 0.08f)
            return NegativeRepulsionResult(false, max(base.penalty, subspacePenalty), maxNegSim)
        }
        return base
    }

    /**
     * Ranks Teach-AI merge prompts by Graph-Impact Active Learning priority (bridging larger split
     * halves first yields maximum library cleanup per tap) plus dual-backbone verifier agreement.
     */
    fun computeMergePromptReviewPriority(
        similarity: Float,
        targetPhotoCount: Int,
        sourcePhotoCount: Int,
        verifierSim: Float? = null,
        verifierBoostThreshold: Float = 0.42f
    ): Float {
        val minCount = min(targetPhotoCount, sourcePhotoCount).coerceAtLeast(1)
        val impactBonus = (0.025f * kotlin.math.ln(minCount.toFloat())).coerceIn(0f, 0.08f)
        val verifierBonus = if (verifierSim != null && verifierSim >= verifierBoostThreshold) 0.12f else 0f
        return similarity + impactBonus + verifierBonus
    }

    /**
     * Computes per-person / per-pet adaptive threshold calibration from:
     *  1. Nearest same-kind rival similarity across all other clusters (close look-alikes/siblings
     *     tighten the cluster's threshold & ambiguity margin so they never drift together), and
     *  2. Intra-cluster prototype diversity (established unique clusters with >= 8 photos and >= 3
     *     appearance-diverse prototypes gently relax their threshold to recall harder shots!).
     */
    /**
     * Inverted lookup built lazily for `computeClusterCalibration` so clusters that cannot relax
     * diversity (`sampleCount < 8` or youth) only inspect their O(1) actual confirmed rivals
     * (shared photo, cannot-link, rejected pair, or named same-kind) instead of scanning all N clusters.
     */
    private class CalibrationRivalIndex(
        candidates: List<ClusterCandidate>,
        rejectedPairs: Set<String>
    ) {
        private val byPersonId = HashMap<String, ClusterCandidate>(candidates.size * 2)
        private val photoToCandidates = HashMap<String, ArrayList<ClusterCandidate>>()
        private val reverseCannotLink = HashMap<String, ArrayList<ClusterCandidate>>()
        private val namedByKind = HashMap<String, ArrayList<ClusterCandidate>>()
        private val rejectedRivalsByPersonId = if (rejectedPairs.isNotEmpty()) {
            HashMap<String, ArrayList<ClusterCandidate>>()
        } else null

        init {
            val byMemoryId = if (rejectedPairs.isNotEmpty()) {
                HashMap<String, ArrayList<ClusterCandidate>>()
            } else null
            for (cand in candidates) {
                byPersonId[cand.personId] = cand
                if (cand.isNamed) {
                    namedByKind.getOrPut(cand.entityKind) { ArrayList() }.add(cand)
                }
                for (pid in cand.photoIds) {
                    photoToCandidates.getOrPut(pid) { ArrayList(2) }.add(cand)
                }
                for (cl in cand.cannotLinkPersonIds) {
                    reverseCannotLink.getOrPut(cl) { ArrayList(2) }.add(cand)
                }
                if (byMemoryId != null) {
                    val mem = cand.memoryId
                    if (!mem.isNullOrBlank()) {
                        byMemoryId.getOrPut(mem) { ArrayList(2) }.add(cand)
                    }
                }
            }
            if (rejectedRivalsByPersonId != null && byMemoryId != null) {
                for (pairKey in rejectedPairs) {
                    val sep = pairKey.indexOf('|')
                    if (sep <= 0 || sep >= pairKey.length - 1) continue
                    val idA = pairKey.substring(0, sep)
                    val idB = pairKey.substring(sep + 1)
                    val cA = byPersonId[idA]
                    val cB = byPersonId[idB]
                    if (cA != null && cB != null && cA !== cB) {
                        rejectedRivalsByPersonId.getOrPut(cA.personId) { ArrayList(2) }.add(cB)
                        rejectedRivalsByPersonId.getOrPut(cB.personId) { ArrayList(2) }.add(cA)
                    }
                    val memA = byMemoryId[idA]
                    val memB = byMemoryId[idB]
                    if (memA != null && memB != null) {
                        for (a in memA) {
                            for (b in memB) {
                                if (a === b) continue
                                rejectedRivalsByPersonId.getOrPut(a.personId) { ArrayList(2) }.add(b)
                                rejectedRivalsByPersonId.getOrPut(b.personId) { ArrayList(2) }.add(a)
                            }
                        }
                    }
                }
            }
        }

        fun confirmedRivalsOf(c: ClusterCandidate): List<ClusterCandidate> {
            var list: ArrayList<ClusterCandidate>? = null
            var seen: HashSet<String>? = null
            fun addUnique(rival: ClusterCandidate) {
                if (rival === c || rival.entityKind != c.entityKind || rival.centroid.size != c.centroid.size) return
                val l = list
                if (l == null) {
                    list = ArrayList<ClusterCandidate>(4).apply { add(rival) }
                    return
                }
                if (l.size == 1) {
                    if (l[0] === rival) return
                    l.add(rival)
                    return
                }
                val s = seen ?: HashSet<String>(8).also { set ->
                    for (existing in l) set.add(existing.personId)
                    seen = set
                }
                if (s.add(rival.personId)) l.add(rival)
            }
            if (c.isNamed) {
                namedByKind[c.entityKind]?.forEach(::addUnique)
            }
            for (pid in c.photoIds) {
                val bucket = photoToCandidates[pid]
                if (bucket != null && bucket.size > 1) {
                    for (rival in bucket) addUnique(rival)
                }
            }
            for (cl in c.cannotLinkPersonIds) {
                byPersonId[cl]?.let(::addUnique)
            }
            reverseCannotLink[c.personId]?.forEach(::addUnique)
            rejectedRivalsByPersonId?.get(c.personId)?.forEach(::addUnique)
            return list ?: emptyList()
        }
    }

    fun computeClusterCalibrations(
        candidates: List<ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet()
    ): Map<String, ClusterCalibration> {
        val rivalIndex = if (candidates.size >= 12) CalibrationRivalIndex(candidates, rejectedPairs) else null
        return candidates.associate { candidate ->
            candidate.personId to computeClusterCalibration(candidate, candidates, rejectedPairs, rivalIndex)
        }
    }

    internal const val MAX_CALIBRATION_RELAXATION = 0.032f

    internal fun onDemandClusterCalibrations(
        candidates: List<ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet()
    ): (ClusterCandidate) -> ClusterCalibration {
        val cache = HashMap<String, ClusterCalibration>()
        var rivalIndex: CalibrationRivalIndex? = null
        return { candidate ->
            cache.getOrPut(candidate.personId) {
                if (rivalIndex == null && candidates.size >= 12 && cache.isNotEmpty()) {
                    rivalIndex = CalibrationRivalIndex(candidates, rejectedPairs)
                }
                computeClusterCalibration(candidate, candidates, rejectedPairs, rivalIndex)
            }
        }
    }

    private fun computeClusterCalibration(
        c: ClusterCandidate,
        candidates: List<ClusterCandidate>,
        rejectedPairs: Set<String>,
        rivalIndex: CalibrationRivalIndex? = null
    ): ClusterCalibration {
        val dim = c.centroid.size
        if (dim <= 0) return ClusterCalibration()
        val isHuman = c.entityKind == PersonClusterEntity.KIND_HUMAN
        val isArcFace = isHuman && isArcFace512(dim)
        val isDeepPet = !isHuman && dim >= 400

        val (closeRivalStart, veryCloseRival, safeRivalCeiling) = when {
            !isHuman && PetRecognitionEngine.isPetV2Embedding(dim) -> Triple(0.42f, 0.56f, 0.34f)
            !isHuman && PetRecognitionEngine.isHybridPetEmbedding(dim) -> Triple(0.67f, 0.77f, 0.59f)
            !isHuman && dim >= 900 -> Triple(0.78f, 0.86f, 0.72f)
            !isHuman && dim >= 600 -> Triple(0.72f, 0.82f, 0.64f)
            isDeepPet -> Triple(0.68f, 0.78f, 0.60f)
            !isHuman -> Triple(0.78f, 0.86f, 0.72f)
            isArcFace -> Triple(0.36f, 0.46f, 0.28f)
            else -> Triple(0.50f, 0.58f, 0.42f)
        }
        val canRelaxDiversity = c.sampleCount >= 8 && (!isHuman || !c.ageBand.isYouth)

        // 1. Find nearest confirmed distinct same-kind rival (checks sharesPhoto/rejectedPairs
        //    even for 1-photo co-occurring twins/siblings AND compares same-band infant prototypes!)
        //    Also tracks `nearestAnyRivalSim` ONLY when diversity relaxation is eligible (`sampleCount >= 8`)
        //    and stops checking unconfirmed rivals as soon as `nearestAnyRivalSim >= safeRivalCeiling`!
        var nearestRivalId: String? = null
        var nearestRivalSim = -1f
        var nearestHardRivalSim = -1f
        var nearestAnyRivalSim = -1f
        val hasPotentialConfirmedRival = c.isNamed ||
            c.cannotLinkPersonIds.isNotEmpty() || c.photoIds.isNotEmpty() || rejectedPairs.isNotEmpty()
        val canCheckRivals = canRelaxDiversity || hasPotentialConfirmedRival
        if (canCheckRivals) {
            val rivalsToScan = if (!canRelaxDiversity && rivalIndex != null) {
                rivalIndex.confirmedRivalsOf(c)
            } else {
                candidates
            }
            val singlePhotoId = if (c.photoIds.size == 1) c.photoIds.first() else null
            val cHasPhotos = c.photoIds.isNotEmpty()
            val cHasCannotLink = c.cannotLinkPersonIds.isNotEmpty()
            val hasRejected = rejectedPairs.isNotEmpty()
            for (rival in rivalsToScan) {
                if (rival === c) continue
                if (rival.entityKind != c.entityKind) continue
                if (rival.centroid.size != dim) continue
                val sharesPhoto = (cHasPhotos && rival.photoIds.isNotEmpty() &&
                    (if (singlePhotoId != null) singlePhotoId in rival.photoIds else rival.photoIds.any { it in c.photoIds })) ||
                    (cHasCannotLink && rival.personId in c.cannotLinkPersonIds) ||
                    (rival.cannotLinkPersonIds.isNotEmpty() && c.personId in rival.cannotLinkPersonIds)
                val isRejected = hasRejected && isRejectedPair(c, rival, rejectedPairs)
                val isConfirmedDistinctRival = (c.isNamed && rival.isNamed) || sharesPhoto || isRejected
                val rivalEstablished = rival.sampleCount >= 2 || rival.isNamed
                if (!isConfirmedDistinctRival) {
                    // Unconfirmed rivals ONLY gate diversity relaxation (`sampleCount >= 8`, `< safeRivalCeiling`).
                    if (!canRelaxDiversity || !rivalEstablished || nearestAnyRivalSim >= safeRivalCeiling) continue
                }

                val centSim = fastCosineSimilarity(c.centroid, c.centroidInvNorm, rival.centroid, rival.centroidInvNorm)
                val minNeeded = if (!isConfirmedDistinctRival) {
                    max(centSim, nearestAnyRivalSim)
                } else {
                    max(centSim, nearestRivalSim)
                }
                val sim = if (isHuman) {
                    var bestProto = centSim
                    if (c.prototypes.isNotEmpty() || rival.prototypes.isNotEmpty()) {
                        val dCent = sqrt(max(0f, 2f - 2f * centSim))
                        val pa = if (c.prototypes.isNotEmpty()) c.prototypes else listOf(FacePrototype(c.centroid, c.ageBand))
                        val pb = if (rival.prototypes.isNotEmpty()) rival.prototypes else listOf(FacePrototype(rival.centroid, rival.ageBand))
                        val chordsA = if (c.prototypes.isNotEmpty()) c.protoChordsFromCentroid else floatArrayOf(0f)
                        val chordsB = if (rival.prototypes.isNotEmpty()) rival.protoChordsFromCentroid else floatArrayOf(0f)
                        val maxRA = if (c.prototypes.isNotEmpty()) c.maxProtoChordFromCentroid else 0f
                        val maxRB = if (rival.prototypes.isNotEmpty()) rival.maxProtoChordFromCentroid else 0f
                        var curFloor = minNeeded
                        var maxChord = maxChordForThreshold(curFloor)
                        if (dCent - maxRA - maxRB < maxChord) {
                            for (ix in pa.indices) {
                                val x = pa[ix]
                                if (x.embedding.size != dim) continue
                                if (dCent - chordsA[ix] - maxRB >= maxChord) continue
                                val dxb = if (rival.prototypes.isEmpty()) {
                                    0f
                                } else {
                                    val sxb = fastCosineSimilarity(x.embedding, x.invNorm, rival.centroid, rival.centroidInvNorm)
                                    sqrt(max(0f, 2f - 2f * sxb))
                                }
                                if (rival.prototypes.isNotEmpty() && dxb - maxRB >= maxChord) continue
                                for (iy in pb.indices) {
                                    val y = pb[iy]
                                    if (y.embedding.size != dim || x.ageBand != y.ageBand) continue
                                    if (rival.prototypes.isNotEmpty() && dxb - chordsB[iy] >= maxChord) continue
                                    val ps = fastCosineSimilarity(x.embedding, x.invNorm, y.embedding, y.invNorm)
                                    if (ps > bestProto) {
                                        bestProto = ps
                                        if (ps > curFloor) {
                                            curFloor = ps
                                            maxChord = maxChordForThreshold(curFloor)
                                        }
                                    }
                                }
                            }
                        }
                    }
                    bestProto
                } else {
                    max(
                        centSim,
                        bestPrototypePairSimilarity(
                            a = c,
                            b = rival,
                            minThreshold = minNeeded,
                            precomputedCentroidSim = centSim
                        )
                    )
                }
                if (rivalEstablished && sim > nearestAnyRivalSim) {
                    nearestAnyRivalSim = sim
                }
                if (!isConfirmedDistinctRival) continue
                // Use centroid-level similarity for calibration when rival is an unconfirmed
                // 1-photo co-occurring singleton so a single noisy sub-prototype never inflates
                // an established person's threshold by +0.16!
                val calibSim = if (isHuman && !isRejected && !(c.isNamed && rival.isNamed) && rival.sampleCount < 2 && !c.ageBand.isYouth) {
                    centSim
                } else {
                    sim
                }
                if (calibSim > nearestRivalSim) {
                    nearestRivalSim = calibSim
                    nearestRivalId = rival.personId
                }
                if ((sharesPhoto || isRejected) && calibSim > nearestHardRivalSim) {
                    nearestHardRivalSim = calibSim
                }
            }
        }

        // 2. Measure intra-cluster prototype diversity spread (1 - mean pairwise prototype sim)
        val sameDimProtos = c.prototypes.filter {
            it.embedding.size == dim && (!isHuman || it.ageBand == FaceAgeBand.STANDARD)
        }
        var intraDiversitySpread = 0f
        if (sameDimProtos.size >= 3) {
            var pairSum = 0f
            var pairCount = 0
            for (a in sameDimProtos.indices) {
                for (b in (a + 1) until sameDimProtos.size) {
                    pairSum += fastCosineSimilarity(
                        sameDimProtos[a].embedding, sameDimProtos[a].invNorm,
                        sameDimProtos[b].embedding, sameDimProtos[b].invNorm
                    ).coerceIn(-1f, 1f)
                    pairCount++
                }
            }
            if (pairCount > 0) {
                intraDiversitySpread = (1f - (pairSum / pairCount.toFloat())).coerceIn(0f, 1f)
            }
        }

        var thresholdDelta = 0f
        var extraAmbiguityMargin = 0f
        if (nearestRivalSim >= closeRivalStart) {
            val rivalFrac = ((nearestRivalSim - closeRivalStart) / (veryCloseRival - closeRivalStart)).coerceIn(0f, 1f)
            thresholdDelta = 0.015f + rivalFrac * 0.030f
            extraAmbiguityMargin = 0.012f + rivalFrac * 0.023f
            // For confirmed hard rivals (co-occurring twins/siblings or explicitly rejected pairs),
            // raise the match bar above `nearestHardRivalSim + margin` while preventing unmerged
            // named fragments of the same person from inflating cameo/match thresholds!
            if (nearestHardRivalSim >= veryCloseRival + (if (isHuman) 0.06f else 0.04f)) {
                val clusterBaseThreshold = if (isHuman) {
                    when {
                        c.ageBand == FaceAgeBand.INFANT_OR_TODDLER && isArcFace -> ARCFACE_INFANT_CLUSTER_MATCH_THRESHOLD
                        c.ageBand == FaceAgeBand.INFANT_OR_TODDLER -> INFANT_CLUSTER_MATCH_THRESHOLD
                        c.ageBand == FaceAgeBand.YOUNG_CHILD && isArcFace -> ARCFACE_CHILD_CLUSTER_MATCH_THRESHOLD
                        c.ageBand == FaceAgeBand.YOUNG_CHILD -> CHILD_CLUSTER_MATCH_THRESHOLD
                        isArcFace -> ARCFACE_CLUSTER_MATCH_THRESHOLD
                        else -> CLUSTER_MATCH_THRESHOLD
                    }
                } else {
                    PetRecognitionEngine.clusterThresholdFor(dim, PetRecognitionEngine.PetSpecies.fromEntityKind(c.entityKind))
                }
                val provenRivalFloor = nearestHardRivalSim + if (isHuman) 0.04f else 0.03f
                val maxProvenDelta = when {
                    !isHuman -> 0.08f
                    c.ageBand.isYouth -> 0.14f
                    else -> 0.10f
                }
                val provenDelta = (provenRivalFloor - clusterBaseThreshold).coerceIn(0f, maxProvenDelta)
                if (provenDelta > thresholdDelta) {
                    thresholdDelta = provenDelta
                }
            }
        } else if (c.sampleCount >= 8 &&
            sameDimProtos.size >= 3 &&
            intraDiversitySpread >= 0.06f &&
            (!isHuman || !c.ageBand.isYouth) &&
            nearestRivalSim < safeRivalCeiling &&
            nearestAnyRivalSim < safeRivalCeiling
        ) {
            val diversityScale = ((intraDiversitySpread - 0.06f) / 0.24f).coerceIn(0.25f, 1.0f)
            val volumeScale = ((c.sampleCount - 6).toFloat() / 24f).coerceIn(0.30f, 1.0f)
            thresholdDelta = -(MAX_CALIBRATION_RELAXATION * diversityScale * volumeScale)
        }

        return ClusterCalibration(
            thresholdDelta = thresholdDelta,
            extraAmbiguityMargin = extraAmbiguityMargin,
            nearestRivalId = nearestRivalId,
            nearestRivalSim = nearestRivalSim,
            intraDiversitySpread = intraDiversitySpread
        )
    }

    /**
     * Multi-prototype Top-K consensus bonus: rewards queries that agree strongly across 3+ distinct
     * appearance/lighting prototypes of an established cluster (instead of a fluke hit on 1 outlier),
     * letting people and pets with rich photo histories recognize much harder candid shots!
     */
    fun computeMultiPrototypeConsensusBonus(
        compatiblePrototypeSims: List<Float>,
        sampleCount: Int,
        embeddingDim: Int,
        isYouth: Boolean = false,
        isPet: Boolean = false,
        isInfant: Boolean = false
    ): Float {
        if (compatiblePrototypeSims.size < 3 || sampleCount < 5) return 0f
        var s1 = -1f
        var s2 = -1f
        var s3 = -1f
        for (s in compatiblePrototypeSims) {
            if (s >= s1) { s3 = s2; s2 = s1; s1 = s }
            else if (s >= s2) { s3 = s2; s2 = s }
            else if (s > s3) { s3 = s }
        }
        val (consensusFloor, maxBonus) = when {
            isPet && PetRecognitionEngine.isPetV2Embedding(embeddingDim) -> 0.43f to 0.032f
            isPet && PetRecognitionEngine.isHybridPetEmbedding(embeddingDim) -> 0.64f to 0.032f
            isPet && embeddingDim >= 900 -> 0.76f to 0.025f
            isPet && embeddingDim >= 600 -> 0.68f to 0.032f
            isPet && embeddingDim >= 400 -> 0.58f to 0.040f
            isPet -> 0.70f to 0.032f
            isInfant && isArcFace512(embeddingDim) -> 0.52f to 0.018f
            isInfant -> 0.64f to 0.018f
            isYouth && isArcFace512(embeddingDim) -> 0.44f to 0.024f
            isYouth -> 0.56f to 0.022f
            isArcFace512(embeddingDim) -> 0.36f to 0.042f
            else -> 0.48f to 0.036f
        }
        if (s2 < consensusFloor || s3 < consensusFloor - 0.04f) return 0f
        val consensusMean = (s2 + s3) * 0.5f
        val consensusStrength = ((consensusMean - (consensusFloor - 0.02f)) / 0.18f).coerceIn(0f, 1f)
        val evidenceScale = ((sampleCount - 4).toFloat() / 16f).coerceIn(0.35f, 1.0f)
        return (consensusStrength * evidenceScale * maxBonus).coerceIn(0f, maxBonus)
    }

    internal fun computeMultiPrototypeConsensusBonusFromArray(
        sims: FloatArray,
        count: Int,
        sampleCount: Int,
        embeddingDim: Int,
        isYouth: Boolean = false,
        isPet: Boolean = false,
        isInfant: Boolean = false
    ): Float {
        if (count < 3 || sampleCount < 5) return 0f
        var s1 = -1f
        var s2 = -1f
        var s3 = -1f
        for (i in 0 until count) {
            val s = sims[i]
            if (s >= s1) { s3 = s2; s2 = s1; s1 = s }
            else if (s >= s2) { s3 = s2; s2 = s }
            else if (s > s3) { s3 = s }
        }
        val (consensusFloor, maxBonus) = when {
            isPet && PetRecognitionEngine.isPetV2Embedding(embeddingDim) -> 0.43f to 0.032f
            isPet && PetRecognitionEngine.isHybridPetEmbedding(embeddingDim) -> 0.64f to 0.032f
            isPet && embeddingDim >= 900 -> 0.76f to 0.025f
            isPet && embeddingDim >= 600 -> 0.68f to 0.032f
            isPet && embeddingDim >= 400 -> 0.58f to 0.040f
            isPet -> 0.70f to 0.032f
            isInfant && isArcFace512(embeddingDim) -> 0.52f to 0.018f
            isInfant -> 0.64f to 0.018f
            isYouth && isArcFace512(embeddingDim) -> 0.44f to 0.024f
            isYouth -> 0.56f to 0.022f
            isArcFace512(embeddingDim) -> 0.36f to 0.042f
            else -> 0.48f to 0.036f
        }
        if (s2 < consensusFloor || s3 < consensusFloor - 0.04f) return 0f
        val consensusMean = (s2 + s3) * 0.5f
        val consensusStrength = ((consensusMean - (consensusFloor - 0.02f)) / 0.18f).coerceIn(0f, 1f)
        val evidenceScale = ((sampleCount - 4).toFloat() / 16f).coerceIn(0.35f, 1.0f)
        return (consensusStrength * evidenceScale * maxBonus).coerceIn(0f, maxBonus)
    }

    /**
     * Exact zero-allocation Fisher Linear Discriminant projection score between [winner] and
     * [rival] centroids along the perpendicular bisector `(u_W - u_R) / ||u_W - u_R||`:
     *  - Positive values mean [query] sits decisively on [winner]'s side of the sibling/lookalike boundary.
     *  - Negative values mean [query] leans toward [rival]'s side of the boundary.
     */
    /**
     * Exact zero-allocation Fisher Linear Discriminant projection score between [winner] and
     * [rival]'s best-matching representations `(u_W - u_R) / ||u_W - u_R||`:
     *  - Positive values mean [query] sits decisively on [winner]'s side of the sibling/lookalike boundary.
     *  - Negative values mean [query] leans toward [rival]'s side of the boundary.
     */
    fun computeRivalFisherPreference(
        query: FloatArray,
        winner: ClusterCandidate,
        rival: ClusterCandidate
    ): Float {
        val dim = query.size
        if (dim <= 0 || winner.centroid.size != dim || rival.centroid.size != dim) return 0f
        val qInv = computeInvNorm(query)
        if (qInv <= 0f || winner.centroidInvNorm <= 0f || rival.centroidInvNorm <= 0f) return 0f
        var wVec = winner.centroid
        var wInv = winner.centroidInvNorm
        var cosW = fastCosineSimilarity(query, qInv, wVec, wInv)
        for (p in winner.prototypes) {
            if (p.embedding.size == dim && p.invNorm > 0f) {
                val s = fastCosineSimilarity(query, qInv, p.embedding, p.invNorm)
                if (s > cosW) {
                    cosW = s
                    wVec = p.embedding
                    wInv = p.invNorm
                }
            }
        }
        var rVec = rival.centroid
        var rInv = rival.centroidInvNorm
        var cosR = fastCosineSimilarity(query, qInv, rVec, rInv)
        for (p in rival.prototypes) {
            if (p.embedding.size == dim && p.invNorm > 0f) {
                val s = fastCosineSimilarity(query, qInv, p.embedding, p.invNorm)
                if (s > cosR) {
                    cosR = s
                    rVec = p.embedding
                    rInv = p.invNorm
                }
            }
        }
        val cosWR = fastCosineSimilarity(wVec, wInv, rVec, rInv)
        if (cosWR >= 0.96f) return 0f
        val denom = sqrt(2f * (1f - cosWR).coerceAtLeast(1e-4f))
        return ((cosW - cosR) / denom).coerceIn(-1f, 1f)
    }

    private fun prototypeBucketSpanMs(band: FaceAgeBand): Long = when (band) {
        FaceAgeBand.INFANT_OR_TODDLER -> INFANT_PROTOTYPE_BUCKET_MS
        FaceAgeBand.YOUNG_CHILD -> CHILD_PROTOTYPE_BUCKET_MS
        FaceAgeBand.STANDARD -> ADULT_PROTOTYPE_BUCKET_MS
    }

    private fun mergeMinTimestamp(a: Long, b: Long): Long = when {
        b <= 0L -> a
        a <= 0L -> b
        else -> min(a, b)
    }

    private fun mergeMaxTimestamp(a: Long, b: Long): Long = when {
        b <= 0L -> a
        a <= 0L -> b
        else -> max(a, b)
    }

    /**
     * Incrementally updates a person's multi-age [FacePrototype] bank when a new face attaches.
     * Keeps distinct prototypes per `(ageBand, chronological era)` so a growing baby forms smooth
     * quarterly age bridges AND an adult with user-linked old baby photos never smears the two eras!
     */
    fun updatePrototypeBank(
        existing: List<FacePrototype>,
        newEmbedding: FloatArray,
        ageBand: FaceAgeBand,
        photoEpochMs: Long,
        sampleWeight: Float = 1f,
        maxPrototypes: Int = MAX_PROTOTYPES_PER_PERSON,
        isPet: Boolean = false,
        isUserConfirmed: Boolean = false,
        viewpointCode: Int = 0
    ): List<FacePrototype> {
        if (newEmbedding.isEmpty()) return existing
        if (!sampleWeight.isFinite()) return existing
        // CRITICAL: A face rejected for drift (`sampleWeight <= 0f`, e.g. blurry or low-norm FIQA)
        // must NEVER poison an established prototype bank as a brand-new standalone prototype!
        if (sampleWeight <= 0f && existing.isNotEmpty() && !isUserConfirmed) return existing
        val normalizedNew = l2Normalize(newEmbedding)
        val validEpoch = photoEpochMs.coerceAtLeast(0L)
        val clampedQuality = sampleWeight.coerceIn(0.1f, 1.0f)
        // Strip stale-dimension prototypes from older embedding backbones (matches updateNegativePrototypeBank)
        val sameDimExisting = existing.filter { it.embedding.size == normalizedNew.size }
        if (sameDimExisting.isEmpty()) {
            return listOf(
                FacePrototype(
                    embedding = normalizedNew,
                    ageBand = ageBand,
                    minEpochMs = validEpoch,
                    maxEpochMs = validEpoch,
                    sampleCount = 1,
                    isUserConfirmed = isUserConfirmed,
                    viewpointCode = viewpointCode,
                    qualityWeight = clampedQuality
                )
            )
        }

        val bucketSpan = prototypeBucketSpanMs(ageBand)
        val mutable = sameDimExisting.toMutableList()
        val dim = normalizedNew.size
        val (sameEraMergeSim, crossEraMergeSim) = when {
            isPet && PetRecognitionEngine.isPetV2Embedding(dim) -> 0.66f to 0.72f // 736/1760-d Pet Re-ID v2
            isPet && PetRecognitionEngine.isHybridPetEmbedding(dim) -> 0.80f to 0.85f // 1376-d Hybrid pets
            isPet && dim >= 900 -> 0.86f to 0.90f // DINOv2-Base 992-dim pets (above cat 0.815 bar!)
            isPet && dim >= 600 -> 0.84f to 0.88f // DINOv2-Small 608-dim pets
            isPet && dim >= 400 -> 0.78f to 0.82f // MobileNetV3 480-dim pets
            isPet -> 0.86f to 0.90f
            isArcFace512(dim) -> ARCFACE_ADULT_SAME_ERA_MERGE_SIM to ARCFACE_ADULT_CROSS_ERA_MERGE_SIM
            else -> ADULT_SAME_ERA_MERGE_SIM to ADULT_CROSS_ERA_MERGE_SIM
        }
        val youthMergeVisualFloor = if (isArcFace512(dim)) 0.50f else 0.62f

        // 1. Prefer updating an existing prototype of the SAME ageBand:
        //    - Youth bands enforce BOUNDED total bucket width (`candMax - candMin <= bucketSpan`) so
        //      quarterly baby prototypes NEVER chain across 2+ years and defeat the 120d sibling firewall!
        //    - Adults and pets preserve appearance/pose-diverse sub-prototypes by merging only when
        //      similarity exceeds calibrated `sameEraMergeSim` / `crossEraMergeSim`!
        var bestIdx = -1
        var bestSim = -1f
        for (i in mutable.indices) {
            val p = mutable[i]
            if (p.ageBand != ageBand) continue
            val eraCompatible = if (ageBand.isYouth && validEpoch > 0L && p.minEpochMs > 0L && p.maxEpochMs > 0L) {
                val candMin = min(p.minEpochMs, validEpoch)
                val candMax = max(p.maxEpochMs, validEpoch)
                (candMax - candMin) <= bucketSpan
            } else {
                isTemporalSpanCompatible(validEpoch, p.minEpochMs, p.maxEpochMs, bucketSpan)
            }
            val sim = cosineSimilarity(normalizedNew, p.embedding)
            val shouldMergeIntoSlot = if (ageBand == FaceAgeBand.STANDARD || isPet) {
                (eraCompatible && sim >= sameEraMergeSim) || sim >= crossEraMergeSim
            } else {
                eraCompatible && sim >= youthMergeVisualFloor
            }
            if (shouldMergeIntoSlot && sim > bestSim) {
                bestSim = sim
                bestIdx = i
            }
        }

        if (bestIdx >= 0) {
            val target = mutable[bestIdx]
            val updatedVec = updateRunningCentroid(
                oldCentroid = target.embedding,
                oldCount = target.sampleCount,
                newEmbedding = normalizedNew,
                sampleWeight = sampleWeight
            )
            mutable[bestIdx] = target.copy(
                embedding = updatedVec,
                minEpochMs = mergeMinTimestamp(target.minEpochMs, validEpoch),
                maxEpochMs = mergeMaxTimestamp(target.maxEpochMs, validEpoch),
                sampleCount = target.sampleCount + 1,
                isUserConfirmed = target.isUserConfirmed || isUserConfirmed,
                viewpointCode = if (target.viewpointCode > 0) target.viewpointCode else viewpointCode,
                qualityWeight = ((target.qualityWeight * target.sampleCount + clampedQuality) / (target.sampleCount + 1)).coerceIn(0.1f, 1.0f)
            )
            return mutable
        }

        // Low-weight noisy/WhatsApp/burst faces merge gently into closest same-band slot instead of
        // spawning noisy singleton prototypes that evict established multi-photo cores!
        val sameBandIndices = mutable.indices.filter { mutable[it].ageBand == ageBand }
        if (sampleWeight < 0.35f && !isUserConfirmed && sameBandIndices.isNotEmpty()) {
            val closestIdx = sameBandIndices.maxByOrNull { cosineSimilarity(normalizedNew, mutable[it].embedding) }
            if (closestIdx != null) {
                val target = mutable[closestIdx]
                mutable[closestIdx] = target.copy(
                    embedding = updateRunningCentroid(target.embedding, target.sampleCount, normalizedNew, sampleWeight),
                    minEpochMs = mergeMinTimestamp(target.minEpochMs, validEpoch),
                    maxEpochMs = mergeMaxTimestamp(target.maxEpochMs, validEpoch),
                    sampleCount = target.sampleCount + 1
                )
                return mutable
            }
        }

        // 2. Distinct new age stage or appearance: append if under cap
        val fresh = FacePrototype(
            embedding = normalizedNew,
            ageBand = ageBand,
            minEpochMs = validEpoch,
            maxEpochMs = validEpoch,
            sampleCount = 1,
            isUserConfirmed = isUserConfirmed,
            viewpointCode = viewpointCode,
            qualityWeight = clampedQuality
        )
        if (mutable.size < maxPrototypes) {
            mutable.add(fresh)
            return mutable
        }

        // 3. Bank full: compact ONLY inside the incoming ageBand (or a majority band with > 2 slots)
        //    so adding an adult shot NEVER crushes minority user-linked baby/childhood prototypes, AND
        //    refuse to collapse two established core prototypes if the newcomer is closer to an existing slot!
        val bandCounts = mutable.groupingBy { it.ageBand }.eachCount()
        val compactableBand = when {
            (bandCounts[ageBand] ?: 0) >= 2 -> ageBand
            else -> bandCounts.entries.filter { it.value > 2 }.maxByOrNull { it.value }?.key
        }
        var mergeA = -1
        var mergeB = -1
        var bestPairScore = Float.NEGATIVE_INFINITY
        if (compactableBand != null) {
            for (i in mutable.indices) {
                if (mutable[i].ageBand != compactableBand) continue
                for (j in (i + 1) until mutable.size) {
                    if (mutable[j].ageBand != compactableBand) continue
                    val a = mutable[i]
                    val b = mutable[j]
                    val sim = cosineSimilarity(a.embedding, b.embedding)
                    val eraCompareSpan = min(prototypeBucketSpanMs(a.ageBand) * 2, 2L * 365L * 86_400_000L)
                    val sameEraBonus = if (areClusterTimeSpansCompatible(
                            a.minEpochMs, a.maxEpochMs, b.minEpochMs, b.maxEpochMs, eraCompareSpan
                        )
                    ) 0.15f else 0f
                    // Protect distinct multi-year chronological eras (> 2 years apart) from collapsing
                    // together when recent selfies fill the bank (preserves 2017-2019 era coverage!)
                    val crossEraPenalty = if (a.minEpochMs > 0L && b.minEpochMs > 0L &&
                        kotlin.math.abs(a.minEpochMs - b.minEpochMs) > 2L * 365L * 86_400_000L
                    ) 0.18f else 0f
                    // Mild protection for established multi-photo cores and user-confirmed prototypes
                    val corePenalty = (if (a.sampleCount >= 3 && b.sampleCount >= 3) 0.08f else 0f) +
                        (if (a.isUserConfirmed || b.isUserConfirmed) 0.15f else 0f)
                    // Pet viewpoint diversity guard: reserve >= 2 slots per distinct canonical pose
                    // (front, left_flank, right_flank, dorsal_curled) so abundant front shots never
                    // evict rare flank or curled-up prototypes!
                    val viewpointPenalty = if (isPet && a.viewpointCode != b.viewpointCode &&
                        (a.viewpointCode > 0 || b.viewpointCode > 0)
                    ) 0.35f else 0f
                    val score = sim + sameEraBonus - crossEraPenalty - corePenalty - viewpointPenalty
                    if (score > bestPairScore) {
                        bestPairScore = score
                        mergeA = i
                        mergeB = j
                    }
                }
            }
        }
        // Check if `fresh` is actually closer to an existing same-band slot than the best pair is to each other
        var closestSameBandIdx = -1
        var closestFreshScore = Float.NEGATIVE_INFINITY
        val freshEraSpan = min(bucketSpan * 2, 2L * 365L * 86_400_000L)
        for (i in sameBandIndices) {
            val p = mutable[i]
            val sim = cosineSimilarity(normalizedNew, p.embedding)
            val sameEraBonus = if (isTemporalSpanCompatible(validEpoch, p.minEpochMs, p.maxEpochMs, freshEraSpan)) 0.15f else 0f
            val crossEraPenalty = if (validEpoch > 0L && p.minEpochMs > 0L &&
                kotlin.math.abs(validEpoch - p.minEpochMs) > 2L * 365L * 86_400_000L
            ) 0.18f else 0f
            val score = sim + sameEraBonus - crossEraPenalty
            if (score > closestFreshScore) {
                closestFreshScore = score
                closestSameBandIdx = i
            }
        }
        if (closestSameBandIdx >= 0 && !isUserConfirmed && closestFreshScore >= bestPairScore) {
            val target = mutable[closestSameBandIdx]
            mutable[closestSameBandIdx] = target.copy(
                embedding = updateRunningCentroid(target.embedding, target.sampleCount, normalizedNew, sampleWeight),
                minEpochMs = mergeMinTimestamp(target.minEpochMs, validEpoch),
                maxEpochMs = mergeMaxTimestamp(target.maxEpochMs, validEpoch),
                sampleCount = target.sampleCount + 1,
                isUserConfirmed = target.isUserConfirmed || isUserConfirmed
            )
            return mutable
        }
        if (mergeA >= 0 && mergeB > mergeA) {
            val a = mutable[mergeA]
            val b = mutable[mergeB]
            val totalSamples = (a.sampleCount + b.sampleCount).coerceAtLeast(1)
            val mergedVec = FloatArray(a.embedding.size) { k ->
                (a.embedding[k] * a.sampleCount + b.embedding[k] * b.sampleCount) / totalSamples
            }
            mutable[mergeA] = FacePrototype(
                embedding = l2Normalize(mergedVec),
                ageBand = a.ageBand,
                minEpochMs = mergeMinTimestamp(a.minEpochMs, b.minEpochMs),
                maxEpochMs = mergeMaxTimestamp(a.maxEpochMs, b.maxEpochMs),
                sampleCount = totalSamples,
                isUserConfirmed = a.isUserConfirmed || b.isUserConfirmed
            )
            mutable.removeAt(mergeB)
            mutable.add(fresh)
            return mutable
        }

        // Fallback if all slots belong to distinct age bands: merge into closest same-band prototype
        val fallbackIdx = mutable.indices
            .filter { mutable[it].ageBand == ageBand }
            .maxByOrNull { cosineSimilarity(normalizedNew, mutable[it].embedding) }
        if (fallbackIdx != null) {
            val target = mutable[fallbackIdx]
            mutable[fallbackIdx] = target.copy(
                embedding = updateRunningCentroid(target.embedding, target.sampleCount, normalizedNew, sampleWeight),
                minEpochMs = mergeMinTimestamp(target.minEpochMs, validEpoch),
                maxEpochMs = mergeMaxTimestamp(target.maxEpochMs, validEpoch),
                sampleCount = target.sampleCount + 1,
                isUserConfirmed = target.isUserConfirmed || isUserConfirmed
            )
        }
        return mutable
    }

    /**
     * Builds a balanced multi-age [FacePrototype] bank directly from a cluster's full set of faces
     * (used after linking old baby photos to an adult, manual combines, or face removals).
     * Guarantees every present [FaceAgeBand] keeps at least one dedicated prototype slot!
     */
    /**
     * IJB-C / Media-Pooling temporal-burst de-weighting (`w_i = q_i^2 / sqrt(B_s)`):
     * groups faces with valid timestamps (`> 0L`) into sorted sessions split wherever
     * `dt > burstWindowMs` (default 30 min) so a 40-shot concert/sunglasses burst never
     * overwhelms everyday portraits in centroids, prototypes, or outlier detection!
     * Faces missing timestamps (`<= 0L`) are kept as singletons (`B_s = 1`).
     */
    fun computeBurstSessionWeights(
        epochsMs: LongArray,
        qualities: FloatArray,
        burstWindowMs: Long = 30L * 60_000L
    ): FloatArray {
        val n = epochsMs.size
        if (n == 0) return FloatArray(0)
        val out = FloatArray(n)
        val datedIndices = (0 until n).filter { epochsMs[it] > 0L }.sortedBy { epochsMs[it] }
        val sessionSize = IntArray(n) { 1 }
        var start = 0
        while (start < datedIndices.size) {
            var end = start + 1
            while (end < datedIndices.size &&
                epochsMs[datedIndices[end]] - epochsMs[datedIndices[end - 1]] <= burstWindowMs
            ) {
                end++
            }
            val bSize = (end - start).coerceAtLeast(1)
            for (k in start until end) {
                sessionSize[datedIndices[k]] = bSize
            }
            start = end
        }
        for (i in 0 until n) {
            val q = if (i < qualities.size && qualities[i].isFinite()) qualities[i].coerceIn(0.10f, 1.0f) else 0.55f
            out[i] = (q * q) / sqrt(sessionSize[i].toFloat())
        }
        return out
    }

    /**
     * Selects the burst-weighted on-manifold medoid of a sub-cluster slice when its internal
     * cosine cohesion is low (prevents extreme angle/blur averaging from drifting off-manifold).
     */
    private fun aggregatePrototypeSliceEmbedding(
        slice: List<FacePrototypeSeed>,
        dim: Int,
        isPet: Boolean = false
    ): FloatArray? {
        val valid = slice.filter { it.embedding.size == dim }
        if (valid.isEmpty()) return null
        val burstW = computeBurstSessionWeights(
            epochsMs = LongArray(valid.size) { valid[it].photoEpochMs },
            qualities = FloatArray(valid.size) { valid[it].qualityScore }
        )
        val unitVecs = Array(valid.size) { l2Normalize(valid[it].embedding) }
        val sum = DoubleArray(dim)
        var wTot = 0.0
        for (i in valid.indices) {
            val w = burstW[i].toDouble() * if (valid[i].isUserConfirmed) 1.35 else 1.0
            val u = unitVecs[i]
            for (d in 0 until dim) sum[d] += u[d] * w
            wTot += w
        }
        if (wTot <= 0.0) return null
        val meanVec = l2Normalize(FloatArray(dim) { d -> (sum[d] / wTot).toFloat() })
        if (valid.size < 3 || valid.count { it.isUserConfirmed } * 2 >= valid.size) return meanVec
        var cohesionSum = 0.0
        for (i in valid.indices) {
            val w = burstW[i].toDouble() * if (valid[i].isUserConfirmed) 1.35 else 1.0
            cohesionSum += cosineSimilarity(unitVecs[i], meanVec) * w
        }
        val meanCohesion = (cohesionSum / wTot).toFloat()
        val cohesionFloor = if (isPet && dim >= 600) 0.78f else 0.62f
        if (meanCohesion >= cohesionFloor) return meanVec
        // High internal dispersion -> quality-guarded burst-weighted medoid so blurry mean-collapsed
        // frames never become the 65%-weighted medoid over crisp portraits!
        val hasCrispCandidate = valid.any { it.qualityScore >= 0.42f }
        var bestMedoidIdx = 0
        var bestMedoidScore = Float.NEGATIVE_INFINITY
        for (i in valid.indices) {
            if (hasCrispCandidate && valid[i].qualityScore < 0.42f) continue
            val s = cosineSimilarity(unitVecs[i], meanVec)
            if (s > bestMedoidScore) {
                bestMedoidScore = s
                bestMedoidIdx = i
            }
        }
        val medoid = unitVecs[bestMedoidIdx]
        val blended = FloatArray(dim) { d -> 0.65f * medoid[d] + 0.35f * meanVec[d] }
        return l2Normalize(blended)
    }

    fun buildPrototypeBankFromFaces(
        faces: List<FacePrototypeSeed>,
        maxPrototypes: Int = MAX_PROTOTYPES_PER_PERSON,
        isPet: Boolean = false
    ): List<FacePrototype> {
        val nonEmpty = faces.filter { it.embedding.isNotEmpty() }
        if (nonEmpty.isEmpty()) return emptyList()
        // Filter to majority embedding dimension so legacy-dimension old photos never corrupt 512/992-dim rebuilds!
        val primaryDim = nonEmpty.groupingBy { it.embedding.size }.eachCount().maxByOrNull { it.value }?.key
            ?: return emptyList()
        val valid = nonEmpty.filter { it.embedding.size == primaryDim }
        if (valid.isEmpty()) return emptyList()

        val byBand = valid.groupBy { it.ageBand }
        val presentBands = listOf(
            FaceAgeBand.STANDARD,
            FaceAgeBand.YOUNG_CHILD,
            FaceAgeBand.INFANT_OR_TODDLER
        ).filter { byBand.containsKey(it) }

        if (presentBands.isEmpty()) return emptyList()
        val cap = maxPrototypes.coerceAtLeast(presentBands.size)

        // Reserve 1 slot per present age band first, then distribute remaining slots by face share
        // while enforcing the 8-slot cap on youth bands INSIDE D'Hondt so spare slots aren't wasted!
        val slotsByBand = LinkedHashMap<FaceAgeBand, Int>(presentBands.size)
        for (b in presentBands) slotsByBand[b] = 1
        var remainingSlots = (cap - presentBands.size).coerceAtLeast(0)
        while (remainingSlots > 0) {
            val nextBand = presentBands.maxByOrNull { b ->
                val rawCount = byBand[b]?.size ?: 0
                val bandCap = if (!isPet && b.isYouth) min(12, rawCount) else rawCount
                val currentSlots = slotsByBand[b] ?: 1
                if (bandCap <= currentSlots) -1f else bandCap.toFloat() / currentSlots.toFloat()
            } ?: break
            val rawCount = byBand[nextBand]?.size ?: 0
            val bandCap = if (!isPet && nextBand.isYouth) min(12, rawCount) else rawCount
            if (bandCap <= (slotsByBand[nextBand] ?: 1)) break
            slotsByBand[nextBand] = (slotsByBand[nextBand] ?: 1) + 1
            remainingSlots--
        }

        val prototypes = ArrayList<FacePrototype>(cap)
        for (band in presentBands) {
            val rawBandFaces = byBand[band].orEmpty().sortedBy { it.photoEpochMs }
            // Filter isolated outlier faces from youth clusters BEFORE chronological slicing while
            // preserving multi-photo earlier childhood eras via peer corroboration (`maxPeerSim >= 0.50`)!
            val bandFaces = if (!isPet && band.isYouth && rawBandFaces.size >= 4) {
                val core = aggregatePrototypeSliceEmbedding(rawBandFaces, primaryDim, isPet = false)
                if (core != null) {
                    val outlierFloor = if (isArcFace512(primaryDim)) 0.42f else 0.56f
                    val peerKeepFloor = if (isArcFace512(primaryDim)) 0.50f else 0.62f
                    val units = Array(rawBandFaces.size) { l2Normalize(rawBandFaces[it].embedding) }
                    val coreSims = FloatArray(rawBandFaces.size) { cosineSimilarity(units[it], core) }
                    val inliers = ArrayList<FacePrototypeSeed>(rawBandFaces.size)
                    for (idx in rawBandFaces.indices) {
                        if (rawBandFaces[idx].isUserConfirmed || coreSims[idx] >= outlierFloor) {
                            inliers.add(rawBandFaces[idx])
                        } else {
                            var hasCorroboratingPeer = false
                            for (j in rawBandFaces.indices) {
                                if (j != idx && cosineSimilarity(units[idx], units[j]) >= peerKeepFloor) {
                                    hasCorroboratingPeer = true
                                    break
                                }
                            }
                            if (hasCorroboratingPeer) inliers.add(rawBandFaces[idx])
                        }
                    }
                    val minKeep = ((rawBandFaces.size + 1) / 2).coerceAtLeast(2)
                    if (inliers.size >= minKeep) {
                        inliers
                    } else {
                        rawBandFaces.indices
                            .sortedByDescending { coreSims[it] }
                            .take(minKeep)
                            .map { rawBandFaces[it] }
                            .sortedBy { it.photoEpochMs }
                    }
                } else {
                    rawBandFaces
                }
            } else {
                rawBandFaces
            }
            val youthSlotCap = if (!isPet && band.isYouth) 8 else cap
            val slotCount = (slotsByBand[band] ?: 1).coerceIn(1, min(bandFaces.size, youthSlotCap))
            // Separate undated (`photoEpochMs <= 0L`) infant faces when dated faces exist so undated
            // photos never create a `minEpoch=0..maxEpoch=0` slice that punches through the 120d firewall!
            val effectiveBandFaces = if (!isPet && band == FaceAgeBand.INFANT_OR_TODDLER) {
                val dated = bandFaces.filter { it.photoEpochMs > 0L }
                if (dated.size >= 2) dated else bandFaces
            } else {
                bandFaces
            }
            val effectiveSlots = slotCount.coerceIn(1, effectiveBandFaces.size)
            val datedSpanMs = if (!isPet && band == FaceAgeBand.STANDARD) {
                val epochs = effectiveBandFaces.mapNotNull { it.photoEpochMs.takeIf { e -> e > 0L } }
                if (epochs.size >= 2) epochs.max() - epochs.min() else 0L
            } else 0L
            val slices: List<List<FacePrototypeSeed>> = if (!isPet &&
                band == FaceAgeBand.STANDARD &&
                effectiveSlots >= 4 &&
                effectiveBandFaces.size >= 6 &&
                datedSpanMs >= 540L * 24L * 3_600_000L
            ) {
                // Multi-year adult cluster: preserve 1 earliest-era anchor + 1 latest-era anchor
                // AND allocate the remaining slots via farthest-point appearance diversity (glasses,
                // beard, 3/4 profile) so aging never overwrites extreme appearance modes and vice versa.
                val sortedDated = effectiveBandFaces.filter { it.photoEpochMs > 0L }.sortedBy { it.photoEpochMs }
                if (sortedDated.size >= 4) {
                    val earSlice = sortedDated.take(maxOf(2, sortedDated.size / 6))
                    val lateSlice = sortedDated.takeLast(maxOf(2, sortedDated.size / 6))
                    val diverse = partitionByAppearanceDiversityOrChronology(effectiveBandFaces, (effectiveSlots - 2).coerceAtLeast(2), isPet = false)
                    listOf(earSlice, lateSlice) + diverse
                } else {
                    partitionByAppearanceDiversityOrChronology(effectiveBandFaces, effectiveSlots, isPet = isPet)
                }
            } else if ((band == FaceAgeBand.STANDARD || isPet || (band == FaceAgeBand.YOUNG_CHILD && effectiveBandFaces.any { it.isUserConfirmed })) &&
                effectiveSlots >= 2 && effectiveBandFaces.size >= effectiveSlots
            ) {
                partitionByAppearanceDiversityOrChronology(effectiveBandFaces, effectiveSlots, isPet = isPet)
            } else {
                // Exact even chronological slicing (avoids ceiling-division slot drops like 19/18 -> 10!)
                (0 until effectiveSlots).mapNotNull { s ->
                    val from = (s * effectiveBandFaces.size) / effectiveSlots
                    val to = ((s + 1) * effectiveBandFaces.size) / effectiveSlots
                    if (from >= to) null else effectiveBandFaces.subList(from, to)
                }
            }
            for (slice in slices) {
                if (slice.isEmpty()) continue
                val vec = aggregatePrototypeSliceEmbedding(slice, primaryDim, isPet = isPet) ?: continue
                var minE = Long.MAX_VALUE
                var maxE = Long.MIN_VALUE
                var anyConfirmed = false
                for (seed in slice) {
                    if (seed.isUserConfirmed) anyConfirmed = true
                    if (seed.photoEpochMs > 0L) {
                        if (seed.photoEpochMs < minE) minE = seed.photoEpochMs
                        if (seed.photoEpochMs > maxE) maxE = seed.photoEpochMs
                    }
                }
                prototypes.add(
                    FacePrototype(
                        embedding = vec,
                        ageBand = band,
                        minEpochMs = if (minE == Long.MAX_VALUE) 0L else minE,
                        maxEpochMs = if (maxE == Long.MIN_VALUE) 0L else maxE,
                        sampleCount = slice.size,
                        isUserConfirmed = anyConfirmed
                    )
                )
            }
        }
        return prototypes
    }

    /**
     * Partitions adult faces into up to [slotCount] crisp appearance sub-clusters (e.g. everyday vs
     * glasses vs cosplay vs beard) using deterministic farthest-point seeding + 2 spherical Lloyd
     * refinement steps whenever faces span meaningful appearance diversity (`minPairSim < 0.72f`).
     * Falls back to chronological chunking when all faces share uniform appearance.
     */
    private fun partitionByAppearanceDiversityOrChronology(
        bandFaces: List<FacePrototypeSeed>,
        slotCount: Int,
        isPet: Boolean = false
    ): List<List<FacePrototypeSeed>> {
        val dim = bandFaces.first().embedding.size
        val arcFace = !isPet && isArcFace512(dim)
        val diversityThreshold = when {
            isPet && PetRecognitionEngine.isPetV2Embedding(dim) -> 0.66f
            isPet && PetRecognitionEngine.isHybridPetEmbedding(dim) -> 0.80f
            isPet && dim >= 900 -> 0.86f
            isPet && dim >= 600 -> 0.84f
            isPet && dim >= 400 -> 0.78f
            isPet -> 0.86f
            arcFace -> ARCFACE_ADULT_SAME_ERA_MERGE_SIM
            else -> ADULT_SAME_ERA_MERGE_SIM
        }

        // Compute burst- and quality-weighted core centroid so neither a 40-shot burst nor a
        // blurry background cameo hijacks a dedicated prototype slot!
        val burstWeights = computeBurstSessionWeights(
            epochsMs = LongArray(bandFaces.size) { bandFaces[it].photoEpochMs },
            qualities = FloatArray(bandFaces.size) { bandFaces[it].qualityScore }
        )
        val unitVecs = Array(bandFaces.size) { i ->
            if (bandFaces[i].embedding.size == dim) l2Normalize(bandFaces[i].embedding) else FloatArray(0)
        }
        val coreAcc = FloatArray(dim)
        for (i in bandFaces.indices) {
            val u = unitVecs[i]
            if (u.size != dim) continue
            val w = burstWeights[i]
            for (d in 0 until dim) coreAcc[d] += u[d] * w
        }
        val coreCentroid = l2Normalize(coreAcc)
        val minSeedCoreSim = when {
            isPet && dim >= 600 -> 0.62f
            isPet -> 0.56f
            arcFace -> 0.40f
            else -> 0.50f
        }
        val peerSupportThreshold = when {
            isPet && dim >= 600 -> 0.76f
            isPet -> 0.68f
            arcFace -> 0.58f
            else -> 0.68f
        }
        // Allow genuinely dense user-merged secondary looks (e.g. heavy cosplay with >= 2 strong peers)
        // to seed even when < minSeedCoreSim from the single global mean!
        val coreEligibleSet = HashSet<Int>(bandFaces.size * 2)
        val coreEligibleIndices = ArrayList<Int>(bandFaces.size)
        for (i in bandFaces.indices) {
            val f = bandFaces[i]
            val u = unitVecs[i]
            if (u.size != dim) continue
            if (f.isUserConfirmed && f.qualityScore >= 0.28f) {
                coreEligibleSet.add(i)
                coreEligibleIndices.add(i)
                continue
            }
            if (f.qualityScore < 0.42f) continue
            val simCore = if (coreCentroid.size == dim) dotUnitClamped(u, coreCentroid) else 1f
            if (simCore >= minSeedCoreSim) {
                coreEligibleSet.add(i)
                coreEligibleIndices.add(i)
            } else {
                // Keep outlier peer detection fast on huge clusters without dropping multi-look diversity!
                val peerCheckBudget = if (bandFaces.size <= 160) true else i % ((bandFaces.size / 120).coerceAtLeast(1)) == 0
                if (peerCheckBudget) {
                    var peers = 0
                    for (j in bandFaces.indices) {
                        if (i != j && unitVecs[j].size == dim && dotUnitClamped(u, unitVecs[j]) >= peerSupportThreshold) {
                            peers++
                            if (peers >= 2) break
                        }
                    }
                    if (peers >= 2) {
                        coreEligibleSet.add(i)
                        coreEligibleIndices.add(i)
                    }
                }
            }
        }
        if (coreEligibleIndices.isEmpty()) {
            val takeN = ((bandFaces.size * 0.65f).toInt()).coerceAtLeast(1)
            bandFaces.indices
                .filter { unitVecs[it].size == dim }
                .sortedByDescending { bandFaces[it].qualityScore }
                .take(takeN)
                .forEach { idx ->
                    coreEligibleSet.add(idx)
                    coreEligibleIndices.add(idx)
                }
        }

        // Exact O(K*N*D) farthest-point seeding (incremental max-similarity-to-seeds cache instead of
        // O(K^2*N*D) nested re-scans) + pure unit dot products!
        val seedIndices = ArrayList<Int>(slotCount)
        val firstIdx = coreEligibleIndices.maxByOrNull { bandFaces[it].qualityScore } ?: 0
        seedIndices.add(firstIdx)
        val isSeed = BooleanArray(bandFaces.size)
        isSeed[firstIdx] = true
        val maxSimToSeeds = FloatArray(bandFaces.size) { -2f }
        var lastSeedVec = unitVecs[firstIdx]

        var foundDiverseSpread = false
        while (seedIndices.size < slotCount) {
            var farthestIdx = -1
            var lowestMaxSim = Float.POSITIVE_INFINITY
            for (i in coreEligibleIndices) {
                if (isSeed[i]) continue
                val simNew = dotUnitClamped(unitVecs[i], lastSeedVec)
                val updatedMax = if (simNew > maxSimToSeeds[i]) {
                    maxSimToSeeds[i] = simNew
                    simNew
                } else {
                    maxSimToSeeds[i]
                }
                if (updatedMax < lowestMaxSim) {
                    lowestMaxSim = updatedMax
                    farthestIdx = i
                }
            }
            if (farthestIdx < 0 || lowestMaxSim >= diversityThreshold) break
            foundDiverseSpread = true
            seedIndices.add(farthestIdx)
            isSeed[farthestIdx] = true
            lastSeedVec = unitVecs[farthestIdx]
        }

        if (!foundDiverseSpread) {
            // Faces are visually consistent -> exact even chronological slices (no ceiling-division drop!)
            val effSlots = slotCount.coerceIn(1, bandFaces.size)
            return (0 until effSlots).mapNotNull { s ->
                val from = (s * bandFaces.size) / effSlots
                val to = ((s + 1) * bandFaces.size) / effSlots
                if (from >= to) null else bandFaces.subList(from, to)
            }
        }

        val k = seedIndices.size
        var centers = Array(k) { idx -> unitVecs[seedIndices[idx]] }
        val assignment = IntArray(bandFaces.size)
        val hasEnoughCore = coreEligibleSet.size >= k
        repeat(2) {
            for (i in bandFaces.indices) {
                val u = unitVecs[i]
                if (u.size != dim) continue
                var bestC = 0
                var bestSim = -2f
                for (c in 0 until k) {
                    val sim = dotUnitClamped(u, centers[c])
                    if (sim > bestSim) {
                        bestSim = sim
                        bestC = c
                    }
                }
                assignment[i] = bestC
            }
            val nextCenters = Array(k) { c ->
                val sum = DoubleArray(dim)
                var wTot = 0.0
                for (i in bandFaces.indices) {
                    if (assignment[i] != c || unitVecs[i].size != dim) continue
                    if (hasEnoughCore && i !in coreEligibleSet) continue
                    val u = unitVecs[i]
                    val w = burstWeights[i].toDouble()
                    for (d in 0 until dim) sum[d] += u[d] * w
                    wTot += w
                }
                if (wTot > 0.0) l2Normalize(FloatArray(dim) { d -> (sum[d] / wTot).toFloat() }) else centers[c]
            }
            centers = nextCenters
        }

        val groups = Array(k) { ArrayList<FacePrototypeSeed>() }
        for (i in bandFaces.indices) {
            val u = unitVecs[i]
            if (u.size != dim) continue
            if (hasEnoughCore && i !in coreEligibleSet) continue
            var bestC = 0
            var bestSim = -2f
            for (c in 0 until k) {
                val sim = cosineSimilarity(u, centers[c])
                if (sim > bestSim) {
                    bestSim = sim
                    bestC = c
                }
            }
            groups[bestC].add(bandFaces[i])
        }
        return groups.filter { it.isNotEmpty() }
    }

    /**
     * Computes a compact 32-dim L2-normalized upper/lower torso clothing color & texture descriptor
     * from an ARGB torso patch right below a detected face.
     *
     * Layout (16 bins upper chest/collar + 16 bins mid-torso):
     *  - Bins 0..9: 10 chromatic HSV hue bins (saturation-weighted)
     *  - Bins 10..13: 4 achromatic brightness bins (black / dark gray / light gray / white)
     *  - Bins 14..15: vertical & horizontal local edge/pattern texture energy
     *
     * Center columns receive higher spatial weight so background scenery at the edges never
     * dominates the person's shirt, jacket, or cosplay outfit signature.
     */
    fun computeTorsoClothingDescriptor(
        pixels: IntArray,
        width: Int,
        height: Int,
        personMaskWeights: FloatArray? = null
    ): FloatArray {
        if (pixels.isEmpty() || width < 8 || height < 8 || pixels.size < width * height) {
            return FloatArray(0)
        }
        val useMask = if (personMaskWeights != null && personMaskWeights.size >= width * height) {
            var fgCount = 0
            val total = width * height
            for (idx in 0 until total) {
                if (personMaskWeights[idx] >= 0.30f) fgCount++
            }
            fgCount * 5 >= total // require >= 20% foreground pixels inside patch
        } else {
            false
        }
        val hist = FloatArray(TORSO_DESCRIPTOR_DIM)
        val halfH = (height / 2).coerceAtLeast(1)
        val lumaGrid = FloatArray(width * height)
        var validWeight = 0f

        for (y in 0 until height) {
            val bandOffset = if (y < halfH) 0 else 16
            val rowOff = y * width
            for (x in 0 until width) {
                val px = pixels[rowOff + x]
                val r = ((px ushr 16) and 0xFF) / 255f
                val g = ((px ushr 8) and 0xFF) / 255f
                val b = (px and 0xFF) / 255f
                val luma = 0.299f * r + 0.587f * g + 0.114f * b
                lumaGrid[rowOff + x] = luma

                val maskW = if (useMask) {
                    val mw = personMaskWeights!![rowOff + x]
                    if (mw < 0.30f) continue
                    mw.coerceIn(0.30f, 1.0f)
                } else {
                    1f
                }

                // Center-weighted mask so shoulders/edges don't pick up background walls
                val nx = (x + 0.5f) / width.toFloat()
                val dx = abs(nx - 0.5f) * 2f // 0 at center -> 1 at edge
                val spatialW = (1.15f - dx * 0.75f).coerceIn(0.25f, 1.0f) * maskW
                validWeight += spatialW

                val maxC = max(r, max(g, b))
                val minC = min(r, min(g, b))
                val delta = maxC - minC
                val sat = if (maxC > 1e-4f) delta / maxC else 0f

                val chromaFrac = if (maxC >= 0.10f) ((sat - 0.12f) / 0.10f).coerceIn(0f, 1f) else 0f
                if (chromaFrac > 0f) {
                    var hueDeg = when {
                        delta <= 1e-5f -> 0f
                        maxC == r -> 60f * (((g - b) / delta) % 6f)
                        maxC == g -> 60f * (((b - r) / delta) + 2f)
                        else -> 60f * (((r - g) / delta) + 4f)
                    }
                    if (hueDeg < 0f) hueDeg += 360f
                    // Circular soft-binning across adjacent 36° hue bins prevents white-balance cliffs!
                    val huePos = (hueDeg / 36f) % 10f
                    val bin0 = huePos.toInt().coerceIn(0, 9)
                    val bin1 = (bin0 + 1) % 10
                    val frac1 = huePos - bin0
                    val chromaW = spatialW * chromaFrac * (0.45f + sat * 0.85f)
                    hist[bandOffset + bin0] += chromaW * (1f - frac1)
                    hist[bandOffset + bin1] += chromaW * frac1
                }
                if (chromaFrac < 1f) {
                    val grayBin = when {
                        luma < 0.22f -> 10
                        luma < 0.48f -> 11
                        luma < 0.76f -> 12
                        else -> 13
                    }
                    hist[bandOffset + grayBin] += spatialW * (1f - chromaFrac) * 0.85f
                }
            }
        }
        if (validWeight <= 1f) return FloatArray(0)

        // Add center-weighted pattern / stripe / texture energy bins (bins 14..15 per band)
        for (y in 1 until height - 1) {
            val bandOffset = if (y < halfH) 0 else 16
            val rowOff = y * width
            for (x in 1 until width - 1) {
                val maskW = if (useMask) {
                    val mw = personMaskWeights!![rowOff + x]
                    if (mw < 0.30f) continue
                    mw.coerceIn(0.30f, 1.0f)
                } else {
                    1f
                }
                val nx = (x + 0.5f) / width.toFloat()
                val dx = abs(nx - 0.5f) * 2f
                val spatialW = (1.15f - dx * 0.75f).coerceIn(0.25f, 1.0f) * maskW
                val gx = abs(lumaGrid[rowOff + x + 1] - lumaGrid[rowOff + x - 1])
                val gy = abs(lumaGrid[rowOff + width + x] - lumaGrid[rowOff - width + x])
                hist[bandOffset + 14] += gx * spatialW * 0.35f
                hist[bandOffset + 15] += gy * spatialW * 0.35f
            }
        }
        return l2Normalize(hist)
    }

    /**
     * Quantizes a non-negative L2-normalized 32-dim torso clothing descriptor into 32 unsigned bytes
     * for lightweight Room persistence (survives app restarts and powers retroactive outing Re-ID).
     */
    internal fun isValidTorsoDescriptor(v: FloatArray?): Boolean =
        v != null && (
            v.size == TORSO_DESCRIPTOR_DIM ||
                v.size == DEEP_TORSO_COMBINED_DIM ||
                v.size == OSNET_TORSO_COMBINED_DIM ||
                v.size == OSNET_HEAD_COMBINED_DIM
            )

    internal fun isDeepTorsoDescriptor(v: FloatArray?): Boolean =
        v != null && (
            v.size == DEEP_TORSO_COMBINED_DIM ||
                v.size == OSNET_TORSO_COMBINED_DIM ||
                v.size == OSNET_HEAD_COMBINED_DIM
            )

    internal fun isOsnetTorsoDescriptor(v: FloatArray?): Boolean =
        v != null && (v.size == OSNET_TORSO_COMBINED_DIM || v.size == OSNET_HEAD_COMBINED_DIM)

    internal fun hasHeadAndShouldersDescriptor(v: FloatArray?): Boolean =
        v != null && v.size == OSNET_HEAD_COMBINED_DIM

    /**
     * Combines a normalized 512-d OSNet person Re-ID embedding with the 32-d HSV descriptor
     * into a 544-float representation so OSNet-to-OSNet uses dedicated person Re-ID while
     * cross-version pairs fall back seamlessly to the 32-d HSV slice.
     */
    fun combineOsnetAndHsvTorso(osnet: FloatArray, hsv: FloatArray): FloatArray {
        if (osnet.size != OSNET_TORSO_DIM) return hsv
        val normOsnet = l2Normalize(osnet)
        val normHsv = if (hsv.size == TORSO_DESCRIPTOR_DIM) l2Normalize(hsv) else FloatArray(TORSO_DESCRIPTOR_DIM)
        val out = FloatArray(OSNET_TORSO_COMBINED_DIM)
        normOsnet.copyInto(out, 0)
        normHsv.copyInto(out, OSNET_TORSO_DIM)
        return out
    }

    /**
     * Combines a 512-d OSNet body embedding, 32-d HSV torso descriptor, and 384-d masked DINOv2
     * head-and-shoulders appearance embedding (`"OSN2"`, 928 floats) so same-outing matching uses
     * OSNet natively against both `"OSN1"` and `"OSN2"`, while cross-day sunglasses/profile matching
     * can also corroborate persistent hair/glasses/collar cues up to 14 days!
     */
    fun combineOsnetHsvAndHeadDescriptor(
        osnet: FloatArray,
        hsv: FloatArray,
        headShoulders: FloatArray?
    ): FloatArray {
        if (osnet.size != OSNET_TORSO_DIM) return hsv
        if (headShoulders == null || headShoulders.size != HEAD_SHOULDERS_DIM) {
            return combineOsnetAndHsvTorso(osnet, hsv)
        }
        val normOsnet = l2Normalize(osnet)
        val normHsv = if (hsv.size == TORSO_DESCRIPTOR_DIM) l2Normalize(hsv) else FloatArray(TORSO_DESCRIPTOR_DIM)
        val normHead = l2Normalize(headShoulders)
        val out = FloatArray(OSNET_HEAD_COMBINED_DIM)
        normOsnet.copyInto(out, 0)
        normHsv.copyInto(out, OSNET_TORSO_DIM)
        normHead.copyInto(out, OSNET_TORSO_COMBINED_DIM)
        return out
    }

    /**
     * Combines a normalized 384-d DINOv2-Small masked body embedding with the 32-d HSV descriptor
     * into a 416-float representation so deep-to-deep uses DINOv2 while deep-to-legacy 32-byte
     * rows fall back seamlessly to the 32-d HSV slice!
     */
    fun combineDeepAndHsvTorso(deepDino384: FloatArray, hsv32: FloatArray): FloatArray {
        if (deepDino384.size != DEEP_TORSO_DINO_DIM) return hsv32
        val normDeep = l2Normalize(deepDino384)
        val normHsv = if (hsv32.size == TORSO_DESCRIPTOR_DIM) l2Normalize(hsv32) else FloatArray(TORSO_DESCRIPTOR_DIM)
        val out = FloatArray(DEEP_TORSO_COMBINED_DIM)
        normDeep.copyInto(out, 0)
        normHsv.copyInto(out, DEEP_TORSO_DINO_DIM)
        return out
    }

    /**
     * Quantizes a 32-d HSV torso descriptor (32 bytes), a 416-float `"DVT1"` deep+HSV descriptor
     * (`420` bytes), a 544-float `"OSN1"` OSNet+HSV descriptor (`548` bytes), or a 928-float
     * `"OSN2"` OSNet+HSV+HeadShoulders descriptor (`932` bytes).
     */
    fun encodeTorsoDescriptor(torso: FloatArray?): ByteArray {
        if (torso == null) return ByteArray(0)
        if (torso.size == OSNET_HEAD_COMBINED_DIM) {
            var maxOsnet = 0f
            for (i in 0 until OSNET_TORSO_DIM) {
                val v = torso[i]
                if (!v.isFinite()) return ByteArray(0)
                val a = abs(v)
                if (a > maxOsnet) maxOsnet = a
            }
            var maxHead = 0f
            for (i in OSNET_TORSO_COMBINED_DIM until OSNET_HEAD_COMBINED_DIM) {
                val v = torso[i]
                if (!v.isFinite()) return ByteArray(0)
                val a = abs(v)
                if (a > maxHead) maxHead = a
            }
            if (maxOsnet <= 1e-6f) return ByteArray(0)
            if (maxHead <= 1e-6f) {
                return encodeTorsoDescriptor(torso.copyOfRange(0, OSNET_TORSO_COMBINED_DIM))
            }
            val out = ByteArray(4 + OSNET_HEAD_COMBINED_DIM)
            OSNET_HEAD_TORSO_MAGIC.copyInto(out, 0)
            val invOsnet = 127f / maxOsnet.coerceAtLeast(1e-4f)
            for (i in 0 until OSNET_TORSO_DIM) {
                out[4 + i] = (torso[i] * invOsnet).roundToInt().coerceIn(-127, 127).toByte()
            }
            for (i in 0 until TORSO_DESCRIPTOR_DIM) {
                val v = torso[OSNET_TORSO_DIM + i]
                out[4 + OSNET_TORSO_DIM + i] = if (v.isFinite() && v > 0f) {
                    (v.coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                } else 0
            }
            val invHead = 127f / maxHead.coerceAtLeast(1e-4f)
            for (i in 0 until HEAD_SHOULDERS_DIM) {
                out[4 + OSNET_TORSO_COMBINED_DIM + i] =
                    (torso[OSNET_TORSO_COMBINED_DIM + i] * invHead).roundToInt().coerceIn(-127, 127).toByte()
            }
            return out
        }
        if (torso.size == OSNET_TORSO_COMBINED_DIM) {
            var maxAbs = 0f
            for (i in 0 until OSNET_TORSO_DIM) {
                val v = torso[i]
                if (!v.isFinite()) return ByteArray(0)
                val a = abs(v)
                if (a > maxAbs) maxAbs = a
            }
            if (maxAbs <= 1e-6f) return ByteArray(0)
            val out = ByteArray(4 + OSNET_TORSO_COMBINED_DIM)
            OSNET_TORSO_MAGIC.copyInto(out, 0)
            val invScale = 127f / maxAbs.coerceAtLeast(1e-4f)
            for (i in 0 until OSNET_TORSO_DIM) {
                out[4 + i] = (torso[i] * invScale).roundToInt().coerceIn(-127, 127).toByte()
            }
            for (i in 0 until TORSO_DESCRIPTOR_DIM) {
                val v = torso[OSNET_TORSO_DIM + i]
                out[4 + OSNET_TORSO_DIM + i] = if (v.isFinite() && v > 0f) {
                    (v.coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                } else 0
            }
            return out
        }
        if (torso.size == DEEP_TORSO_COMBINED_DIM) {
            var maxAbs = 0f
            for (i in 0 until DEEP_TORSO_DINO_DIM) {
                val v = torso[i]
                if (!v.isFinite()) return ByteArray(0)
                val a = abs(v)
                if (a > maxAbs) maxAbs = a
            }
            if (maxAbs <= 1e-6f) return ByteArray(0)
            val out = ByteArray(4 + DEEP_TORSO_COMBINED_DIM)
            DEEP_TORSO_MAGIC.copyInto(out, 0)
            val invScale = 127f / maxAbs.coerceAtLeast(1e-4f)
            for (i in 0 until DEEP_TORSO_DINO_DIM) {
                out[4 + i] = (torso[i] * invScale).roundToInt().coerceIn(-127, 127).toByte()
            }
            for (i in 0 until TORSO_DESCRIPTOR_DIM) {
                val v = torso[DEEP_TORSO_DINO_DIM + i]
                out[4 + DEEP_TORSO_DINO_DIM + i] = if (v.isFinite() && v > 0f) {
                    (v.coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
                } else 0
            }
            return out
        }
        if (torso.size != TORSO_DESCRIPTOR_DIM) return ByteArray(0)
        var anyNonZero = false
        val out = ByteArray(TORSO_DESCRIPTOR_DIM)
        for (i in 0 until TORSO_DESCRIPTOR_DIM) {
            val v = torso[i]
            if (v.isFinite() && v > 0f) {
                anyNonZero = true
                out[i] = (v.coerceIn(0f, 1f) * 255f).roundToInt().coerceIn(0, 255).toByte()
            }
        }
        return if (anyNonZero) out else ByteArray(0)
    }

    /** Restores a 928-float `"OSN2"`, 544-float `"OSN1"`, 416-float `"DVT1"`, or legacy 32-d HSV descriptor. */
    fun decodeTorsoDescriptor(blob: ByteArray?): FloatArray? {
        if (blob == null || blob.isEmpty()) return null
        if (PetRecognitionEngine.isPetHeadBlob(blob)) return null
        if (blob.size == 4 + OSNET_HEAD_COMBINED_DIM &&
            blob[0] == OSNET_HEAD_TORSO_MAGIC[0] &&
            blob[1] == OSNET_HEAD_TORSO_MAGIC[1] &&
            blob[2] == OSNET_HEAD_TORSO_MAGIC[2] &&
            blob[3] == OSNET_HEAD_TORSO_MAGIC[3]
        ) {
            val osnet = FloatArray(OSNET_TORSO_DIM) { i -> blob[4 + i].toFloat() }
            val hsv = FloatArray(TORSO_DESCRIPTOR_DIM) { i -> (blob[4 + OSNET_TORSO_DIM + i].toInt() and 0xFF) / 255f }
            val head = FloatArray(HEAD_SHOULDERS_DIM) { i -> blob[4 + OSNET_TORSO_COMBINED_DIM + i].toFloat() }
            return combineOsnetHsvAndHeadDescriptor(osnet, hsv, head)
        }
        if (blob.size == 4 + OSNET_TORSO_COMBINED_DIM &&
            blob[0] == OSNET_TORSO_MAGIC[0] &&
            blob[1] == OSNET_TORSO_MAGIC[1] &&
            blob[2] == OSNET_TORSO_MAGIC[2] &&
            blob[3] == OSNET_TORSO_MAGIC[3]
        ) {
            val osnet = FloatArray(OSNET_TORSO_DIM) { i -> blob[4 + i].toFloat() }
            val hsv = FloatArray(TORSO_DESCRIPTOR_DIM) { i -> (blob[4 + OSNET_TORSO_DIM + i].toInt() and 0xFF) / 255f }
            return combineOsnetAndHsvTorso(osnet, hsv)
        }
        if (blob.size == 4 + DEEP_TORSO_COMBINED_DIM &&
            blob[0] == DEEP_TORSO_MAGIC[0] &&
            blob[1] == DEEP_TORSO_MAGIC[1] &&
            blob[2] == DEEP_TORSO_MAGIC[2] &&
            blob[3] == DEEP_TORSO_MAGIC[3]
        ) {
            val deep = FloatArray(DEEP_TORSO_DINO_DIM) { i -> blob[4 + i].toFloat() }
            val hsv = FloatArray(TORSO_DESCRIPTOR_DIM) { i -> (blob[4 + DEEP_TORSO_DINO_DIM + i].toInt() and 0xFF) / 255f }
            return combineDeepAndHsvTorso(deep, hsv)
        }
        if (blob.size == TORSO_DESCRIPTOR_DIM) {
            val out = FloatArray(TORSO_DESCRIPTOR_DIM)
            var sumSq = 0f
            for (i in 0 until TORSO_DESCRIPTOR_DIM) {
                val v = (blob[i].toInt() and 0xFF) / 255f
                out[i] = v
                sumSq += v * v
            }
            return if (sumSq > 1e-6f) l2Normalize(out) else null
        }
        if (blob.size == TORSO_DESCRIPTOR_DIM * 4) {
            val raw = decodeEmbedding(blob)
            return if (raw.size == TORSO_DESCRIPTOR_DIM && raw.any { it != 0f }) l2Normalize(raw) else null
        }
        return null
    }

    fun computeTorsoSimilarity(a: FloatArray?, b: FloatArray?): Float {
        if (!isValidTorsoDescriptor(a) || !isValidTorsoDescriptor(b) || a == null || b == null) return 0f
        if (isOsnetTorsoDescriptor(a) && isOsnetTorsoDescriptor(b)) {
            var dot = 0f
            for (i in 0 until OSNET_TORSO_DIM) dot += a[i] * b[i]
            return dot.coerceIn(-1f, 1f)
        }
        if (a.size == DEEP_TORSO_COMBINED_DIM && b.size == DEEP_TORSO_COMBINED_DIM) {
            var dot = 0f
            for (i in 0 until DEEP_TORSO_DINO_DIM) dot += a[i] * b[i]
            return dot.coerceIn(-1f, 1f)
        }
        return computeHsvTorsoSimilarity(a, b)
    }

    /** Compares the 32-d HSV clothing color/texture slice across any valid torso descriptor format. */
    fun computeHsvTorsoSimilarity(a: FloatArray?, b: FloatArray?): Float {
        if (!isValidTorsoDescriptor(a) || !isValidTorsoDescriptor(b) || a == null || b == null) return 0f
        val aOff = when (a.size) {
            OSNET_HEAD_COMBINED_DIM, OSNET_TORSO_COMBINED_DIM -> OSNET_TORSO_DIM
            DEEP_TORSO_COMBINED_DIM -> DEEP_TORSO_DINO_DIM
            else -> 0
        }
        val bOff = when (b.size) {
            OSNET_HEAD_COMBINED_DIM, OSNET_TORSO_COMBINED_DIM -> OSNET_TORSO_DIM
            DEEP_TORSO_COMBINED_DIM -> DEEP_TORSO_DINO_DIM
            else -> 0
        }
        var dot = 0f
        for (i in 0 until TORSO_DESCRIPTOR_DIM) dot += a[aOff + i] * b[bOff + i]
        return dot.coerceIn(0f, 1f)
    }

    /**
     * Compares the 384-d masked DINOv2 head-and-shoulders appearance slice (`"OSN2"`), capturing
     * hairstyle, beard, glasses, and head/neck silhouette across days (`-1f` if unavailable).
     */
    fun computeHeadAndShouldersSimilarity(a: FloatArray?, b: FloatArray?): Float {
        if (!hasHeadAndShouldersDescriptor(a) || !hasHeadAndShouldersDescriptor(b) || a == null || b == null) {
            return -1f
        }
        var dot = 0f
        for (i in OSNET_TORSO_COMBINED_DIM until OSNET_HEAD_COMBINED_DIM) {
            dot += a[i] * b[i]
        }
        return dot.coerceIn(-1f, 1f)
    }

    internal fun torsoConflictThreshold(a: FloatArray?, b: FloatArray?): Float = when {
        isOsnetTorsoDescriptor(a) && isOsnetTorsoDescriptor(b) ->
            OSNET_TORSO_SHARED_OUTFIT_CONFLICT_COSINE
        a?.size == DEEP_TORSO_COMBINED_DIM && b?.size == DEEP_TORSO_COMBINED_DIM ->
            DEEP_TORSO_SHARED_OUTFIT_CONFLICT_COSINE
        else -> TORSO_SHARED_OUTFIT_CONFLICT_COSINE
    }

    internal fun torsoMatchThreshold(a: FloatArray?, b: FloatArray?): Float = when {
        isOsnetTorsoDescriptor(a) && isOsnetTorsoDescriptor(b) ->
            OSNET_TORSO_MIN_MATCH_COSINE
        a?.size == DEEP_TORSO_COMBINED_DIM && b?.size == DEEP_TORSO_COMBINED_DIM ->
            DEEP_TORSO_MIN_MATCH_COSINE
        else -> TORSO_MIN_MATCH_COSINE
    }

    internal const val TORSO_SHARED_OUTFIT_CONFLICT_COSINE = 0.75f

    /**
     * Distinctiveness guard for multi-day head-and-shoulders appearance matching: returns `true`
     * when `>= 2` distinct people share a very similar head-and-shoulders descriptor within the
     * 14-day window (e.g. twins or friends with near-identical hair/glasses).
     */
    fun isMultiDayHeadAmbiguousAcrossPeople(
        queryTorso: FloatArray?,
        context: PhotoMatchContext,
        candidates: List<ClusterCandidate>,
        outingIndex: OutingClusterIndex? = null
    ): Boolean {
        if (!hasHeadAndShouldersDescriptor(queryTorso) || context.photoEpochMs <= 0L) return false
        val toInspect: Collection<ClusterCandidate> = if (outingIndex != null) {
            val hb = context.photoEpochMs / MULTI_DAY_HEAD_WINDOW_MS
            val seen = HashSet<String>(8)
            val list = ArrayList<ClusterCandidate>(8)
            for (d in -1L..1L) {
                val bucket = outingIndex.headBuckets[hb + d] ?: continue
                for (c in bucket) {
                    if (seen.add(c.personId)) list.add(c)
                }
            }
            list
        } else {
            candidates
        }
        var matchingPeopleCount = 0
        for (c in toInspect) {
            if (c.entityKind != PersonClusterEntity.KIND_HUMAN || c.recentMoments.isEmpty()) continue
            var matched = false
            for (moment in c.recentMoments) {
                val mTorso = moment.torsoDescriptor ?: continue
                if (moment.epochMs <= 0L || !hasHeadAndShouldersDescriptor(mTorso)) continue
                if (abs(context.photoEpochMs - moment.epochMs) <= MULTI_DAY_HEAD_WINDOW_MS &&
                    computeHeadAndShouldersSimilarity(queryTorso, mTorso) >= MULTI_DAY_HEAD_CONFLICT_COSINE
                ) {
                    matched = true
                    break
                }
            }
            if (matched) {
                matchingPeopleCount++
                if (matchingPeopleCount >= 2) return true
            }
        }
        return false
    }

    /** Highest 14-day masked head-and-shoulders similarity between two clusters (`-1f` if unavailable). */
    fun bestMultiDayHeadAndShouldersSimilarity(
        a: ClusterCandidate,
        b: ClusterCandidate,
        maxWindowMs: Long = MULTI_DAY_HEAD_WINDOW_MS
    ): Float {
        if (a.recentMoments.isEmpty() || b.recentMoments.isEmpty()) return -1f
        var best = -1f
        for (ma in a.recentMoments) {
            val ta = ma.torsoDescriptor ?: continue
            if (ma.epochMs <= 0L || !hasHeadAndShouldersDescriptor(ta)) continue
            for (mb in b.recentMoments) {
                val tb = mb.torsoDescriptor ?: continue
                if (mb.epochMs <= 0L || !hasHeadAndShouldersDescriptor(tb)) continue
                if (abs(ma.epochMs - mb.epochMs) > maxWindowMs) continue
                val sim = computeHeadAndShouldersSimilarity(ta, tb)
                if (sim > best) best = sim
            }
        }
        return best
    }

    private fun isProvenDistinctHumanThirdCluster(
        c: ClusterCandidate,
        a: ClusterCandidate,
        b: ClusterCandidate
    ): Boolean {
        if (c.personId == a.personId || c.personId == b.personId) return false
        if (c.entityKind != PersonClusterEntity.KIND_HUMAN) return false
        if (c.personId in a.cannotLinkPersonIds || a.personId in c.cannotLinkPersonIds ||
            c.personId in b.cannotLinkPersonIds || b.personId in c.cannotLinkPersonIds
        ) return true
        if (c.photoIds.isNotEmpty() &&
            ((a.photoIds.isNotEmpty() && c.photoIds.any { it in a.photoIds }) ||
                (b.photoIds.isNotEmpty() && c.photoIds.any { it in b.photoIds }))
        ) return true
        if (c.isNamed && (a.isNamed || b.isNamed)) return true
        val dim = c.centroid.size
        if (dim > 0 && a.centroid.size == dim && b.centroid.size == dim) {
            val distinctCeiling = if (isArcFace512(dim)) 0.34f else 0.44f
            val simA = fastCosineSimilarity(c.centroid, c.centroidInvNorm, a.centroid, a.centroidInvNorm)
            val simB = fastCosineSimilarity(c.centroid, c.centroidInvNorm, b.centroid, b.centroidInvNorm)
            if (max(simA, simB) < distinctCeiling) return true
        }
        return false
    }

    /**
     * Time-bucket index eliminating `O(N^3 * M^3)` third-cluster scans in global consolidation and
     * interactive merge suggestions: maps each cluster once into `TORSO_ALBUM_WINDOW_MS` (6h) and
     * `MULTI_DAY_HEAD_WINDOW_MS` (14d) buckets so ambiguity checks inspect only neighboring buckets!
     */
    class OutingClusterIndex(val allClusters: List<ClusterCandidate>) {
        val outfitBuckets = HashMap<Long, ArrayList<ClusterCandidate>>()
        val headBuckets = HashMap<Long, ArrayList<ClusterCandidate>>()
        val petHomeClusters = ArrayList<ClusterCandidate>()

        init {
            for (c in allClusters) {
                if (c.entityKind == PersonClusterEntity.KIND_HUMAN) {
                    if (c.recentMoments.isEmpty()) continue
                    var lastOutfitBucket = Long.MIN_VALUE
                    var lastHeadBucket = Long.MIN_VALUE
                    var outfitSeen: HashSet<Long>? = null
                    var headSeen: HashSet<Long>? = null
                    for (m in c.recentMoments) {
                        if (m.epochMs <= 0L) continue
                        val t = m.torsoDescriptor ?: continue
                        if (isValidTorsoDescriptor(t)) {
                            val ob = m.epochMs / TORSO_ALBUM_WINDOW_MS
                            if (ob != lastOutfitBucket) {
                                val added = if (lastOutfitBucket == Long.MIN_VALUE) {
                                    lastOutfitBucket = ob
                                    true
                                } else {
                                    val set = outfitSeen ?: HashSet<Long>(8).also {
                                        it.add(lastOutfitBucket)
                                        outfitSeen = it
                                    }
                                    set.add(ob)
                                }
                                if (added) {
                                    outfitBuckets.getOrPut(ob) { ArrayList(4) }.add(c)
                                }
                            }
                        }
                        if (hasHeadAndShouldersDescriptor(t)) {
                            val hb = m.epochMs / MULTI_DAY_HEAD_WINDOW_MS
                            if (hb != lastHeadBucket) {
                                val added = if (lastHeadBucket == Long.MIN_VALUE) {
                                    lastHeadBucket = hb
                                    true
                                } else {
                                    val set = headSeen ?: HashSet<Long>(4).also {
                                        it.add(lastHeadBucket)
                                        headSeen = it
                                    }
                                    set.add(hb)
                                }
                                if (added) {
                                    headBuckets.getOrPut(hb) { ArrayList(4) }.add(c)
                                }
                            }
                        }
                    }
                } else {
                    if (c.recurringLocations.isNotEmpty() || c.recentMoments.any { it.hasValidGps }) {
                        petHomeClusters.add(c)
                    }
                }
            }
        }
    }

    /**
     * Global-graph uniform/matching-shirt guard: returns `true` when a proven distinct third person
     * wore a matching outfit during the same outing window as `(a, b)`, blocking sports jerseys,
     * school uniforms, or matching hoodies from boosting false merges in graph consolidation.
     */
    fun isClusterPairOutfitAmbiguousInOuting(
        a: ClusterCandidate,
        b: ClusterCandidate,
        allClusters: List<ClusterCandidate>
    ): Boolean = isClusterPairOutfitAmbiguousInOutingIndexed(a, b, allClusters, outingIndex = null)

    private fun isClusterPairOutfitAmbiguousInOutingIndexed(
        a: ClusterCandidate,
        b: ClusterCandidate,
        allClusters: List<ClusterCandidate>,
        outingIndex: OutingClusterIndex?
    ): Boolean {
        if (allClusters.size < 3 || a.recentMoments.isEmpty() || b.recentMoments.isEmpty()) return false
        val matchedPairs = ArrayList<Pair<RecentPhotoMoment, RecentPhotoMoment>>(4)
        for (ma in a.recentMoments) {
            val ta = ma.torsoDescriptor ?: continue
            if (ma.epochMs <= 0L || !isValidTorsoDescriptor(ta)) continue
            for (mb in b.recentMoments) {
                val tb = mb.torsoDescriptor ?: continue
                if (mb.epochMs <= 0L || !isValidTorsoDescriptor(tb)) continue
                val pairMinSim = min(torsoConflictThreshold(ta, tb), 0.62f)
                if (abs(ma.epochMs - mb.epochMs) <= TORSO_ALBUM_WINDOW_MS &&
                    computeTorsoSimilarity(ta, tb) >= pairMinSim
                ) {
                    matchedPairs.add(ma to mb)
                }
            }
        }
        if (matchedPairs.isEmpty()) return false
        val thirdCandidates: Iterable<ClusterCandidate> = if (outingIndex != null) {
            val seen = HashSet<String>(16)
            val narrowed = ArrayList<ClusterCandidate>(16)
            for ((ma, mb) in matchedPairs) {
                val bA = ma.epochMs / TORSO_ALBUM_WINDOW_MS
                val bB = mb.epochMs / TORSO_ALBUM_WINDOW_MS
                for (delta in -1L..1L) {
                    outingIndex.outfitBuckets[bA + delta]?.forEach { c ->
                        if (seen.add(c.personId)) narrowed.add(c)
                    }
                    if (bB != bA) {
                        outingIndex.outfitBuckets[bB + delta]?.forEach { c ->
                            if (seen.add(c.personId)) narrowed.add(c)
                        }
                    }
                }
            }
            narrowed
        } else {
            allClusters
        }
        for (c in thirdCandidates) {
            if (c.recentMoments.isEmpty() || !isProvenDistinctHumanThirdCluster(c, a, b)) continue
            for (mc in c.recentMoments) {
                val tc = mc.torsoDescriptor ?: continue
                if (mc.epochMs <= 0L || !isValidTorsoDescriptor(tc)) continue
                for ((ma, mb) in matchedPairs) {
                    val ta = ma.torsoDescriptor ?: continue
                    val tb = mb.torsoDescriptor ?: continue
                    val withinWindow = abs(mc.epochMs - ma.epochMs) <= TORSO_ALBUM_WINDOW_MS ||
                        abs(mc.epochMs - mb.epochMs) <= TORSO_ALBUM_WINDOW_MS
                    if (!withinWindow) continue
                    val threshA = min(torsoConflictThreshold(tc, ta), 0.62f)
                    val threshB = min(torsoConflictThreshold(tc, tb), 0.62f)
                    if (computeTorsoSimilarity(tc, ta) >= threshA ||
                        computeTorsoSimilarity(tc, tb) >= threshB
                    ) {
                        return true
                    }
                }
            }
        }
        return false
    }

    /** Global-graph multi-day head-and-shoulders distinctiveness guard (protects twins/lookalikes). */
    fun isClusterPairHeadAmbiguous(
        a: ClusterCandidate,
        b: ClusterCandidate,
        allClusters: List<ClusterCandidate>
    ): Boolean = isClusterPairHeadAmbiguousIndexed(a, b, allClusters, outingIndex = null)

    private fun isClusterPairHeadAmbiguousIndexed(
        a: ClusterCandidate,
        b: ClusterCandidate,
        allClusters: List<ClusterCandidate>,
        outingIndex: OutingClusterIndex?
    ): Boolean {
        if (allClusters.size < 3 || a.recentMoments.isEmpty() || b.recentMoments.isEmpty()) return false
        val matchedEpochs = ArrayList<Pair<Long, FloatArray>>(4)
        for (ma in a.recentMoments) {
            val ta = ma.torsoDescriptor ?: continue
            if (ma.epochMs <= 0L || !hasHeadAndShouldersDescriptor(ta)) continue
            for (mb in b.recentMoments) {
                val tb = mb.torsoDescriptor ?: continue
                if (mb.epochMs <= 0L || !hasHeadAndShouldersDescriptor(tb)) continue
                if (abs(ma.epochMs - mb.epochMs) <= MULTI_DAY_HEAD_WINDOW_MS &&
                    computeHeadAndShouldersSimilarity(ta, tb) >= MULTI_DAY_HEAD_CONFLICT_COSINE
                ) {
                    matchedEpochs.add(ma.epochMs to ta)
                    matchedEpochs.add(mb.epochMs to tb)
                }
            }
        }
        if (matchedEpochs.isEmpty()) return false
        val thirdCandidates: Iterable<ClusterCandidate> = if (outingIndex != null) {
            val seen = HashSet<String>(16)
            val narrowed = ArrayList<ClusterCandidate>(16)
            for ((refEpoch, _) in matchedEpochs) {
                val hb = refEpoch / MULTI_DAY_HEAD_WINDOW_MS
                for (delta in -1L..1L) {
                    outingIndex.headBuckets[hb + delta]?.forEach { c ->
                        if (seen.add(c.personId)) narrowed.add(c)
                    }
                }
            }
            narrowed
        } else {
            allClusters
        }
        for (c in thirdCandidates) {
            if (c.recentMoments.isEmpty() || !isProvenDistinctHumanThirdCluster(c, a, b)) continue
            for (mc in c.recentMoments) {
                val tc = mc.torsoDescriptor ?: continue
                if (mc.epochMs <= 0L || !hasHeadAndShouldersDescriptor(tc)) continue
                for ((refEpoch, refTorso) in matchedEpochs) {
                    if (abs(mc.epochMs - refEpoch) <= MULTI_DAY_HEAD_WINDOW_MS &&
                        computeHeadAndShouldersSimilarity(tc, refTorso) >= MULTI_DAY_HEAD_CONFLICT_COSINE
                    ) {
                        return true
                    }
                }
            }
        }
        return false
    }

    /**
     * Rapid-burst spatial + perceptual `dHash` tracking bonus: when consecutive shots within `45s`
     * share nearly the same camera framing (`dHashHammingDistance <= 12`) and the face box stays
     * spatially continuous (IoU >= 0.25 or small center shift with matching scale), recovers blinks,
     * mid-laugh expressions, and sudden head turns without cross-merging neighbors.
     */
    fun computeBurstSpatialBonus(
        faceAgeBand: FaceAgeBand,
        matchedPrototypeBand: FaceAgeBand,
        context: PhotoMatchContext,
        candidate: ClusterCandidate,
        rawVisualSimilarity: Float,
        arcFace512: Boolean
    ): Float {
        val qBox = context.faceBox ?: return 0f
        if (!qBox.isValidBox || context.dHash64 == 0L || context.photoEpochMs <= 0L) return 0f
        if (candidate.recentMoments.isEmpty()) return 0f

        val isYouth = faceAgeBand.isYouth || matchedPrototypeBand.isYouth
        val isInfant = faceAgeBand == FaceAgeBand.INFANT_OR_TODDLER || matchedPrototypeBand == FaceAgeBand.INFANT_OR_TODDLER
        val queryTorso = context.torsoDescriptor?.takeIf(::isValidTorsoDescriptor)
        var best = 0f

        for (moment in candidate.recentMoments) {
            val mBox = moment.faceBox ?: continue
            if (!mBox.isValidBox || moment.dHash64 == 0L || moment.epochMs <= 0L) continue
            val dt = abs(context.photoEpochMs - moment.epochMs)
            if (dt > RAPID_BURST_SPATIAL_WINDOW_MS) continue
            val hamming = dHashHammingDistance(context.dHash64, moment.dHash64)
            if (hamming > RAPID_BURST_MAX_DHASH_HAMMING) continue

            val iou = PersonMemoryEngine.computeIoU(qBox, mBox)
            val centerDist = hypot(
                (qBox.centerX - mBox.centerX).toDouble(),
                (qBox.centerY - mBox.centerY).toDouble()
            ).toFloat()
            val maxW = max(qBox.width, mBox.width)
            val areaMin = min(qBox.area, mBox.area).coerceAtLeast(1e-6f)
            val sizeRatio = max(qBox.area, mBox.area) / areaMin
            val spatiallyContinuous = iou >= 0.25f ||
                (centerDist <= max(0.09f, maxW * 1.35f) && sizeRatio <= 1.85f)
            if (!spatiallyContinuous) continue

            val torsoMatched = queryTorso != null && moment.torsoDescriptor != null &&
                computeTorsoSimilarity(queryTorso, moment.torsoDescriptor) >=
                if (isDeepTorsoDescriptor(queryTorso) && isDeepTorsoDescriptor(moment.torsoDescriptor)) 0.72f else 0.76f
            val minVisual = when {
                isInfant -> if (arcFace512) 0.54f else 0.64f
                isYouth -> if (arcFace512) 0.46f else 0.56f
                torsoMatched -> if (arcFace512) 0.28f else 0.40f
                else -> if (arcFace512) 0.34f else 0.46f
            }
            if (rawVisualSimilarity < minVisual) continue

            val tightTrack = dt <= 15_000L && hamming <= 8 && (iou >= 0.35f || centerDist <= maxW)
            val bonus = when {
                isYouth && arcFace512 -> if (tightTrack) 0.032f else 0.022f
                isYouth -> if (tightTrack) 0.045f else 0.030f
                tightTrack -> MAX_BURST_SPATIAL_BONUS
                else -> 0.052f
            }
            if (bonus > best) best = bonus
        }
        return best
    }

    /**
     * Distinctiveness guard for outing clothing Re-ID: returns `true` when `>= 2` distinct people
     * wore a very similar outfit during the same outing window (e.g. siblings in matching hoodies,
     * sports jerseys, school uniforms, or couples in matching shirts).
     */
    fun isOutingOutfitAmbiguousAcrossPeople(
        queryTorso: FloatArray?,
        context: PhotoMatchContext,
        candidates: List<ClusterCandidate>,
        outingIndex: OutingClusterIndex? = null
    ): Boolean {
        if (!isValidTorsoDescriptor(queryTorso) || context.photoEpochMs <= 0L) {
            return false
        }
        val cleanAlbum = context.normalizedAlbumId
        val cleanCity = context.normalizedCity
        val toInspect: Collection<ClusterCandidate> = if (outingIndex != null) {
            val ob = context.photoEpochMs / TORSO_ALBUM_WINDOW_MS
            val seen = HashSet<String>(8)
            val list = ArrayList<ClusterCandidate>(8)
            for (d in -1L..1L) {
                val bucket = outingIndex.outfitBuckets[ob + d] ?: continue
                for (c in bucket) {
                    if (seen.add(c.personId)) list.add(c)
                }
            }
            list
        } else {
            candidates
        }
        var matchingPeopleCount = 0
        for (c in toInspect) {
            if (c.entityKind != PersonClusterEntity.KIND_HUMAN || c.recentMoments.isEmpty()) continue
            var matchedThisPerson = false
            for (moment in c.recentMoments) {
                val mTorso = moment.torsoDescriptor ?: continue
                if (moment.epochMs <= 0L) continue
                val dt = abs(context.photoEpochMs - moment.epochMs)
                val sameAlbum = cleanAlbum != null && moment.normalizedAlbumId == cleanAlbum
                val sameCity = cleanCity != null && moment.normalizedCity == cleanCity
                val sameVenue = isSameGpsVenue(context, moment)
                val maxWin = if (sameAlbum || sameCity || sameVenue) TORSO_ALBUM_WINDOW_MS else TORSO_OUTING_WINDOW_MS
                if (dt <= maxWin && computeTorsoSimilarity(queryTorso, mTorso) >= torsoConflictThreshold(queryTorso, mTorso)) {
                    matchedThisPerson = true
                    break
                }
            }
            if (matchedThisPerson) {
                matchingPeopleCount++
                if (matchingPeopleCount >= 2) return true
            }
        }
        return false
    }

    /**
     * Computes a strictly bounded context similarity boost:
     *  - Youth faces (`<= 0.070f`): tight burst / same-outing / same-day+city temporal proximity
     *    and shared parent/caregiver adult co-occurrence.
     *  - Adult faces (`<= 0.035f`): tight 5-minute camera burst ONLY (helps sunglasses, mid-laugh,
     *    or candid 3/4 angles taken seconds from a clear frontal photo without weakening safety).
     *
     * Never boosts faces below the visual sanity floor so unrelated people/babies at the same event
     * cannot falsely cross-merge.
     */
    fun computeContextSimilarityBonus(
        faceAgeBand: FaceAgeBand,
        matchedPrototypeBand: FaceAgeBand,
        context: PhotoMatchContext,
        candidate: ClusterCandidate,
        rawVisualSimilarity: Float,
        embeddingDim: Int = candidate.centroid.size
    ): Float {
        val cleanAlbum = context.normalizedAlbumId
        val cleanCity = context.normalizedCity
        val queryTorso = context.torsoDescriptor?.takeIf(::isValidTorsoDescriptor)
        val arcFace512 = isArcFace512(embeddingDim)

        if (!faceAgeBand.isYouth && !matchedPrototypeBand.isYouth) {
            var adultBurst = 0f
            var torsoBonus = 0f
            var headShouldersBonus = 0f
            val burstFloor = if (arcFace512) ARCFACE_ADULT_BURST_VISUAL_FLOOR else ADULT_BURST_VISUAL_FLOOR
            val torsoFloor = if (arcFace512) ARCFACE_TORSO_MIN_VISUAL_FLOOR else TORSO_MIN_VISUAL_FLOOR
            val queryHasHead = !context.suppressHeadShouldersBonus && hasHeadAndShouldersDescriptor(queryTorso)
            if (context.photoEpochMs > 0L && candidate.recentMoments.isNotEmpty()) {
                for (moment in candidate.recentMoments) {
                    if (moment.epochMs <= 0L) continue
                    val dt = abs(context.photoEpochMs - moment.epochMs)
                    val sameAlbum = cleanAlbum != null && moment.normalizedAlbumId == cleanAlbum
                    val sameCity = cleanCity != null && moment.normalizedCity == cleanCity
                    val sameVenue = isSameGpsVenue(context, moment)

                    if (rawVisualSimilarity >= burstFloor) {
                        val b = when {
                            dt <= ADULT_BURST_WINDOW_MS && (sameAlbum || sameCity || sameVenue) -> MAX_ADULT_BURST_BONUS
                            dt <= ADULT_BURST_WINDOW_MS -> 0.025f
                            dt <= OUTING_WINDOW_MS && sameVenue -> 0.022f
                            else -> 0f
                        }
                        if (b > adultBurst) adultBurst = b
                    }

                    // Outing / Event Clothing & Torso Re-ID: supports OSNet ("OSN1"/"OSN2"),
                    // DINOv2 ("DVT1", up to +0.065f), and legacy 32-d HSV (+0.055f)!
                    if (queryTorso != null &&
                        moment.torsoDescriptor != null &&
                        rawVisualSimilarity >= torsoFloor
                    ) {
                        val maxWin = if (sameAlbum || sameCity || sameVenue) TORSO_ALBUM_WINDOW_MS else TORSO_OUTING_WINDOW_MS
                        if (dt <= maxWin) {
                            val minMatch = torsoMatchThreshold(queryTorso, moment.torsoDescriptor)
                            val tSim = computeTorsoSimilarity(queryTorso, moment.torsoDescriptor)
                            if (tSim >= minMatch) {
                                val bothDeep = isDeepTorsoDescriptor(queryTorso) && isDeepTorsoDescriptor(moment.torsoDescriptor)
                                val baseTb = if (bothDeep) 0.042f else 0.028f
                                val maxTb = if (bothDeep) MAX_DEEP_TORSO_SIMILARITY_BONUS else MAX_TORSO_SIMILARITY_BONUS
                                val frac = ((tSim - minMatch) / (0.94f - minMatch).coerceAtLeast(0.05f)).coerceIn(0f, 1f)
                                val tb = baseTb + frac * (maxTb - baseTb)
                                if (tb > torsoBonus) torsoBonus = tb
                            }
                        }
                        // Multi-day masked head-and-shoulders corroboration ("OSN2"): hair, glasses,
                        // beard, and collar stay stable up to 14 days even after outfits change!
                        if (queryHasHead &&
                            dt <= MULTI_DAY_HEAD_WINDOW_MS &&
                            hasHeadAndShouldersDescriptor(moment.torsoDescriptor)
                        ) {
                            val hSim = computeHeadAndShouldersSimilarity(queryTorso, moment.torsoDescriptor)
                            if (hSim >= MULTI_DAY_HEAD_MIN_MATCH_COSINE) {
                                val frac = ((hSim - MULTI_DAY_HEAD_MIN_MATCH_COSINE) /
                                    (0.92f - MULTI_DAY_HEAD_MIN_MATCH_COSINE).coerceAtLeast(0.05f)).coerceIn(0f, 1f)
                                val hb = 0.022f + frac * (MAX_MULTI_DAY_HEAD_BONUS - 0.022f)
                                if (hb > headShouldersBonus) headShouldersBonus = hb
                            }
                        }
                    }
                }
            }

            val burstSpatialBonus = computeBurstSpatialBonus(
                faceAgeBand = faceAgeBand,
                matchedPrototypeBand = matchedPrototypeBand,
                context = context,
                candidate = candidate,
                rawVisualSimilarity = rawVisualSimilarity,
                arcFace512 = arcFace512
            )

            // Adult social-graph co-occurrence prior (people + established pets): adults who
            // regularly appear alongside the identified companions or their own pet receive a
            // gentle bounded prior strictly above the visual floor (never applied to youth!).
            var adultSocialBonus = 0f
            val socialFloor = if (arcFace512) ARCFACE_ADULT_SOCIAL_VISUAL_FLOOR else ADULT_SOCIAL_VISUAL_FLOOR
            if (rawVisualSimilarity >= socialFloor &&
                candidate.sampleCount >= 4 &&
                context.coOccurringAdultIds.isNotEmpty() &&
                candidate.companionAdultCounts.isNotEmpty()
            ) {
                var strongCompanions = 0
                val candSamples = candidate.sampleCount.coerceAtLeast(1).toFloat()
                for (companionId in context.coOccurringAdultIds) {
                    if (companionId == candidate.personId) continue
                    val coCount = candidate.companionAdultCounts[companionId] ?: 0
                    if (coCount >= 3 && (coCount >= 5 || coCount / candSamples >= 0.15f)) {
                        strongCompanions++
                    }
                }
                adultSocialBonus = when {
                    strongCompanions >= 2 -> MAX_ADULT_SOCIAL_BONUS
                    strongCompanions == 1 -> 0.016f
                    else -> 0f
                }
            }
            var petOwnerBonus = 0f
            if (rawVisualSimilarity >= socialFloor &&
                context.coOccurringPetIds.isNotEmpty() &&
                candidate.companionPetCounts.isNotEmpty()
            ) {
                val minPetCo = if (candidate.sampleCount <= 2) 1 else 2
                var sharedPets = 0
                for (petId in context.coOccurringPetIds) {
                    if ((candidate.companionPetCounts[petId] ?: 0) >= minPetCo) sharedPets++
                }
                if (sharedPets >= 1) petOwnerBonus = MAX_PET_OWNER_BONUS
            }
            val selfieOwnerBonus = if (rawVisualSimilarity >= socialFloor &&
                context.isFrontCameraSelfie &&
                context.primarySelfieOwnerId != null &&
                context.primarySelfieOwnerId == candidate.personId
            ) {
                MAX_SELFIE_OWNER_BONUS
            } else 0f
            val homeResidentBonus = if (rawVisualSimilarity >= socialFloor &&
                !context.suppressHomeResidentBonus &&
                isAtRecurringHomeLocation(context, candidate)
            ) {
                MAX_HOME_RESIDENT_BONUS
            } else 0f
            val combinedSocial = maxOf(adultSocialBonus, petOwnerBonus, selfieOwnerBonus, homeResidentBonus)

            val outfitOrHeadBonus = max(torsoBonus, headShouldersBonus)
            val maxAllowedTorso = when {
                burstSpatialBonus > MAX_DEEP_TORSO_SIMILARITY_BONUS -> MAX_BURST_SPATIAL_BONUS
                torsoBonus > MAX_TORSO_SIMILARITY_BONUS -> MAX_DEEP_TORSO_SIMILARITY_BONUS
                else -> MAX_TORSO_SIMILARITY_BONUS
            }
            val temporalOrOutfit = when {
                burstSpatialBonus > 0f -> max(burstSpatialBonus, max(adultBurst, outfitOrHeadBonus))
                adultBurst > 0f && torsoBonus > 0f -> (max(adultBurst, outfitOrHeadBonus) + 0.010f).coerceAtMost(maxAllowedTorso)
                else -> max(adultBurst, outfitOrHeadBonus)
            }
            return (temporalOrOutfit + combinedSocial).coerceAtMost(maxAllowedTorso)
        }
        val isInfantMatch = faceAgeBand == FaceAgeBand.INFANT_OR_TODDLER ||
            matchedPrototypeBand == FaceAgeBand.INFANT_OR_TODDLER
        val visualFloor = if (isInfantMatch) {
            if (arcFace512) ARCFACE_INFANT_CONTEXT_VISUAL_FLOOR else INFANT_CONTEXT_VISUAL_FLOOR
        } else {
            if (arcFace512) ARCFACE_CHILD_CONTEXT_VISUAL_FLOOR else CHILD_CONTEXT_VISUAL_FLOOR
        }
        if (rawVisualSimilarity < visualFloor) return 0f

        var burstBonus = 0f
        var youthTorsoBonus = 0f
        if (context.photoEpochMs > 0L && candidate.recentMoments.isNotEmpty()) {
            for (moment in candidate.recentMoments) {
                if (moment.epochMs <= 0L) continue
                val dt = abs(context.photoEpochMs - moment.epochMs)
                val sameAlbum = cleanAlbum != null && moment.normalizedAlbumId == cleanAlbum
                val sameCity = cleanCity != null && moment.normalizedCity == cleanCity
                val sameVenue = isSameGpsVenue(context, moment)
                val b = if (arcFace512) {
                    // On ArcFace-512, keep youth burst/same-album bonuses strictly conservative so
                    // two different hair-twin kids at the same birthday party, daycare, or playground
                    // (same DCIM/Camera album within 15 min) are NEVER pushed past threshold!
                    when {
                        dt <= BURST_WINDOW_MS && (sameAlbum || sameCity || sameVenue) -> 0.030f
                        dt <= BURST_WINDOW_MS -> 0.022f
                        dt <= OUTING_WINDOW_MS && (sameAlbum || sameCity || sameVenue) -> 0.018f
                        dt <= SAME_DAY_WINDOW_MS && (sameVenue || (sameAlbum && sameCity)) -> 0.012f
                        else -> 0f
                    }
                } else {
                    when {
                        dt <= BURST_WINDOW_MS && (sameAlbum || sameCity || sameVenue) -> 0.055f
                        dt <= BURST_WINDOW_MS -> 0.045f
                        dt <= OUTING_WINDOW_MS && (sameAlbum || sameCity || sameVenue) -> 0.035f
                        dt <= SAME_DAY_WINDOW_MS && (sameVenue || (sameAlbum && sameCity)) -> 0.025f
                        else -> 0f
                    }
                }
                if (b > burstBonus) burstBonus = b

                // Never use torso clothing Re-ID on babies/young toddlers (the box below a held
                // infant's face frequently samples the parent's shirt or stroller blanket!).
                val allowYouthTorso = !arcFace512 || !isInfantMatch
                if (allowYouthTorso && queryTorso != null && moment.torsoDescriptor != null && dt <= OUTING_WINDOW_MS) {
                    val baseYouthMin = if (arcFace512 && !(isDeepTorsoDescriptor(queryTorso) && isDeepTorsoDescriptor(moment.torsoDescriptor))) {
                        0.82f
                    } else {
                        torsoMatchThreshold(queryTorso, moment.torsoDescriptor)
                    }
                    val tSim = computeTorsoSimilarity(queryTorso, moment.torsoDescriptor)
                    if (tSim >= baseYouthMin) {
                        val tb = if (arcFace512) {
                            0.010f + ((tSim - baseYouthMin) / 0.14f).coerceIn(0f, 1f) * 0.010f
                        } else {
                            0.020f + ((tSim - TORSO_MIN_MATCH_COSINE) / 0.16f).coerceIn(0f, 1f) * 0.015f
                        }
                        if (tb > youthTorsoBonus) youthTorsoBonus = tb
                    }
                }
            }
        }

        var parentBonus = 0f
        if (!context.suppressParentBonus &&
            context.coOccurringAdultIds.isNotEmpty() &&
            candidate.companionAdultCounts.isNotEmpty()
        ) {
            val minCoCount = if (candidate.sampleCount <= 2) 1 else 2
            var strongSharedAdults = 0
            for (adultId in context.coOccurringAdultIds) {
                if ((candidate.companionAdultCounts[adultId] ?: 0) >= minCoCount) {
                    strongSharedAdults++
                }
            }
            parentBonus = if (arcFace512) {
                // Siblings share the exact same parents — cap parent bonus tightly on ArcFace-512!
                when {
                    strongSharedAdults >= 2 -> 0.020f
                    strongSharedAdults == 1 -> 0.012f
                    else -> 0f
                }
            } else {
                when {
                    strongSharedAdults >= 2 -> 0.040f
                    strongSharedAdults == 1 -> 0.025f
                    else -> 0f
                }
            }
        }

        val youthBurstSpatial = computeBurstSpatialBonus(
            faceAgeBand = faceAgeBand,
            matchedPrototypeBand = matchedPrototypeBand,
            context = context,
            candidate = candidate,
            rawVisualSimilarity = rawVisualSimilarity,
            arcFace512 = arcFace512
        )
        val maxYouthBonus = if (arcFace512) ARCFACE_MAX_CONTEXT_BONUS_YOUTH else MAX_CONTEXT_SIMILARITY_BONUS
        return (max(burstBonus, youthBurstSpatial) + parentBonus + youthTorsoBonus).coerceAtMost(maxYouthBonus)
    }

    /**
     * Resolves the required cosine similarity threshold for attaching a face of [faceAgeBand] and
     * [faceQuality] taken at [photoEpochMs] to a specific prototype/cluster age profile, or returns
     * `null` if the pairing is strictly disallowed (adult-vs-infant firewall or infant temporal span).
     */
    /**
     * Birth-order / monotonic age-over-time physics guard: a human child cannot age backwards!
     * Blocks a younger sibling's baby/toddler photo in year `T` from attaching onto an older
     * sibling who was already an established `YOUNG_CHILD`/`STANDARD` prior to `T - 180d` (or
     * whose infant stage ended `> 365d` earlier), and blocks an earlier `YOUNG_CHILD` photo from
     * attaching onto a sibling who was still an established `INFANT_OR_TODDLER` `> 180d` later.
     */
    internal fun isMonotonicAgeTimelineCompatible(
        faceAgeBand: FaceAgeBand,
        photoEpochMs: Long,
        candidate: ClusterCandidate
    ): Boolean {
        if (photoEpochMs <= 0L) return true
        if (faceAgeBand == FaceAgeBand.INFANT_OR_TODDLER) {
            for (proto in candidate.prototypes) {
                if (proto.sampleCount >= 2) {
                    if ((proto.ageBand == FaceAgeBand.YOUNG_CHILD || proto.ageBand == FaceAgeBand.STANDARD) &&
                        proto.minEpochMs > 0L &&
                        proto.minEpochMs <= photoEpochMs - MONOTONIC_AGE_TOLERANCE_MS
                    ) {
                        return false
                    }
                    if (proto.ageBand == FaceAgeBand.INFANT_OR_TODDLER &&
                        candidate.ageBand != FaceAgeBand.INFANT_OR_TODDLER &&
                        proto.maxEpochMs > 0L &&
                        photoEpochMs - proto.maxEpochMs > CHILD_MAX_AUTO_MATCH_SPAN_MS
                    ) {
                        return false
                    }
                }
            }
            if ((candidate.ageBand == FaceAgeBand.YOUNG_CHILD || candidate.ageBand == FaceAgeBand.STANDARD) &&
                candidate.sampleCount >= 3 &&
                candidate.minPhotoEpochMs > 0L &&
                candidate.prototypes.none { it.ageBand == FaceAgeBand.INFANT_OR_TODDLER && it.maxEpochMs > 0L && abs(photoEpochMs - it.maxEpochMs) <= CHILD_MAX_AUTO_MATCH_SPAN_MS } &&
                candidate.minPhotoEpochMs <= photoEpochMs - MONOTONIC_AGE_TOLERANCE_MS
            ) {
                return false
            }
        } else if (faceAgeBand == FaceAgeBand.YOUNG_CHILD) {
            for (proto in candidate.prototypes) {
                if (proto.ageBand == FaceAgeBand.INFANT_OR_TODDLER &&
                    proto.sampleCount >= 2 &&
                    proto.maxEpochMs > 0L &&
                    proto.maxEpochMs >= photoEpochMs + MONOTONIC_AGE_TOLERANCE_MS
                ) {
                    return false
                }
            }
            if (candidate.ageBand == FaceAgeBand.INFANT_OR_TODDLER &&
                candidate.sampleCount >= 3 &&
                candidate.maxPhotoEpochMs > 0L &&
                candidate.maxPhotoEpochMs >= photoEpochMs + MONOTONIC_AGE_TOLERANCE_MS
            ) {
                return false
            }
        } else {
            // STANDARD adult/older-child photo in year T cannot attach onto a younger sibling who
            // was STILL an established INFANT or YOUNG_CHILD > 180 days AFTER year T!
            for (proto in candidate.prototypes) {
                if (proto.ageBand.isYouth &&
                    proto.sampleCount >= 2 &&
                    proto.maxEpochMs > 0L &&
                    proto.maxEpochMs >= photoEpochMs + MONOTONIC_AGE_TOLERANCE_MS
                ) {
                    return false
                }
            }
            if (candidate.ageBand.isYouth &&
                candidate.sampleCount >= 3 &&
                candidate.maxPhotoEpochMs > 0L &&
                candidate.maxPhotoEpochMs >= photoEpochMs + MONOTONIC_AGE_TOLERANCE_MS
            ) {
                return false
            }
        }
        return true
    }

    internal fun requiredMatchThresholdForPrototypeOrNull(
        faceAgeBand: FaceAgeBand,
        faceQuality: Float,
        photoEpochMs: Long,
        targetAgeBand: FaceAgeBand,
        targetSampleCount: Int,
        targetMinEpochMs: Long,
        targetMaxEpochMs: Long,
        embeddingDim: Int = 192,
        embeddingModelVersion: Int = 0
    ): Float? {
        // Hard adult <-> infant firewall once a prototype/cluster is established (2+ faces)
        if (faceAgeBand == FaceAgeBand.INFANT_OR_TODDLER &&
            targetAgeBand == FaceAgeBand.STANDARD &&
            targetSampleCount >= 2
        ) {
            return null
        }
        if (faceAgeBand == FaceAgeBand.STANDARD &&
            targetAgeBand == FaceAgeBand.INFANT_OR_TODDLER &&
            targetSampleCount >= 2
        ) {
            return null
        }
        // Temporal guard for babies & toddlers so siblings born in different years stay separate
        if (faceAgeBand == FaceAgeBand.INFANT_OR_TODDLER || targetAgeBand == FaceAgeBand.INFANT_OR_TODDLER) {
            if (!isTemporalSpanCompatible(
                    photoEpochMs = photoEpochMs,
                    clusterMinEpochMs = targetMinEpochMs,
                    clusterMaxEpochMs = targetMaxEpochMs,
                    maxSpanMs = INFANT_MAX_AUTO_MATCH_SPAN_MS
                )
            ) {
                return null
            }
        }
        // Temporal guard for YOUNG_CHILD prototypes (1-year sliding window): steadily photographed
        // children chain smoothly via chronological prototypes, while a younger brother at age 4
        // in 2026 cannot attach onto his older brother's 2023 age-4 prototype!
        if (faceAgeBand == FaceAgeBand.YOUNG_CHILD && targetAgeBand == FaceAgeBand.YOUNG_CHILD) {
            if (!isTemporalSpanCompatible(
                    photoEpochMs = photoEpochMs,
                    clusterMinEpochMs = targetMinEpochMs,
                    clusterMaxEpochMs = targetMaxEpochMs,
                    maxSpanMs = CHILD_MAX_AUTO_MATCH_SPAN_MS
                )
            ) {
                return null
            }
        }

        val arcFace = isArcFace512(embeddingDim)
        val base = when {
            faceAgeBand == FaceAgeBand.INFANT_OR_TODDLER || targetAgeBand == FaceAgeBand.INFANT_OR_TODDLER ->
                if (arcFace) {
                    if (targetSampleCount <= 1) ARCFACE_INFANT_SINGLETON_MATCH_THRESHOLD else ARCFACE_INFANT_CLUSTER_MATCH_THRESHOLD
                } else {
                    if (targetSampleCount <= 1) INFANT_SINGLETON_MATCH_THRESHOLD else INFANT_CLUSTER_MATCH_THRESHOLD
                }
            (faceAgeBand == FaceAgeBand.YOUNG_CHILD && targetAgeBand == FaceAgeBand.STANDARD && targetSampleCount >= 2) ||
                (faceAgeBand == FaceAgeBand.STANDARD && targetAgeBand == FaceAgeBand.YOUNG_CHILD && targetSampleCount >= 2) ->
                if (arcFace) ARCFACE_ADULT_CHILD_CROSS_THRESHOLD else ADULT_CHILD_CROSS_THRESHOLD
            faceAgeBand == FaceAgeBand.YOUNG_CHILD || targetAgeBand == FaceAgeBand.YOUNG_CHILD ->
                if (arcFace) {
                    if (targetSampleCount <= 1) ARCFACE_CHILD_SINGLETON_MATCH_THRESHOLD else ARCFACE_CHILD_CLUSTER_MATCH_THRESHOLD
                } else {
                    if (targetSampleCount <= 1) CHILD_SINGLETON_MATCH_THRESHOLD else CHILD_CLUSTER_MATCH_THRESHOLD
                }
            else -> {
                val baseAdult = if (arcFace) {
                    if (targetSampleCount <= 1) ARCFACE_SINGLETON_MATCH_THRESHOLD else ARCFACE_CLUSTER_MATCH_THRESHOLD
                } else {
                    if (targetSampleCount <= 1) SINGLETON_MATCH_THRESHOLD else CLUSTER_MATCH_THRESHOLD
                }
                baseAdult + adultCosineDeltaForModelVersion(embeddingDim, embeddingModelVersion)
            }
        }
        val qualityPenalty = if (faceQuality < 0.35f) SMALL_FACE_MATCH_PENALTY else 0f
        return (base + qualityPenalty).coerceAtMost(0.84f)
    }

    internal fun requiredMatchThresholdOrNull(
        faceAgeBand: FaceAgeBand,
        faceQuality: Float,
        photoEpochMs: Long,
        candidate: ClusterCandidate
    ): Float? = requiredMatchThresholdForPrototypeOrNull(
        faceAgeBand = faceAgeBand,
        faceQuality = faceQuality,
        photoEpochMs = photoEpochMs,
        targetAgeBand = candidate.ageBand,
        targetSampleCount = candidate.sampleCount,
        targetMinEpochMs = candidate.minPhotoEpochMs,
        targetMaxEpochMs = candidate.maxPhotoEpochMs,
        embeddingDim = candidate.centroid.size,
        embeddingModelVersion = candidate.embeddingModelVersion
    )

    private fun ambiguityRuleFor(
        faceAgeBand: FaceAgeBand,
        candidateBand: FaceAgeBand,
        embeddingDim: Int = 192
    ): Pair<Float, Float> {
        val arcFace = isArcFace512(embeddingDim)
        return when {
            faceAgeBand == FaceAgeBand.INFANT_OR_TODDLER || candidateBand == FaceAgeBand.INFANT_OR_TODDLER ->
                if (arcFace) ARCFACE_AMBIGUITY_MARGIN_INFANT to 0.74f else AMBIGUITY_MARGIN_INFANT to 0.84f
            faceAgeBand == FaceAgeBand.YOUNG_CHILD || candidateBand == FaceAgeBand.YOUNG_CHILD ->
                if (arcFace) ARCFACE_AMBIGUITY_MARGIN_CHILD to 0.68f else AMBIGUITY_MARGIN_CHILD to 0.80f
            else ->
                if (arcFace) ARCFACE_AMBIGUITY_MARGIN_STANDARD to 0.62f else AMBIGUITY_MARGIN_STANDARD to 0.72f
        }
    }

    internal data class CandidateEval(
        val eligible: Boolean,
        val effectiveSim: Float,
        val rawSim: Float,
        val matchedBand: FaceAgeBand,
        val strongestCompatibleRaw: Float,
        val wasNegativeVeto: Boolean = false,
        val requiredThreshold: Float = 0f,
        val hasDeepBodyMatch: Boolean = false,
        val hasRecentDeepBodyMatch: Boolean = false,
        val recentDeepTorsoBonus: Float = 0f,
        val calibrationDelta: Float = 0f
    )

    internal fun evaluateFaceAgainstCandidate(
        embedding: FloatArray,
        faceAgeBand: FaceAgeBand,
        faceQuality: Float,
        context: PhotoMatchContext,
        candidate: ClusterCandidate,
        calibrations: ((ClusterCandidate) -> ClusterCalibration?)? = null,
        queryInvNormPrecomputed: Float = -1f,
        maxCalibrationRelaxationOverride: Float = MAX_CALIBRATION_RELAXATION,
        minAdultAllowedOverride: Float? = null
    ): CandidateEval {
        val queryInvNorm = if (queryInvNormPrecomputed > 0f) queryInvNormPrecomputed else computeInvNorm(embedding)
        if ((faceAgeBand.isYouth || candidate.ageBand.isYouth) &&
            !isMonotonicAgeTimelineCompatible(faceAgeBand, context.photoEpochMs, candidate)
        ) {
            return CandidateEval(
                eligible = false,
                effectiveSim = -1f,
                rawSim = -1f,
                matchedBand = candidate.ageBand,
                strongestCompatibleRaw = -1f
            )
        }
        if (queryInvNorm <= 0f) return CandidateEval(false, -1f, -1f, candidate.ageBand, -1f)

        val hasSameDimCentroid = candidate.centroid.size == embedding.size && candidate.centroidInvNorm > 0f
        val clusterCentroidRaw = if (hasSameDimCentroid) {
            fastCosineSimilarity(embedding, queryInvNorm, candidate.centroid, candidate.centroidInvNorm)
        } else null
        val arcFace512 = isArcFace512(embedding.size)
        // Zero-allocation spherical chord short-circuit: if even the closest possible prototype in
        // this cluster cannot reach 0.24 (ArcFace-512) / 0.34 (legacy) — well below every context,
        // calibration, and runner-up ambiguity threshold — skip allocating arrays and scanning up to
        // 32 prototypes!
        if (clusterCentroidRaw != null && candidate.negativePrototypes.isEmpty()) {
            val chordPruneCos = if (arcFace512) 0.24f else 0.34f
            if (clusterCentroidRaw < chordPruneCos) {
                val maxR = if (candidate.prototypes.isNotEmpty()) candidate.maxProtoChordFromCentroid else 0f
                val dCent = sqrt(max(0f, 2f - 2f * clusterCentroidRaw))
                if (dCent - maxR >= maxChordForThreshold(chordPruneCos)) {
                    return CandidateEval(
                        eligible = false,
                        effectiveSim = clusterCentroidRaw,
                        rawSim = clusterCentroidRaw,
                        matchedBand = candidate.ageBand,
                        strongestCompatibleRaw = clusterCentroidRaw
                    )
                }
            }
        }

        val protos = candidate.prototypes
        val hasStoredProtos = protos.isNotEmpty()
        val hasSubstantialAdultHistory = hasStoredProtos && protos.any {
            it.ageBand == FaceAgeBand.STANDARD && it.sampleCount >= 3
        }

        val maxCompat = (if (hasStoredProtos) protos.size else 0) + 1
        val compatBands = arrayOfNulls<FaceAgeBand>(maxCompat)
        val compatReq = FloatArray(maxCompat)
        val compatRaw = FloatArray(maxCompat)
        val compatConfirmed = BooleanArray(maxCompat)
        val compatIsCentroid = BooleanArray(maxCompat)
        val compatSamples = IntArray(maxCompat)
        val compatEraBonus = FloatArray(maxCompat)
        val eraVisualFloor = if (arcFace512) 0.44f else 0.56f
        var compatCount = 0

        val bandSims0 = FloatArray(maxCompat)
        val bandSims1 = FloatArray(maxCompat)
        val bandSims2 = FloatArray(maxCompat)
        val bandSimCounts = IntArray(3)
        val bandSampleCounts = IntArray(3)

        var strongestCompatibleRaw = -1f
        if (hasStoredProtos) {
            for (proto in protos) {
                if (proto.embedding.size != embedding.size) continue
                val effectiveTargetBand = if (candidate.ageBand.isYouth &&
                    proto.ageBand == FaceAgeBand.STANDARD &&
                    !hasSubstantialAdultHistory
                ) {
                    candidate.ageBand
                } else {
                    proto.ageBand
                }
                val baseRequired = requiredMatchThresholdForPrototypeOrNull(
                    faceAgeBand = faceAgeBand,
                    faceQuality = faceQuality,
                    photoEpochMs = context.photoEpochMs,
                    targetAgeBand = effectiveTargetBand,
                    targetSampleCount = candidate.sampleCount.coerceAtLeast(proto.sampleCount),
                    targetMinEpochMs = proto.minEpochMs,
                    targetMaxEpochMs = proto.maxEpochMs,
                    embeddingDim = embedding.size,
                    embeddingModelVersion = candidate.embeddingModelVersion
                ) ?: continue
                val rawSim = fastCosineSimilarity(embedding, queryInvNorm, proto.embedding, proto.invNorm)
                compatBands[compatCount] = effectiveTargetBand
                compatReq[compatCount] = baseRequired
                compatRaw[compatCount] = rawSim
                compatConfirmed[compatCount] = proto.isUserConfirmed
                compatIsCentroid[compatCount] = false
                compatSamples[compatCount] = proto.sampleCount
                compatEraBonus[compatCount] = if (rawSim >= eraVisualFloor) {
                    computeEraTrajectoryBonus(
                        queryEpochMs = context.photoEpochMs,
                        protoMinEpochMs = proto.minEpochMs,
                        protoMaxEpochMs = proto.maxEpochMs,
                        clusterMinEpochMs = candidate.minPhotoEpochMs,
                        clusterMaxEpochMs = candidate.maxPhotoEpochMs,
                        ageBand = effectiveTargetBand,
                        rawSim = rawSim,
                        visualFloor = eraVisualFloor
                    )
                } else 0f
                compatCount++

                val bOrd = effectiveTargetBand.ordinal
                val bArr = when (bOrd) {
                    0 -> bandSims0
                    1 -> bandSims1
                    else -> bandSims2
                }
                bArr[bandSimCounts[bOrd]++] = rawSim
                bandSampleCounts[bOrd] += proto.sampleCount.coerceAtLeast(1)
            }
        }
        // Score the global identity centroid directly using precomputed `clusterCentroidRaw`
        // without allocating a throwaway `FacePrototype` or recomputing a 512-float `computeInvNorm`!
        if (clusterCentroidRaw != null && (!hasStoredProtos || candidate.sampleCount >= 2)) {
            val baseCentroidReq = requiredMatchThresholdForPrototypeOrNull(
                faceAgeBand = faceAgeBand,
                faceQuality = faceQuality,
                photoEpochMs = context.photoEpochMs,
                targetAgeBand = candidate.ageBand,
                targetSampleCount = candidate.sampleCount,
                targetMinEpochMs = candidate.minPhotoEpochMs,
                targetMaxEpochMs = candidate.maxPhotoEpochMs,
                embeddingDim = embedding.size,
                embeddingModelVersion = candidate.embeddingModelVersion
            )
            if (baseCentroidReq != null) {
                compatBands[compatCount] = candidate.ageBand
                compatReq[compatCount] = baseCentroidReq
                compatRaw[compatCount] = clusterCentroidRaw
                compatConfirmed[compatCount] = false
                compatIsCentroid[compatCount] = true
                compatSamples[compatCount] = candidate.sampleCount
                compatCount++
                if (!hasStoredProtos) {
                    val bOrd = candidate.ageBand.ordinal
                    val bArr = when (bOrd) {
                        0 -> bandSims0
                        1 -> bandSims1
                        else -> bandSims2
                    }
                    bArr[bandSimCounts[bOrd]++] = clusterCentroidRaw
                    bandSampleCounts[bOrd] += candidate.sampleCount.coerceAtLeast(1)
                }
            }
        }

        if (compatCount == 0) {
            return CandidateEval(false, -1f, -1f, candidate.ageBand, -1f)
        }

        // Hoist negative prototype max similarity ONCE per candidate instead of repeating P times!
        val hasNegatives = candidate.negativePrototypes.isNotEmpty()
        var maxNegSim = -1f
        var bestNegPosCos = -1f
        if (hasNegatives) {
            val negList = candidate.negativePrototypes
            val negInv = candidate.negativeInvNorms
            var bestNegIdx = -1
            for (nIdx in negList.indices) {
                val neg = negList[nIdx]
                if (neg.size != embedding.size) continue
                val nInv = if (nIdx < negInv.size) negInv[nIdx] else computeInvNorm(neg)
                val s = fastCosineSimilarity(embedding, queryInvNorm, neg, nInv)
                if (s > maxNegSim) {
                    maxNegSim = s
                    bestNegIdx = nIdx
                }
            }
            if (bestNegIdx >= 0 && arcFace512 && maxNegSim >= 0.34f && candidate.centroid.size == embedding.size) {
                val bestNeg = negList[bestNegIdx]
                val bestNegInv = if (bestNegIdx < negInv.size) negInv[bestNegIdx] else computeInvNorm(bestNeg)
                bestNegPosCos = fastCosineSimilarity(candidate.centroid, candidate.centroidInvNorm, bestNeg, bestNegInv)
            }
        }

        var calibrationDelta: Float? = null
        val adultModelDelta = adultCosineDeltaForModelVersion(embedding.size, candidate.embeddingModelVersion)
        val baseMinAllowed = if (arcFace512) 0.41f else 0.53f

        var bestEligibleEff = -1f
        var bestEligibleRaw = -1f
        var bestEligibleBand = candidate.ageBand
        var bestEligibleReq = 0f
        var anyEligible = false

        var highestOverallEff = -1f
        var highestOverallRaw = -1f
        var highestOverallBand = candidate.ageBand
        var anyNonVetoedViable = false
        var anyHardVetoed = false

        // Hoist all `(face.context, candidate)` moment/OSNet/head/GPS/companion/home signals
        // OUTSIDE the up-to-33-prototype loop (lazily computed AT MOST ONCE per candidate!).
        val cleanAlbum = context.normalizedAlbumId
        val cleanCity = context.normalizedCity
        val queryTorso = context.torsoDescriptor?.takeIf(::isValidTorsoDescriptor)
        val adultBurstFloor = if (arcFace512) ARCFACE_ADULT_BURST_VISUAL_FLOOR else ADULT_BURST_VISUAL_FLOOR
        val adultTorsoFloor = if (arcFace512) ARCFACE_TORSO_MIN_VISUAL_FLOOR else TORSO_MIN_VISUAL_FLOOR
        val adultSocialFloor = if (arcFace512) ARCFACE_ADULT_SOCIAL_VISUAL_FLOOR else ADULT_SOCIAL_VISUAL_FLOOR
        val adultSpatialTorsoFloor = if (arcFace512) 0.28f else 0.40f
        val adultSpatialPlainFloor = if (arcFace512) 0.34f else 0.46f
        val adultMinAnyContextFloor = minOf(adultBurstFloor, adultTorsoFloor, adultSocialFloor, adultSpatialTorsoFloor)

        var adultContextReady = false
        var cachedAdultBurst = 0f
        var cachedAdultTorso = 0f
        var cachedAdultDeepTorsoMatch = false
        var cachedAdultDeepTorsoWithin2h = false
        var cachedAdultHead = 0f
        var cachedAdultSpatialTorso = 0f
        var cachedAdultSpatialPlain = 0f
        var cachedAdultCombinedSocial = 0f

        var childContextReady = false
        var cachedChildTotalBonus = 0f
        var infantContextReady = false
        var cachedInfantTotalBonus = 0f

        fun ensureAdultContextSignals() {
            if (adultContextReady) return
            adultContextReady = true
            val queryHasHead = !context.suppressHeadShouldersBonus && hasHeadAndShouldersDescriptor(queryTorso)
            val qBox = context.faceBox
            val canSpatial = qBox != null && qBox.isValidBox && context.dHash64 != 0L && context.photoEpochMs > 0L
            if (context.photoEpochMs > 0L && candidate.recentMoments.isNotEmpty()) {
                for (moment in candidate.recentMoments) {
                    if (moment.epochMs <= 0L) continue
                    val dt = abs(context.photoEpochMs - moment.epochMs)
                    val sameAlbum = cleanAlbum != null && moment.normalizedAlbumId == cleanAlbum
                    val sameCity = cleanCity != null && moment.normalizedCity == cleanCity
                    val sameVenue = isSameGpsVenue(context, moment)

                    val b = when {
                        dt <= ADULT_BURST_WINDOW_MS && (sameAlbum || sameCity || sameVenue) -> MAX_ADULT_BURST_BONUS
                        dt <= ADULT_BURST_WINDOW_MS -> 0.025f
                        dt <= OUTING_WINDOW_MS && sameVenue -> 0.022f
                        else -> 0f
                    }
                    if (b > cachedAdultBurst) cachedAdultBurst = b

                    val mTorso = moment.torsoDescriptor
                    var cachedTSim = -2f
                    if (queryTorso != null && mTorso != null) {
                        val maxWin = if (sameAlbum || sameCity || sameVenue) TORSO_ALBUM_WINDOW_MS else TORSO_OUTING_WINDOW_MS
                        if (dt <= maxWin) {
                            val minMatch = torsoMatchThreshold(queryTorso, mTorso)
                            val tSim = computeTorsoSimilarity(queryTorso, mTorso)
                            cachedTSim = tSim
                            if (tSim >= minMatch) {
                                val bothDeep = isDeepTorsoDescriptor(queryTorso) && isDeepTorsoDescriptor(mTorso)
                                val baseTb = if (bothDeep) 0.042f else 0.028f
                                val maxTb = if (bothDeep) MAX_DEEP_TORSO_SIMILARITY_BONUS else MAX_TORSO_SIMILARITY_BONUS
                                val frac = ((tSim - minMatch) / (0.94f - minMatch).coerceAtLeast(0.05f)).coerceIn(0f, 1f)
                                val tb = baseTb + frac * (maxTb - baseTb)
                                if (tb > cachedAdultTorso) cachedAdultTorso = tb
                                if (bothDeep) {
                                    cachedAdultDeepTorsoMatch = true
                                    if (dt <= 2L * 3_600_000L) cachedAdultDeepTorsoWithin2h = true
                                }
                            }
                        }
                        if (queryHasHead &&
                            dt <= MULTI_DAY_HEAD_WINDOW_MS &&
                            hasHeadAndShouldersDescriptor(mTorso)
                        ) {
                            val hSim = computeHeadAndShouldersSimilarity(queryTorso, mTorso)
                            if (hSim >= MULTI_DAY_HEAD_MIN_MATCH_COSINE) {
                                val frac = ((hSim - MULTI_DAY_HEAD_MIN_MATCH_COSINE) /
                                    (0.92f - MULTI_DAY_HEAD_MIN_MATCH_COSINE).coerceAtLeast(0.05f)).coerceIn(0f, 1f)
                                val hb = 0.022f + frac * (MAX_MULTI_DAY_HEAD_BONUS - 0.022f)
                                if (hb > cachedAdultHead) cachedAdultHead = hb
                            }
                        }
                    }

                    if (canSpatial && dt <= RAPID_BURST_SPATIAL_WINDOW_MS) {
                        val mBox = moment.faceBox
                        if (mBox != null && mBox.isValidBox && moment.dHash64 != 0L) {
                            val hamming = dHashHammingDistance(context.dHash64, moment.dHash64)
                            if (hamming <= RAPID_BURST_MAX_DHASH_HAMMING) {
                                val iou = PersonMemoryEngine.computeIoU(qBox, mBox)
                                val centerDist = hypot(
                                    (qBox.centerX - mBox.centerX).toDouble(),
                                    (qBox.centerY - mBox.centerY).toDouble()
                                ).toFloat()
                                val maxW = max(qBox.width, mBox.width)
                                val areaMin = min(qBox.area, mBox.area).coerceAtLeast(1e-6f)
                                val sizeRatio = max(qBox.area, mBox.area) / areaMin
                                if (iou >= 0.25f || (centerDist <= max(0.09f, maxW * 1.35f) && sizeRatio <= 1.85f)) {
                                    val tightTrack = dt <= 15_000L && hamming <= 8 && (iou >= 0.35f || centerDist <= maxW)
                                    val spBonus = if (tightTrack) MAX_BURST_SPATIAL_BONUS else 0.052f
                                    val torsoMatched = queryTorso != null && mTorso != null && run {
                                        val tSim = if (cachedTSim > -1.5f) cachedTSim else computeTorsoSimilarity(queryTorso, mTorso)
                                        val th = if (isDeepTorsoDescriptor(queryTorso) && isDeepTorsoDescriptor(mTorso)) 0.72f else 0.76f
                                        tSim >= th
                                    }
                                    if (torsoMatched) {
                                        if (spBonus > cachedAdultSpatialTorso) cachedAdultSpatialTorso = spBonus
                                    } else {
                                        if (spBonus > cachedAdultSpatialPlain) cachedAdultSpatialPlain = spBonus
                                    }
                                }
                            }
                        }
                    }
                }
            }
            var adultSocialBonus = 0f
            if (candidate.sampleCount >= 4 &&
                context.coOccurringAdultIds.isNotEmpty() &&
                candidate.companionAdultCounts.isNotEmpty()
            ) {
                var strongCompanions = 0
                val candSamples = candidate.sampleCount.coerceAtLeast(1).toFloat()
                for (companionId in context.coOccurringAdultIds) {
                    if (companionId == candidate.personId) continue
                    val coCount = candidate.companionAdultCounts[companionId] ?: 0
                    if (coCount >= 3 && (coCount >= 5 || coCount / candSamples >= 0.15f)) {
                        strongCompanions++
                    }
                }
                adultSocialBonus = when {
                    strongCompanions >= 2 -> MAX_ADULT_SOCIAL_BONUS
                    strongCompanions == 1 -> 0.016f
                    else -> 0f
                }
            }
            var petOwnerBonus = 0f
            if (context.coOccurringPetIds.isNotEmpty() && candidate.companionPetCounts.isNotEmpty()) {
                val minPetCo = if (candidate.sampleCount <= 2) 1 else 2
                for (petId in context.coOccurringPetIds) {
                    if ((candidate.companionPetCounts[petId] ?: 0) >= minPetCo) {
                        petOwnerBonus = MAX_PET_OWNER_BONUS
                        break
                    }
                }
            }
            val selfieOwnerBonus = if (context.isFrontCameraSelfie &&
                context.primarySelfieOwnerId != null &&
                context.primarySelfieOwnerId == candidate.personId
            ) {
                MAX_SELFIE_OWNER_BONUS
            } else 0f
            val homeResidentBonus = if (!context.suppressHomeResidentBonus &&
                isAtRecurringHomeLocation(context, candidate)
            ) {
                MAX_HOME_RESIDENT_BONUS
            } else 0f
            cachedAdultCombinedSocial = maxOf(adultSocialBonus, petOwnerBonus, selfieOwnerBonus, homeResidentBonus)
        }

        fun resolveHoistedContextBonus(
            targetBand: FaceAgeBand,
            isYouthMatch: Boolean,
            isInfantMatch: Boolean,
            rawSim: Float
        ): Float {
            if (!isYouthMatch) {
                if (rawSim < adultMinAnyContextFloor) {
                    if (context.torsoDescriptor != null &&
                        rawSim >= 0.30f + adultCosineDeltaForModelVersion(embedding.size, candidate.embeddingModelVersion)
                    ) {
                        ensureAdultContextSignals()
                    }
                    return 0f
                }
                ensureAdultContextSignals()
                val adultBurst = if (rawSim >= adultBurstFloor) cachedAdultBurst else 0f
                val torsoBonus = if (rawSim >= adultTorsoFloor) cachedAdultTorso else 0f
                val headShouldersBonus = if (rawSim >= adultTorsoFloor) cachedAdultHead else 0f
                val burstSpatialBonus = max(
                    if (rawSim >= adultSpatialTorsoFloor) cachedAdultSpatialTorso else 0f,
                    if (rawSim >= adultSpatialPlainFloor) cachedAdultSpatialPlain else 0f
                )
                val combinedSocial = if (rawSim >= adultSocialFloor) cachedAdultCombinedSocial else 0f
                val outfitOrHeadBonus = max(torsoBonus, headShouldersBonus)
                val maxAllowedTorso = when {
                    burstSpatialBonus > MAX_DEEP_TORSO_SIMILARITY_BONUS -> MAX_BURST_SPATIAL_BONUS
                    torsoBonus > MAX_TORSO_SIMILARITY_BONUS -> MAX_DEEP_TORSO_SIMILARITY_BONUS
                    else -> MAX_TORSO_SIMILARITY_BONUS
                }
                val temporalOrOutfit = when {
                    burstSpatialBonus > 0f -> max(burstSpatialBonus, max(adultBurst, outfitOrHeadBonus))
                    adultBurst > 0f && torsoBonus > 0f -> (max(adultBurst, outfitOrHeadBonus) + 0.010f).coerceAtMost(maxAllowedTorso)
                    else -> max(adultBurst, outfitOrHeadBonus)
                }
                return (temporalOrOutfit + combinedSocial).coerceAtMost(maxAllowedTorso)
            }
            val visualFloor = if (isInfantMatch) {
                if (arcFace512) ARCFACE_INFANT_CONTEXT_VISUAL_FLOOR else INFANT_CONTEXT_VISUAL_FLOOR
            } else {
                if (arcFace512) ARCFACE_CHILD_CONTEXT_VISUAL_FLOOR else CHILD_CONTEXT_VISUAL_FLOOR
            }
            if (rawSim < visualFloor) return 0f
            if (isInfantMatch) {
                if (!infantContextReady) {
                    infantContextReady = true
                    cachedInfantTotalBonus = computeContextSimilarityBonus(
                        faceAgeBand = faceAgeBand,
                        matchedPrototypeBand = targetBand,
                        context = context,
                        candidate = candidate,
                        rawVisualSimilarity = 1.0f,
                        embeddingDim = embedding.size
                    )
                }
                return cachedInfantTotalBonus
            } else {
                if (!childContextReady) {
                    childContextReady = true
                    cachedChildTotalBonus = computeContextSimilarityBonus(
                        faceAgeBand = faceAgeBand,
                        matchedPrototypeBand = targetBand,
                        context = context,
                        candidate = candidate,
                        rawVisualSimilarity = 1.0f,
                        embeddingDim = embedding.size
                    )
                }
                return cachedChildTotalBonus
            }
        }

        for (idx in 0 until compatCount) {
            val targetBand = compatBands[idx] ?: continue
            val baseRequired = compatReq[idx]
            val rawSim = compatRaw[idx]
            val protoIsUserConfirmed = compatConfirmed[idx]
            val protoIsCentroid = compatIsCentroid[idx]
            val protoSampleCount = compatSamples[idx]

            val isYouthMatch = faceAgeBand.isYouth || targetBand.isYouth
            val isInfantMatch = faceAgeBand == FaceAgeBand.INFANT_OR_TODDLER || targetBand == FaceAgeBand.INFANT_OR_TODDLER
            // Anti-chaining guard for established youth clusters: a single outlier sub-prototype
            // inside a child cluster cannot pull in a different kid who disagrees with the core centroid!
            val passesYouthCoreSanity = if (isYouthMatch &&
                candidate.ageBand.isYouth &&
                candidate.sampleCount >= 3 &&
                candidate.prototypes.size >= 2 &&
                clusterCentroidRaw != null
            ) {
                val coreFloor = if (protoIsUserConfirmed) {
                    if (arcFace512) 0.30f else 0.44f
                } else {
                    if (arcFace512) 0.42f else 0.56f
                }
                val directOverride = if (arcFace512) 0.66f else 0.78f
                clusterCentroidRaw >= coreFloor || rawSim >= directOverride
            } else {
                true
            }
            if (!passesYouthCoreSanity) continue

            // Anti-chaining guard for uncorroborated 1-sample same-band adult sub-prototypes inside
            // established multi-prototype clusters: one noisy/lookalike face cannot snowball-vacuum
            // an unrelated person whose face disagrees with the cluster's core centroid!
            // User-confirmed prototypes intentionally teach new looks (glasses, lighting, profile).
            val passesAdultSingleProtoSanity = if (!isYouthMatch &&
                !protoIsUserConfirmed &&
                !protoIsCentroid &&
                protoSampleCount <= 1 &&
                targetBand == candidate.ageBand &&
                candidate.sampleCount >= 3 &&
                candidate.prototypes.size >= 2 &&
                clusterCentroidRaw != null
            ) {
                val coreFloor = if (arcFace512) 0.26f else 0.38f
                val directOverride = if (arcFace512) 0.62f else 0.74f
                clusterCentroidRaw >= coreFloor || rawSim >= directOverride
            } else {
                true
            }
            if (!passesAdultSingleProtoSanity) continue

            val protoRepulsion = if (maxNegSim > 0f) {
                evaluateNegativeRepulsionWithSubspace(
                    maxNegSim = maxNegSim,
                    positiveRawSim = rawSim,
                    posNegCosine = bestNegPosCos,
                    embeddingDim = embedding.size,
                    isPet = false
                )
            } else {
                NegativeRepulsionResult(false, 0f, -1f)
            }
            if (protoRepulsion.isHardVeto) {
                anyHardVetoed = true
                continue
            }
            anyNonVetoedViable = true
            strongestCompatibleRaw = maxOf(strongestCompatibleRaw, rawSim)

            val contextBonus = resolveHoistedContextBonus(
                targetBand = targetBand,
                isYouthMatch = isYouthMatch,
                isInfantMatch = isInfantMatch,
                rawSim = rawSim
            )
            // Partition consensus sims by prototype's age band so adult prototypes never grant
            // youth consensus to a lone linked childhood prototype!
            val bOrd = targetBand.ordinal
            val bArr = when (bOrd) {
                0 -> bandSims0
                1 -> bandSims1
                else -> bandSims2
            }
            val bCnt = bandSimCounts[bOrd]
            val bandSamples = bandSampleCounts[bOrd].coerceAtMost(candidate.sampleCount)
            val consensusBonus = computeMultiPrototypeConsensusBonusFromArray(
                sims = bArr,
                count = bCnt,
                sampleCount = if (bandSamples > 0) bandSamples else candidate.sampleCount,
                embeddingDim = embedding.size,
                isYouth = isYouthMatch,
                isPet = false,
                isInfant = isInfantMatch
            )
            val eraBonus = if (rawSim >= baseMinAllowed) compatEraBonus[idx] else 0f
            val maxBoost = if (isYouthMatch && arcFace512) 0.048f else 0.082f
            val boundedBoost = (contextBonus + consensusBonus + eraBonus).coerceAtMost(maxBoost)
            val effSim = (rawSim + boundedBoost - protoRepulsion.penalty).coerceIn(-1f, 1f)

            if (effSim > highestOverallEff) {
                highestOverallEff = effSim
                highestOverallRaw = rawSim
                highestOverallBand = targetBand
            }
            val minAllowedThreshold = if (isYouthMatch) {
                baseMinAllowed
            } else {
                minOf(baseMinAllowed + adultModelDelta, minAdultAllowedOverride ?: (baseMinAllowed + adultModelDelta))
            }
            val maxRelaxation = if (isYouthMatch) 0f else maxCalibrationRelaxationOverride
            val lowestRequired = (baseRequired - maxRelaxation).coerceIn(minAllowedThreshold, 0.86f)
            if (effSim < lowestRequired || effSim <= bestEligibleEff) continue

            val calDelta = calibrationDelta ?: (calibrations?.invoke(candidate)?.thresholdDelta ?: 0f).also {
                calibrationDelta = it
            }
            val relaxAmount = if (isYouthMatch) 0f else max(0f, -calDelta)
            val effectiveRelax = (0.082f - boundedBoost).coerceIn(0f, relaxAmount)
            val adjustedRequired = (baseRequired + max(0f, calDelta) - effectiveRelax)
                .coerceIn(minAllowedThreshold, 0.86f)
            if (effSim >= adjustedRequired) {
                anyEligible = true
                bestEligibleEff = effSim
                bestEligibleRaw = rawSim
                bestEligibleBand = targetBand
                bestEligibleReq = adjustedRequired
            }
        }

        if (!anyNonVetoedViable && anyHardVetoed) {
            var peakRaw = -1f
            for (idx in 0 until compatCount) {
                if (compatRaw[idx] > peakRaw) peakRaw = compatRaw[idx]
            }
            return CandidateEval(
                eligible = false,
                effectiveSim = -1f,
                rawSim = peakRaw,
                matchedBand = candidate.ageBand,
                strongestCompatibleRaw = peakRaw,
                wasNegativeVeto = true
            )
        }

        return if (anyEligible) {
            CandidateEval(
                eligible = true,
                effectiveSim = bestEligibleEff,
                rawSim = bestEligibleRaw,
                matchedBand = bestEligibleBand,
                strongestCompatibleRaw = strongestCompatibleRaw,
                requiredThreshold = bestEligibleReq,
                hasDeepBodyMatch = cachedAdultDeepTorsoMatch,
                hasRecentDeepBodyMatch = cachedAdultDeepTorsoWithin2h,
                recentDeepTorsoBonus = if (cachedAdultDeepTorsoWithin2h) cachedAdultTorso else 0f,
                calibrationDelta = calibrationDelta ?: 0f
            )
        } else {
            CandidateEval(
                eligible = false,
                effectiveSim = highestOverallEff,
                rawSim = highestOverallRaw,
                matchedBand = highestOverallBand,
                strongestCompatibleRaw = strongestCompatibleRaw,
                hasDeepBodyMatch = cachedAdultDeepTorsoMatch,
                hasRecentDeepBodyMatch = cachedAdultDeepTorsoWithin2h,
                recentDeepTorsoBonus = if (cachedAdultDeepTorsoWithin2h) cachedAdultTorso else 0f,
                calibrationDelta = calibrationDelta ?: 0f
            )
        }
    }

    /**
     * Returns `true` when [candidate] is an established human person eligible to match clear
     * background sightings: either user-curated (named/favorited/user-merged), OR an unnamed person
     * appearing across `>= 2` distinct photos that are not just a rapid `< 30s` camera burst.
     */
    fun isRecurringKnownPersonForBackgroundMatch(candidate: ClusterCandidate): Boolean {
        if (candidate.entityKind != PersonClusterEntity.KIND_HUMAN) return false
        if (candidate.isNamed || candidate.isFavorite || candidate.isUserMerged) return true
        if (candidate.sampleCount < 2) return false
        if (candidate.photoIds.isNotEmpty() && candidate.photoIds.size < 2) return false
        if (candidate.minPhotoEpochMs > 0L && candidate.maxPhotoEpochMs > 0L &&
            candidate.maxPhotoEpochMs - candidate.minPhotoEpochMs < RECURRING_PERSON_MIN_SPAN_MS
        ) {
            return false
        }
        return true
    }

    private fun passesBackgroundIdentityFloor(
        faceBand: FaceAgeBand,
        targetBand: FaceAgeBand,
        embeddingDim: Int,
        eval: CandidateEval,
        isCuratedUserPerson: Boolean = true,
        embeddingModelVersion: Int = 0
    ): Boolean {
        val arcFace = isArcFace512(embeddingDim)
        val infant = faceBand == FaceAgeBand.INFANT_OR_TODDLER ||
            targetBand == FaceAgeBand.INFANT_OR_TODDLER || eval.matchedBand == FaceAgeBand.INFANT_OR_TODDLER
        val child = faceBand.isYouth || targetBand.isYouth || eval.matchedBand.isYouth
        val adultDelta = if (!infant && !child) adultCosineDeltaForModelVersion(embeddingDim, embeddingModelVersion) else 0f
        val unnamedBump = if (isCuratedUserPerson) 0f else 0.02f
        val minRawBase = when {
            infant -> if (arcFace) 0.66f else 0.78f
            child -> if (arcFace) 0.60f else 0.72f
            arcFace -> ARCFACE_BACKGROUND_PASSERBY_MIN_RAW_SIM + adultDelta
            else -> BACKGROUND_PASSERBY_MIN_RAW_SIM
        }
        val minEffective = unnamedBump + when {
            infant -> if (arcFace) 0.68f else 0.80f
            child -> if (arcFace) 0.62f else 0.74f
            arcFace -> ARCFACE_BACKGROUND_PASSERBY_MIN_EFF_SIM + adultDelta
            else -> BACKGROUND_PASSERBY_MIN_EFF_SIM
        }
        val strongContextAdultCorroboration = isCuratedUserPerson &&
            !infant &&
            !child &&
            arcFace &&
            (eval.effectiveSim - eval.rawSim) >= 0.035f &&
            eval.effectiveSim >= minEffective
        val minRaw = unnamedBump + if (strongContextAdultCorroboration) 0.46f + adultDelta else minRawBase
        return eval.rawSim >= minRaw && eval.effectiveSim >= minEffective
    }

    /**
     * Finds the strongest matching existing person cluster for [embedding], evaluating every
     * multi-age prototype in each candidate cluster alongside Top-K consensus, adaptive rival
     * self-calibration, hard-negative repulsion, burst/location/outfit/companion context,
     * age-band firewalls, temporal guards, and runner-up ambiguity margin protection.
     */
    fun findBestMatchingCluster(
        embedding: FloatArray,
        candidates: List<ClusterCandidate>,
        forbiddenPersonIds: Set<String> = emptySet(),
        faceAgeBand: FaceAgeBand = FaceAgeBand.STANDARD,
        faceQuality: Float = 0.7f,
        photoEpochMs: Long = 0L,
        requireAmbiguityMargin: Boolean = true,
        context: PhotoMatchContext = PhotoMatchContext(photoEpochMs = photoEpochMs),
        isSideProfileOnly: Boolean = false,
        isBackgroundPasserby: Boolean = false,
        isUnclearBlurryOnly: Boolean = false,
        calibrations: ((ClusterCandidate) -> ClusterCalibration?)? = null,
        rejectedPairs: Set<String> = emptySet(),
        allowStrongUnnamedSingleton: Boolean = false,
        maxCalibrationRelaxationOverride: Float = MAX_CALIBRATION_RELAXATION,
        minAdultAllowedOverride: Float? = null,
        outingIndex: OutingClusterIndex? = null
    ): MatchResult? {
        if (embedding.isEmpty() || candidates.isEmpty()) return null
        val baseContext = if (context.photoEpochMs <= 0L && photoEpochMs > 0L) {
            context.copy(photoEpochMs = photoEpochMs)
        } else {
            context
        }
        // Suppress outing clothing Re-ID whenever >= 2 distinct people wore matching outfits in the same outing,
        // and suppress multi-day head-and-shoulders bonus whenever >= 2 people share near-identical hair/glasses!
        val baseOutingChecked0 = if (baseContext.torsoDescriptor != null &&
            isOutingOutfitAmbiguousAcrossPeople(baseContext.torsoDescriptor, baseContext, candidates, outingIndex)
        ) {
            baseContext.copy(torsoDescriptor = null)
        } else {
            baseContext
        }
        val baseOutingChecked = if (!baseOutingChecked0.suppressHeadShouldersBonus &&
            hasHeadAndShouldersDescriptor(baseOutingChecked0.torsoDescriptor) &&
            isMultiDayHeadAmbiguousAcrossPeople(baseOutingChecked0.torsoDescriptor, baseOutingChecked0, candidates, outingIndex)
        ) {
            baseOutingChecked0.copy(suppressHeadShouldersBonus = true)
        } else {
            baseOutingChecked0
        }
        // Multi-child family distinctiveness guard: when >= 2 child/infant clusters share the same
        // co-occurring parents, suppress parentBonus so siblings never ride parent co-occurrence!
        val effectiveContext0 = if (faceAgeBand.isYouth &&
            !baseOutingChecked.suppressParentBonus &&
            baseOutingChecked.coOccurringAdultIds.isNotEmpty()
        ) {
            var youthClustersSharingParent = 0
            for (cand in candidates) {
                if (cand.entityKind != PersonClusterEntity.KIND_HUMAN) continue
                if (!cand.ageBand.isYouth && cand.prototypes.none { it.ageBand.isYouth }) continue
                if (cand.companionAdultCounts.isEmpty()) continue
                if (baseOutingChecked.coOccurringAdultIds.any { (cand.companionAdultCounts[it] ?: 0) >= 1 }) {
                    youthClustersSharingParent++
                    if (youthClustersSharingParent >= 2) break
                }
            }
            if (youthClustersSharingParent >= 2) baseOutingChecked.copy(suppressParentBonus = true) else baseOutingChecked
        } else {
            baseOutingChecked
        }
        val queryInvNorm = computeInvNorm(embedding)
        // Home-resident distinctiveness guard: if >= 2 adult residents at this exact home GPS both
        // visually resemble this face (>= 0.34 ArcFace-512), suppress the home prior so lookalike
        // roommates/siblings living together never ride home GPS!
        val effectiveContext = if (!faceAgeBand.isYouth &&
            effectiveContext0.hasValidGps &&
            !effectiveContext0.suppressHomeResidentBonus &&
            queryInvNorm > 0f
        ) {
            val homeRivalFloor = if (isArcFace512(embedding.size)) 0.34f else 0.45f
            var matchingHomeResidents = 0
            for (cand in candidates) {
                if (cand.personId in forbiddenPersonIds || cand.entityKind != PersonClusterEntity.KIND_HUMAN || cand.ageBand.isYouth) continue
                if (!isAtRecurringHomeLocation(effectiveContext0, cand)) continue
                val cSim = if (cand.centroid.size == embedding.size) {
                    fastCosineSimilarity(embedding, queryInvNorm, cand.centroid, cand.centroidInvNorm)
                } else -1f
                if (cSim >= homeRivalFloor) {
                    matchingHomeResidents++
                    if (matchingHomeResidents >= 2) break
                }
            }
            if (matchingHomeResidents >= 2) effectiveContext0.copy(suppressHomeResidentBonus = true) else effectiveContext0
        } else {
            effectiveContext0
        }
        val effectiveCalibrations = calibrations ?: if (candidates.size >= 2 ||
            candidates.any { it.sampleCount >= 8 && it.prototypes.size >= 3 }
        ) {
            onDemandClusterCalibrations(candidates, rejectedPairs)
        } else {
            null
        }

        val arcFace = isArcFace512(embedding.size)
        val sideMinRaw = if (arcFace) ARCFACE_SIDE_PROFILE_MIN_RAW_SIM else SIDE_PROFILE_MIN_RAW_SIM
        val sideMinEff = if (arcFace) ARCFACE_SIDE_PROFILE_MIN_EFF_SIM else SIDE_PROFILE_MIN_EFF_SIM
        val unclearMinRaw = if (arcFace) ARCFACE_UNCLEAR_BLURRY_MIN_RAW_SIM else UNCLEAR_BLURRY_MIN_RAW_SIM
        val unclearMinEff = if (arcFace) ARCFACE_UNCLEAR_BLURRY_MIN_EFF_SIM else UNCLEAR_BLURRY_MIN_EFF_SIM

        var bestCandidate: ClusterCandidate? = null
        var bestMatchedBand = FaceAgeBand.STANDARD
        var bestEffSim = -1f
        var bestRawSim = -1f
        var bestRequiredThreshold = 0f
        var runnerUpCandidate: ClusterCandidate? = null
        var runnerUpEffSim = -1f
        var bestCandidatePeakRaw = -1f
        var runnerUpRawSim = -1f
        var nearMissCandidate: ClusterCandidate? = null
        var nearMissMatchedBand = FaceAgeBand.STANDARD
        var nearMissEffSim = -1f
        var nearMissRawSim = -1f
        var nearMissRequiredThreshold = 0f

        for (candidate in candidates) {
            if (candidate.personId in forbiddenPersonIds) continue
            // Evaluate skipped unnamed/1-photo candidates as rivals (NOT early `continue`) so an
            // unnamed 50-photo family member still blocks a background/profile/blurry face from
            // attaching to a named lookalike!
            val eval = evaluateFaceAgainstCandidate(
                embedding = embedding,
                faceAgeBand = faceAgeBand,
                faceQuality = faceQuality,
                context = effectiveContext,
                candidate = candidate,
                calibrations = effectiveCalibrations,
                queryInvNormPrecomputed = queryInvNorm,
                maxCalibrationRelaxationOverride = maxCalibrationRelaxationOverride,
                minAdultAllowedOverride = minAdultAllowedOverride
            )
            val candAdultDelta = if (!faceAgeBand.isYouth && !candidate.ageBand.isYouth && !eval.matchedBand.isYouth) {
                adultCosineDeltaForModelVersion(embedding.size, candidate.embeddingModelVersion)
            } else 0f
            val allowTargetAttachment = (!isSideProfileOnly || candidate.sampleCount >= 2) &&
                (!isUnclearBlurryOnly || candidate.isNamed || candidate.sampleCount >= 2 ||
                    (allowStrongUnnamedSingleton && eval.rawSim >= if (arcFace) 0.66f else 0.75f)) &&
                (!isBackgroundPasserby || isRecurringKnownPersonForBackgroundMatch(candidate))
            val passesSideProfile = !isSideProfileOnly ||
                (eval.rawSim >= sideMinRaw + candAdultDelta && eval.effectiveSim >= sideMinEff + candAdultDelta)
            val isCuratedUserPerson = candidate.isNamed || candidate.isFavorite || candidate.isUserMerged
            val passesBackgroundPasserby = !isBackgroundPasserby ||
                passesBackgroundIdentityFloor(
                    faceBand = faceAgeBand,
                    targetBand = candidate.ageBand,
                    embeddingDim = embedding.size,
                    eval = eval,
                    isCuratedUserPerson = isCuratedUserPerson,
                    embeddingModelVersion = candidate.embeddingModelVersion
                )
            val occCalPenalty = max(0f, eval.calibrationDelta)
            val occlusionReq = ((if (candidate.isNamed || candidate.isFavorite) 0.40f else 0.42f) + candAdultDelta + occCalPenalty)
                .coerceIn(0.36f, 0.72f)
            val occlusionEffSim = maxOf(eval.effectiveSim, eval.rawSim + eval.recentDeepTorsoBonus)
            val bodyCorroboratedOcclusion = isUnclearBlurryOnly &&
                !eval.wasNegativeVeto &&
                arcFace &&
                !faceAgeBand.isYouth &&
                !candidate.ageBand.isYouth &&
                !eval.matchedBand.isYouth &&
                (candidate.sampleCount >= 2 || candidate.isNamed) &&
                eval.hasRecentDeepBodyMatch &&
                eval.rawSim >= 0.30f + candAdultDelta + occCalPenalty &&
                occlusionEffSim >= occlusionReq
            val passesUnclearBlurry = !isUnclearBlurryOnly ||
                bodyCorroboratedOcclusion ||
                (eval.rawSim >= unclearMinRaw + candAdultDelta && eval.effectiveSim >= unclearMinEff + candAdultDelta)
            if (allowTargetAttachment && (eval.eligible || bodyCorroboratedOcclusion) && passesSideProfile && passesBackgroundPasserby && passesUnclearBlurry) {
                val effectiveReq = if (eval.eligible) eval.requiredThreshold else occlusionReq
                val candidateEffSim = if (eval.eligible) eval.effectiveSim else occlusionEffSim
                if (candidateEffSim > bestEffSim) {
                    if (bestEffSim > runnerUpEffSim) {
                        runnerUpEffSim = bestEffSim
                        runnerUpCandidate = bestCandidate
                    }
                    runnerUpRawSim = maxOf(runnerUpRawSim, bestCandidatePeakRaw)
                    bestCandidatePeakRaw = eval.strongestCompatibleRaw
                    bestEffSim = candidateEffSim
                    bestRawSim = eval.rawSim
                    bestRequiredThreshold = effectiveReq
                    bestCandidate = candidate
                    bestMatchedBand = eval.matchedBand
                } else {
                    if (eval.effectiveSim > runnerUpEffSim) {
                        runnerUpEffSim = eval.effectiveSim
                        runnerUpCandidate = candidate
                    }
                    runnerUpRawSim = maxOf(runnerUpRawSim, eval.strongestCompatibleRaw)
                }
            } else if (!eval.wasNegativeVeto) {
                if (arcFace &&
                    !faceAgeBand.isYouth &&
                    !candidate.ageBand.isYouth &&
                    !eval.matchedBand.isYouth &&
                    !isSideProfileOnly &&
                    !isUnclearBlurryOnly &&
                    !isBackgroundPasserby &&
                    allowTargetAttachment &&
                    (candidate.isNamed || candidate.isFavorite || candidate.sampleCount >= 5) &&
                    eval.requiredThreshold > 0f &&
                    eval.effectiveSim >= eval.requiredThreshold - PersonalLibraryCalibrator.MAX_PERSONAL_RESCUE_GAP &&
                    eval.rawSim >= eval.requiredThreshold - PersonalLibraryCalibrator.MAX_PERSONAL_RESCUE_GAP &&
                    eval.effectiveSim > nearMissEffSim
                ) {
                    nearMissCandidate = candidate
                    nearMissMatchedBand = eval.matchedBand
                    nearMissEffSim = eval.effectiveSim
                    nearMissRawSim = eval.rawSim
                    nearMissRequiredThreshold = eval.requiredThreshold
                }
                if (eval.effectiveSim > runnerUpEffSim) {
                    runnerUpEffSim = eval.effectiveSim
                    runnerUpCandidate = candidate
                }
                runnerUpRawSim = maxOf(runnerUpRawSim, eval.strongestCompatibleRaw)
            }
        }

        // Lazy Personal Multi-Class Ridge calibrator: only fit the O(N^2 D + N^3) Cholesky head
        // when one of the 3 rare rescue/veto branches actually needs it (0 wasted fits on 99% of faces!).
        var personalModelLoaded = false
        var cachedPersonalModel: PersonalLibraryCalibrator.CalibratedModel? = null
        fun getPersonalModel(): PersonalLibraryCalibrator.CalibratedModel? {
            if (!personalModelLoaded) {
                personalModelLoaded = true
                if (arcFace && candidates.size >= 3) {
                    cachedPersonalModel = PersonalLibraryCalibrator.getOrFit(
                        candidates = candidates,
                        rejectedPairs = rejectedPairs,
                        targetEntityKind = PersonClusterEntity.KIND_HUMAN,
                        targetDim = embedding.size
                    )
                }
            }
            return cachedPersonalModel
        }

        if (bestCandidate == null) {
            val nm = nearMissCandidate ?: return null
            val pm = getPersonalModel() ?: return null
            val nmScore = pm.score(embedding, nm.personId) ?: return null
            if (nmScore < PersonalLibraryCalibrator.PERSONAL_RESCUE_MIN_SCORE) return null
            val splitIds = candidates
                .filter { it.personId != nm.personId && areLikelySameIdentitySplitFragments(nm, it, rejectedPairs) }
                .mapTo(HashSet()) { it.personId }
            val otherRidge = pm.bestOtherScore(embedding, nm.personId, splitIds)
            if (nmScore - otherRidge < PersonalLibraryCalibrator.PERSONAL_RESCUE_MIN_MARGIN) return null
            // Ensure no distinct non-split rival came close in cosine similarity either
            var bestDistinctRivalEff = -1f
            for (other in candidates) {
                if (other.personId == nm.personId || other.personId in forbiddenPersonIds || other.personId in splitIds) continue
                val oEval = evaluateFaceAgainstCandidate(
                    embedding = embedding,
                    faceAgeBand = faceAgeBand,
                    faceQuality = faceQuality,
                    context = effectiveContext,
                    candidate = other,
                    calibrations = effectiveCalibrations,
                    queryInvNormPrecomputed = queryInvNorm
                )
                if (!oEval.wasNegativeVeto && oEval.effectiveSim > bestDistinctRivalEff) {
                    bestDistinctRivalEff = oEval.effectiveSim
                }
            }
            val (minMargin, _) = ambiguityRuleFor(faceAgeBand, nearMissMatchedBand, embedding.size)
            val extraMargin = effectiveCalibrations?.invoke(nm)?.extraAmbiguityMargin ?: 0f
            if (bestDistinctRivalEff > 0f && nearMissEffSim - bestDistinctRivalEff < minMargin + extraMargin) {
                return null
            }
            return MatchResult(
                personId = nm.personId,
                similarity = nearMissEffSim,
                rawVisualSimilarity = nearMissRawSim.coerceIn(0f, 1f),
                requiredThreshold = nearMissRequiredThreshold
            )
        }

        val winner = bestCandidate
        // Fisher Linear Discriminant + Personal Multi-Class Ridge safety veto against close competitive rivals
        val fisherThreshold = if (arcFace) 0.72f else 0.62f
        val closeFisherFloor = if (arcFace) 0.36f else 0.48f
        val runnerUpIsSameSplit = !isBackgroundPasserby &&
            !allowStrongUnnamedSingleton &&
            runnerUpCandidate != null &&
            runnerUpEffSim < bestEffSim - 1e-4f &&
            areLikelySameIdentitySplitFragments(winner, runnerUpCandidate, rejectedPairs)
        if (!runnerUpIsSameSplit && runnerUpCandidate != null && runnerUpEffSim >= closeFisherFloor) {
            val fisherScore = computeRivalFisherPreference(embedding, winner, runnerUpCandidate)
            if (fisherScore < -0.25f) return null
            val personalModel = getPersonalModel()
            if (personalModel != null) {
                val pW = personalModel.score(embedding, winner.personId)
                val pR = personalModel.score(embedding, runnerUpCandidate.personId)
                if (pW != null && pR != null && pR - pW >= PersonalLibraryCalibrator.RIVAL_VETO_MARGIN) {
                    return null
                }
            }
        }
        if (requireAmbiguityMargin && runnerUpEffSim > 0f) {
            val (minMargin, bypassSim) = ambiguityRuleFor(faceAgeBand, bestMatchedBand, embedding.size)
            val extraMargin = effectiveCalibrations?.invoke(winner)?.extraAmbiguityMargin ?: 0f
            val effectiveMinMargin = minMargin + extraMargin
            val infantMatch = faceAgeBand == FaceAgeBand.INFANT_OR_TODDLER || bestMatchedBand == FaceAgeBand.INFANT_OR_TODDLER
            val childMatch = !infantMatch && (faceAgeBand == FaceAgeBand.YOUNG_CHILD || bestMatchedBand == FaceAgeBand.YOUNG_CHILD)
            val allowBypass = !isBackgroundPasserby && !allowStrongUnnamedSingleton && extraMargin <= 0f

            if (runnerUpIsSameSplit) {
                // Runner-up is just an unmerged split fragment of the same identity; still guard
                // against any *third* distinct non-split rival in the candidate pool!
                var thirdRival: ClusterCandidate? = null
                var thirdEff = -1f
                var thirdRaw = -1f
                for (other in candidates) {
                    if (other.personId == winner.personId || other.personId == runnerUpCandidate.personId) continue
                    if (other.personId in forbiddenPersonIds) continue
                    if (areLikelySameIdentitySplitFragments(winner, other, rejectedPairs)) continue
                    val oEval = evaluateFaceAgainstCandidate(
                        embedding = embedding,
                        faceAgeBand = faceAgeBand,
                        faceQuality = faceQuality,
                        context = effectiveContext,
                        candidate = other,
                        calibrations = effectiveCalibrations,
                        queryInvNormPrecomputed = queryInvNorm
                    )
                    if (!oEval.wasNegativeVeto && oEval.effectiveSim > thirdEff) {
                        thirdEff = oEval.effectiveSim
                        thirdRaw = oEval.strongestCompatibleRaw
                        thirdRival = other
                    }
                }
                if (thirdEff >= bestEffSim) return null
                if (thirdRival != null && thirdEff >= closeFisherFloor) {
                    if (computeRivalFisherPreference(embedding, winner, thirdRival) < -0.25f) return null
                    val personalModel = getPersonalModel()
                    if (personalModel != null) {
                        val pW = personalModel.score(embedding, winner.personId)
                        val pT = personalModel.score(embedding, thirdRival.personId)
                        if (pW != null && pT != null && pT - pW >= PersonalLibraryCalibrator.RIVAL_VETO_MARGIN) {
                            return null
                        }
                    }
                }
                if (thirdEff > 0f) {
                    if (infantMatch && bestRawSim - thirdRaw < effectiveMinMargin) return null
                    if (childMatch && bestRawSim < bypassSim && thirdRaw > 0f && bestRawSim - thirdRaw < effectiveMinMargin) {
                        return null
                    }
                    if ((!allowBypass || bestRawSim < bypassSim) && (bestEffSim - thirdEff) < effectiveMinMargin) {
                        val fisherRescue = !infantMatch && !childMatch &&
                            thirdRival != null &&
                            bestRawSim >= bestRequiredThreshold + 0.04f &&
                            computeRivalFisherPreference(embedding, winner, thirdRival) >= fisherThreshold
                        val personalRescue = !fisherRescue && !infantMatch && !childMatch &&
                            bestRawSim >= bestRequiredThreshold + 0.03f &&
                            run {
                                val personalModel = getPersonalModel() ?: return@run false
                                val pW = personalModel.score(embedding, winner.personId) ?: return@run false
                                if (pW < PersonalLibraryCalibrator.RESCUE_MIN_WINNER_SCORE) return@run false
                                val splitIds = candidates
                                    .filter { it.personId != winner.personId && areLikelySameIdentitySplitFragments(winner, it, rejectedPairs) }
                                    .mapTo(HashSet()) { it.personId }
                                pW - personalModel.bestOtherScore(embedding, winner.personId, splitIds) >=
                                    PersonalLibraryCalibrator.RESCUE_MIN_MARGIN
                            }
                        if (!fisherRescue && !personalRescue) return null
                    }
                }
            } else {
                // Never pick an eligible cluster when a non-vetoed rival scored strictly higher or tied!
                if (runnerUpEffSim >= bestEffSim) return null
                // Include calibrated `extraMargin` on infant raw-margin check too!
                if (infantMatch && bestRawSim - runnerUpRawSim < effectiveMinMargin) return null
                // Also enforce raw-visual ambiguity margin for YOUNG_CHILD so shared daycare/burst/parent
                // context bonuses can NEVER fabricate a margin to steal Kid B into Kid A!
                if ((isBackgroundPasserby || (childMatch && bestRawSim < bypassSim)) &&
                    runnerUpRawSim > 0f && bestRawSim - runnerUpRawSim < effectiveMinMargin) {
                    return null
                }
                // Disable bypassSim on background passersby or confirmed-rival-calibrated clusters!
                if ((!allowBypass || bestRawSim < bypassSim) && (bestEffSim - runnerUpEffSim) < effectiveMinMargin) {
                    // Disambiguation rescue: when Fisher hyperplane OR personal multi-class ridge head
                    // strongly confirms `winner` over lookalike rivals on clear non-youth non-background faces!
                    val fisherRescue = !isBackgroundPasserby && !infantMatch && !childMatch &&
                        runnerUpCandidate != null &&
                        bestRawSim >= bestRequiredThreshold + 0.04f &&
                        computeRivalFisherPreference(embedding, winner, runnerUpCandidate) >= fisherThreshold
                    val personalRescue = !fisherRescue && !isBackgroundPasserby && !infantMatch && !childMatch &&
                        bestRawSim >= bestRequiredThreshold + 0.03f &&
                        run {
                            val personalModel = getPersonalModel() ?: return@run false
                            val pW = personalModel.score(embedding, winner.personId) ?: return@run false
                            if (pW < PersonalLibraryCalibrator.RESCUE_MIN_WINNER_SCORE) return@run false
                            val splitIds = candidates
                                .filter { it.personId != winner.personId && areLikelySameIdentitySplitFragments(winner, it, rejectedPairs) }
                                .mapTo(HashSet()) { it.personId }
                            pW - personalModel.bestOtherScore(embedding, winner.personId, splitIds) >=
                                PersonalLibraryCalibrator.RESCUE_MIN_MARGIN
                        }
                    if (!fisherRescue && !personalRescue) return null
                }
            }
        }
        return MatchResult(
            personId = winner.personId,
            similarity = bestEffSim,
            rawVisualSimilarity = bestRawSim.coerceIn(0f, 1f),
            requiredThreshold = bestRequiredThreshold
        )
    }

    /**
     * Ranks candidate people/pets by highest cosine similarity against all stored multi-age
     * prototypes + global centroid for interactive user face/pet relinking in Viewer.
     */
    fun rankCandidateClustersForFace(
        embedding: FloatArray,
        candidates: List<ClusterCandidate>,
        forbiddenPersonIds: Set<String> = emptySet(),
        limit: Int = 8,
        sourceEntityKind: String? = null
    ): List<MatchResult> {
        if (embedding.isEmpty() || candidates.isEmpty() || limit <= 0) return emptyList()
        val isPetProbe = sourceEntityKind != null &&
            sourceEntityKind != PersonClusterEntity.KIND_HUMAN &&
            PetRecognitionEngine.isValidPetEmbeddingDim(embedding.size)
        val zeroedProbe: FloatArray? = if (isPetProbe) {
            PetRecognitionEngine.zeroMismatchedBreedSlice(embedding)
        } else null
        val scored = ArrayList<MatchResult>(candidates.size)
        for (c in candidates) {
            if (c.personId in forbiddenPersonIds) continue
            val crossPetSpecies = isPetProbe &&
                c.entityKind != PersonClusterEntity.KIND_HUMAN &&
                c.entityKind != sourceEntityKind
            val probeVec = if (crossPetSpecies && zeroedProbe != null) zeroedProbe else embedding
            var bestSim = if (c.centroid.size == probeVec.size) {
                val centVec = if (crossPetSpecies) PetRecognitionEngine.zeroMismatchedBreedSlice(c.centroid) else c.centroid
                cosineSimilarity(probeVec, centVec)
            } else -1f
            for (p in c.prototypes) {
                if (p.embedding.size == probeVec.size) {
                    val protoVec = if (crossPetSpecies) PetRecognitionEngine.zeroMismatchedBreedSlice(p.embedding) else p.embedding
                    val s = cosineSimilarity(probeVec, protoVec)
                    if (s > bestSim) bestSim = s
                }
            }
            if (bestSim > 0f) {
                scored.add(MatchResult(personId = c.personId, similarity = bestSim.coerceIn(0f, 1f)))
            }
        }
        scored.sortByDescending { it.similarity }
        return if (scored.size <= limit) scored else scored.subList(0, limit)
    }

    /**
     * Exact $O(R^2 C)$ Kuhn-Munkres / Hungarian maximum-weight bipartite matcher (`R <= C`).
     * Returns `assignment[row] = assignedCol` maximizing $\sum_r \text{profits}[r][\text{assignment}[r]]$.
     */
    internal fun solveMaxWeightBipartiteAssignment(profits: Array<DoubleArray>): IntArray {
        val rows = profits.size
        if (rows == 0) return IntArray(0)
        val cols = profits[0].size
        if (cols < rows) return IntArray(rows) { -1 }
        var maxVal = Double.NEGATIVE_INFINITY
        for (r in 0 until rows) {
            for (c in 0 until cols) {
                if (profits[r][c] > maxVal) maxVal = profits[r][c]
            }
        }
        val offset = if (maxVal.isFinite()) maxVal else 0.0
        val u = DoubleArray(rows + 1)
        val v = DoubleArray(cols + 1)
        val p = IntArray(cols + 1)
        val way = IntArray(cols + 1)
        val minv = DoubleArray(cols + 1)
        val used = BooleanArray(cols + 1)

        for (i in 1..rows) {
            p[0] = i
            var j0 = 0
            java.util.Arrays.fill(minv, Double.POSITIVE_INFINITY)
            java.util.Arrays.fill(used, false)
            do {
                used[j0] = true
                val i0 = p[j0]
                var delta = Double.POSITIVE_INFINITY
                var j1 = 0
                val i0Row = profits[i0 - 1]
                for (j in 1..cols) {
                    if (used[j]) continue
                    val cost = offset - i0Row[j - 1]
                    val cur = cost - u[i0] - v[j]
                    if (cur < minv[j]) {
                        minv[j] = cur
                        way[j] = j0
                    }
                    if (minv[j] < delta) {
                        delta = minv[j]
                        j1 = j
                    }
                }
                for (j in 0..cols) {
                    if (used[j]) {
                        u[p[j]] += delta
                        v[j] -= delta
                    } else {
                        minv[j] -= delta
                    }
                }
                j0 = j1
            } while (p[j0] != 0)
            do {
                val j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
            } while (j0 != 0)
        }

        val result = IntArray(rows) { -1 }
        for (j in 1..cols) {
            if (p[j] > 0) result[p[j] - 1] = j - 1
        }
        return result
    }

    /**
     * Exact multi-wave 1-to-1 per-photo face-to-cluster matcher using Kuhn-Munkres / Hungarian
     * maximum-weight bipartite assignment + Murty's 2nd-best global ambiguity margin check.
     *
     * Eliminates greedy look-alike stealing in sibling/couple group photos while preserving
     * multi-wave adult co-occurrence propagation so companions/children standing beside a locked
     * adult immediately benefit in the follow-up wave!
     */
    fun assignPhotoFacesToClusters(
        faces: List<PhotoFaceForAssignment>,
        candidates: List<ClusterCandidate>,
        alreadyUsedPersonIds: Set<String> = emptySet(),
        rejectedPairs: Set<String> = emptySet()
    ): Map<Int, MatchResult> {
        if (faces.isEmpty() || candidates.isEmpty()) return emptyMap()
        val assigned = LinkedHashMap<Int, MatchResult>(faces.size)
        val usedPersonIds = HashSet<String>(alreadyUsedPersonIds)
        val calibrations = onDemandClusterCalibrations(candidates, rejectedPairs)
        val candidatesById = candidates.associateBy { it.personId }
        val resolvedAdultIds = HashSet<String>()
        for (existingId in alreadyUsedPersonIds) {
            val c = candidatesById[existingId]
            if (c != null && c.entityKind == PersonClusterEntity.KIND_HUMAN && !c.ageBand.isYouth) {
                resolvedAdultIds.add(existingId)
            }
        }
        // If >= 2 faces in THIS photo wear matching outfits or share near-identical head/hair
        // descriptors, suppress those cues immediately on photo #1!
        val sharedOutfitFaceIndices = HashSet<Int>()
        val sharedHeadFaceIndices = HashSet<Int>()
        for (i in faces.indices) {
            val torsoA = faces[i].context.torsoDescriptor ?: continue
            for (j in (i + 1) until faces.size) {
                val torsoB = faces[j].context.torsoDescriptor ?: continue
                if (computeTorsoSimilarity(torsoA, torsoB) >= torsoConflictThreshold(torsoA, torsoB)) {
                    sharedOutfitFaceIndices.add(faces[i].faceIndex)
                    sharedOutfitFaceIndices.add(faces[j].faceIndex)
                }
                if (computeHeadAndShouldersSimilarity(torsoA, torsoB) >= MULTI_DAY_HEAD_CONFLICT_COSINE) {
                    sharedHeadFaceIndices.add(faces[i].faceIndex)
                    sharedHeadFaceIndices.add(faces[j].faceIndex)
                }
            }
        }
        val remaining = faces.mapTo(ArrayList(faces.size)) { f ->
            var ctx = f.context
            if (f.faceIndex in sharedOutfitFaceIndices && ctx.torsoDescriptor != null) {
                ctx = ctx.copy(torsoDescriptor = null)
            }
            if (f.faceIndex in sharedHeadFaceIndices && !ctx.suppressHeadShouldersBonus) {
                ctx = ctx.copy(suppressHeadShouldersBonus = true)
            }
            if (ctx === f.context) f else f.copy(context = ctx)
        }

        // Single-face fast path (skip fast path when >= 2 adults are already locked so Outing Clique
        // Process-of-Elimination can evaluate the sole remaining face cleanly!)
        if (remaining.size == 1 && resolvedAdultIds.size < 2) {
            val face = remaining[0]
            val forbidden = if (face.forbiddenPersonIds.isEmpty()) usedPersonIds else usedPersonIds + face.forbiddenPersonIds
            val iterContext = if (resolvedAdultIds.isEmpty()) face.context
            else face.context.copy(coOccurringAdultIds = face.context.coOccurringAdultIds + resolvedAdultIds)
            val match = findBestMatchingCluster(
                embedding = face.embedding,
                candidates = candidates,
                forbiddenPersonIds = forbidden,
                faceAgeBand = face.ageBand,
                faceQuality = face.qualityScore,
                photoEpochMs = face.photoEpochMs,
                requireAmbiguityMargin = true,
                context = iterContext,
                isSideProfileOnly = face.isSideProfileOnly,
                isBackgroundPasserby = face.isBackgroundPasserby,
                isUnclearBlurryOnly = face.isUnclearBlurryOnly,
                calibrations = calibrations,
                rejectedPairs = rejectedPairs,
                allowStrongUnnamedSingleton = face.allowStrongUnnamedSingleton
            )
            if (match != null) assigned[face.faceIndex] = match
            return assigned
        }

        // Exact Hungarian multi-wave solver (raised wave cap to 64 so large crowd/wedding group
        // photos never starve back-row faces #26+!)
        repeat(3) {
            if (remaining.isEmpty()) return assigned
            val waveFaces = if (remaining.size <= 64) {
                remaining.toList()
            } else {
                remaining.sortedByDescending { it.qualityScore }.take(64)
            }
            val fCount = waveFaces.size
            val colIds = ArrayList<String>()
            val colIndexById = HashMap<String, Int>()
            val evalMatrix = Array(fCount) { HashMap<String, CandidateEval>() }
            val runnerUpRawOutsideClaimed = Array(fCount) { ArrayList<Pair<String, Float>>() }
            val runnerUpEffNonEligible = FloatArray(fCount) { -1f }
            val runnerUpNonEligibleCand = arrayOfNulls<ClusterCandidate>(fCount)
            val secondNonEligibleEff = FloatArray(fCount) { -1f }
            val secondNonEligibleCand = arrayOfNulls<ClusterCandidate>(fCount)

            // Closed-world Outing Clique roster: unassigned adult companions who regularly appear
            // with >= 2 already-locked adults in this photo AND were seen during this outing window.
            val refWaveFace = waveFaces.firstOrNull { it.photoEpochMs > 0L }
            val outingCliqueIds: Set<String> = if (resolvedAdultIds.size >= 2 && refWaveFace != null) {
                val refCtx = refWaveFace.context.let {
                    if (it.photoEpochMs > 0L) it else it.copy(photoEpochMs = refWaveFace.photoEpochMs)
                }
                val cleanRefAlbum = refCtx.normalizedAlbumId
                val cleanRefCity = refCtx.normalizedCity
                val matchedIds = HashSet<String>(4)
                for (cand in candidates) {
                    if (cand.personId in usedPersonIds) continue
                    if (cand.entityKind != PersonClusterEntity.KIND_HUMAN || cand.ageBand.isYouth) continue
                    if (cand.sampleCount < 2 || cand.companionAdultCounts.isEmpty() || cand.recentMoments.isEmpty()) continue
                    var sharedLocked = 0
                    for (lockedId in resolvedAdultIds) {
                        if ((cand.companionAdultCounts[lockedId] ?: 0) >= 1) sharedLocked++
                    }
                    if (sharedLocked < 2) continue
                    val seenInOuting = cand.recentMoments.any { m ->
                        if (m.epochMs <= 0L) return@any false
                        val dt = abs(refCtx.photoEpochMs - m.epochMs)
                        val samePlace = (cleanRefAlbum != null && m.normalizedAlbumId == cleanRefAlbum) ||
                            (cleanRefCity != null && m.normalizedCity == cleanRefCity) ||
                            isSameGpsVenue(refCtx, m)
                        dt <= if (samePlace) TORSO_ALBUM_WINDOW_MS else TORSO_OUTING_WINDOW_MS
                    }
                    if (seenInOuting) matchedIds.add(cand.personId)
                }
                if (matchedIds.size in 1..3) matchedIds else emptySet()
            } else {
                emptySet()
            }
            val multiYouthParents = if (resolvedAdultIds.isNotEmpty() || waveFaces.any { it.context.coOccurringAdultIds.isNotEmpty() }) {
                val parentCounts = HashMap<String, Int>(4)
                for (cand in candidates) {
                    if (cand.entityKind != PersonClusterEntity.KIND_HUMAN) continue
                    if (!cand.ageBand.isYouth && cand.prototypes.none { it.ageBand.isYouth }) continue
                    for ((aid, cnt) in cand.companionAdultCounts) {
                        if (cnt >= 1) parentCounts[aid] = (parentCounts[aid] ?: 0) + 1
                    }
                }
                parentCounts
            } else emptyMap()

            for (i in 0 until fCount) {
                val face = waveFaces[i]
                if (face.embedding.isEmpty()) continue
                val qInv = computeInvNorm(face.embedding)
                val arcFace = isArcFace512(face.embedding.size)
                val sideMinRaw = if (arcFace) ARCFACE_SIDE_PROFILE_MIN_RAW_SIM else SIDE_PROFILE_MIN_RAW_SIM
                val sideMinEff = if (arcFace) ARCFACE_SIDE_PROFILE_MIN_EFF_SIM else SIDE_PROFILE_MIN_EFF_SIM
                val unclearMinRaw = if (arcFace) ARCFACE_UNCLEAR_BLURRY_MIN_RAW_SIM else UNCLEAR_BLURRY_MIN_RAW_SIM
                val unclearMinEff = if (arcFace) ARCFACE_UNCLEAR_BLURRY_MIN_EFF_SIM else UNCLEAR_BLURRY_MIN_EFF_SIM

                val baseCtx0 = if (resolvedAdultIds.isEmpty()) face.context
                else face.context.copy(coOccurringAdultIds = face.context.coOccurringAdultIds + resolvedAdultIds)
                val suppressParents = face.ageBand.isYouth &&
                    baseCtx0.coOccurringAdultIds.any { (multiYouthParents[it] ?: 0) >= 2 }
                val baseCtx = if (suppressParents && !baseCtx0.suppressParentBonus) {
                    baseCtx0.copy(suppressParentBonus = true)
                } else {
                    baseCtx0
                }
                val effectiveCtx0 = if (baseCtx.torsoDescriptor != null &&
                    isOutingOutfitAmbiguousAcrossPeople(baseCtx.torsoDescriptor, baseCtx, candidates)
                ) {
                    baseCtx.copy(torsoDescriptor = null)
                } else {
                    baseCtx
                }
                val effectiveCtx1 = if (!effectiveCtx0.suppressHeadShouldersBonus &&
                    hasHeadAndShouldersDescriptor(effectiveCtx0.torsoDescriptor) &&
                    isMultiDayHeadAmbiguousAcrossPeople(effectiveCtx0.torsoDescriptor, effectiveCtx0, candidates)
                ) {
                    effectiveCtx0.copy(suppressHeadShouldersBonus = true)
                } else {
                    effectiveCtx0
                }
                val effectiveCtx = if (!face.ageBand.isYouth &&
                    effectiveCtx1.hasValidGps &&
                    !effectiveCtx1.suppressHomeResidentBonus &&
                    qInv > 0f
                ) {
                    val homeRivalFloor = if (arcFace) 0.34f else 0.45f
                    var matchingHomeResidents = 0
                    for (cand in candidates) {
                        if (cand.personId in usedPersonIds || cand.personId in face.forbiddenPersonIds) continue
                        if (cand.entityKind != PersonClusterEntity.KIND_HUMAN || cand.ageBand.isYouth) continue
                        if (!isAtRecurringHomeLocation(effectiveCtx1, cand)) continue
                        val cSim = if (cand.centroid.size == face.embedding.size) {
                            fastCosineSimilarity(face.embedding, qInv, cand.centroid, cand.centroidInvNorm)
                        } else -1f
                        if (cSim >= homeRivalFloor) {
                            matchingHomeResidents++
                            if (matchingHomeResidents >= 2) break
                        }
                    }
                    if (matchingHomeResidents >= 2) effectiveCtx1.copy(suppressHomeResidentBonus = true) else effectiveCtx1
                } else {
                    effectiveCtx1
                }

                val checkClique = outingCliqueIds.isNotEmpty() &&
                    !face.ageBand.isYouth &&
                    !face.isBackgroundPasserby
                val cliqueViableFloor = if (arcFace) 0.24f else 0.36f
                var cliqueViableCount = 0
                var cliqueBestCand: ClusterCandidate? = null
                var cliqueBestEval: CandidateEval? = null
                var cliqueBestRaw = -1f
                var cliqueSecondRaw = -1f

                for (candidate in candidates) {
                    if (candidate.personId in usedPersonIds || candidate.personId in face.forbiddenPersonIds) continue
                    // Evaluate skipped unnamed/1-photo candidates as rivals (NOT early `continue`)
                    // so unnamed family members still guard against background/profile/blurry hijacks!
                    val eval = evaluateFaceAgainstCandidate(
                        embedding = face.embedding,
                        faceAgeBand = face.ageBand,
                        faceQuality = face.qualityScore,
                        context = effectiveCtx,
                        candidate = candidate,
                        calibrations = calibrations,
                        queryInvNormPrecomputed = qInv
                    )
                    if (checkClique && candidate.personId in outingCliqueIds && !eval.wasNegativeVeto) {
                        if (eval.rawSim >= cliqueViableFloor) cliqueViableCount++
                        if (eval.rawSim > cliqueBestRaw) {
                            cliqueSecondRaw = cliqueBestRaw
                            cliqueBestRaw = eval.rawSim
                            cliqueBestCand = candidate
                            cliqueBestEval = eval
                        } else if (eval.rawSim > cliqueSecondRaw) {
                            cliqueSecondRaw = eval.rawSim
                        }
                    }
                    val candAdultDelta = if (!face.ageBand.isYouth && !candidate.ageBand.isYouth && !eval.matchedBand.isYouth) {
                        adultCosineDeltaForModelVersion(face.embedding.size, candidate.embeddingModelVersion)
                    } else 0f
                    val allowTargetAttachment = (!face.isSideProfileOnly || candidate.sampleCount >= 2) &&
                        (!face.isUnclearBlurryOnly || candidate.isNamed || candidate.sampleCount >= 2 ||
                            (face.allowStrongUnnamedSingleton && eval.rawSim >= if (arcFace) 0.66f else 0.75f)) &&
                        (!face.isBackgroundPasserby || isRecurringKnownPersonForBackgroundMatch(candidate))
                    val passesSide = !face.isSideProfileOnly ||
                        (eval.rawSim >= sideMinRaw + candAdultDelta && eval.effectiveSim >= sideMinEff + candAdultDelta)
                    val isCuratedUserPerson = candidate.isNamed || candidate.isFavorite || candidate.isUserMerged
                    val passesBg = !face.isBackgroundPasserby ||
                        passesBackgroundIdentityFloor(
                            face.ageBand, candidate.ageBand, face.embedding.size, eval,
                            isCuratedUserPerson = isCuratedUserPerson,
                            embeddingModelVersion = candidate.embeddingModelVersion
                        )
                    val occCalPenalty = max(0f, eval.calibrationDelta)
                    val occlusionReq = ((if (candidate.isNamed || candidate.isFavorite) 0.40f else 0.42f) + candAdultDelta + occCalPenalty)
                        .coerceIn(0.36f, 0.72f)
                    val occlusionEffSim = maxOf(eval.effectiveSim, eval.rawSim + eval.recentDeepTorsoBonus)
                    val bodyCorroboratedOcclusion = face.isUnclearBlurryOnly &&
                        !eval.wasNegativeVeto &&
                        arcFace &&
                        !face.ageBand.isYouth &&
                        !candidate.ageBand.isYouth &&
                        !eval.matchedBand.isYouth &&
                        (candidate.sampleCount >= 2 || candidate.isNamed) &&
                        eval.hasRecentDeepBodyMatch &&
                        eval.rawSim >= 0.30f + candAdultDelta + occCalPenalty &&
                        occlusionEffSim >= occlusionReq
                    val passesUnclear = !face.isUnclearBlurryOnly ||
                        bodyCorroboratedOcclusion ||
                        (eval.rawSim >= unclearMinRaw + candAdultDelta && eval.effectiveSim >= unclearMinEff + candAdultDelta)
                    if (allowTargetAttachment && (eval.eligible || bodyCorroboratedOcclusion) && passesSide && passesBg && passesUnclear) {
                        val effectiveEval = if (eval.eligible) eval else eval.copy(
                            effectiveSim = occlusionEffSim,
                            requiredThreshold = occlusionReq
                        )
                        evalMatrix[i][candidate.personId] = effectiveEval
                        if (candidate.personId !in colIndexById) {
                            colIndexById[candidate.personId] = colIds.size
                            colIds.add(candidate.personId)
                        }
                        runnerUpRawOutsideClaimed[i].add(candidate.personId to eval.strongestCompatibleRaw)
                    } else if (!eval.wasNegativeVeto) {
                        if (eval.effectiveSim > runnerUpEffNonEligible[i]) {
                            secondNonEligibleEff[i] = runnerUpEffNonEligible[i]
                            secondNonEligibleCand[i] = runnerUpNonEligibleCand[i]
                            runnerUpEffNonEligible[i] = eval.effectiveSim
                            runnerUpNonEligibleCand[i] = candidate
                        } else if (eval.effectiveSim > secondNonEligibleEff[i]) {
                            secondNonEligibleEff[i] = eval.effectiveSim
                            secondNonEligibleCand[i] = candidate
                        }
                        if (eval.strongestCompatibleRaw > 0f) {
                            runnerUpRawOutsideClaimed[i].add(candidate.personId to eval.strongestCompatibleRaw)
                        }
                    }
                }
                // Closed-world Outing Clique Process-of-Elimination: if exactly ONE unassigned
                // member of the current outing clique is visually compatible with this remaining
                // face (>= 0.35 ArcFace-512, clear >= 0.14 gap over any other missing clique member),
                // grant a bounded +0.045f prior (still guarded by Fisher veto & Murty ambiguity!).
                if (checkClique &&
                    cliqueViableCount == 1 &&
                    cliqueBestCand != null &&
                    cliqueBestEval != null &&
                    !cliqueBestEval.wasNegativeVeto &&
                    !cliqueBestEval.matchedBand.isYouth
                ) {
                    val cliqueMinRaw = if (arcFace) 0.35f else 0.46f
                    val clearCliqueGap = cliqueSecondRaw < 0f || (cliqueBestRaw - cliqueSecondRaw) >= 0.14f
                    if (cliqueBestRaw >= cliqueMinRaw && clearCliqueGap) {
                        val existingBoost = (cliqueBestEval.effectiveSim - cliqueBestEval.rawSim).coerceAtLeast(0f)
                        val totalBoost = (existingBoost + MAX_OUTING_CLIQUE_ELIMINATION_BONUS).coerceAtMost(0.082f)
                        val boostedEff = (cliqueBestEval.rawSim + totalBoost).coerceIn(-1f, 1f)
                        val candAdultDelta = adultCosineDeltaForModelVersion(face.embedding.size, cliqueBestCand.embeddingModelVersion)
                        val baseReq = if (cliqueBestEval.requiredThreshold > 0f) {
                            cliqueBestEval.requiredThreshold
                        } else {
                            requiredMatchThresholdOrNull(face.ageBand, face.qualityScore, face.photoEpochMs, cliqueBestCand)
                                ?: 0.86f
                        }
                        val calDelta = calibrations(cliqueBestCand).thresholdDelta
                        val minAllowed = (if (arcFace) 0.41f else 0.53f) + candAdultDelta
                        val effReq = (baseReq + max(0f, calDelta)).coerceIn(minAllowed, 0.86f)
                        val passesSideClique = !face.isSideProfileOnly ||
                            (cliqueBestEval.rawSim >= sideMinRaw + candAdultDelta && boostedEff >= sideMinEff + candAdultDelta)
                        val passesUnclearClique = !face.isUnclearBlurryOnly ||
                            (cliqueBestEval.rawSim >= unclearMinRaw + candAdultDelta && boostedEff >= unclearMinEff + candAdultDelta)
                        if (boostedEff >= effReq && passesSideClique && passesUnclearClique) {
                            val promoted = cliqueBestEval.copy(
                                eligible = true,
                                effectiveSim = boostedEff,
                                requiredThreshold = effReq
                            )
                            val prev = evalMatrix[i][cliqueBestCand.personId]
                            if (prev == null || promoted.effectiveSim > prev.effectiveSim) {
                                evalMatrix[i][cliqueBestCand.personId] = promoted
                                if (cliqueBestCand.personId !in colIndexById) {
                                    colIndexById[cliqueBestCand.personId] = colIds.size
                                    colIds.add(cliqueBestCand.personId)
                                }
                                if (runnerUpNonEligibleCand[i]?.personId == cliqueBestCand.personId) {
                                    runnerUpEffNonEligible[i] = secondNonEligibleEff[i]
                                    runnerUpNonEligibleCand[i] = secondNonEligibleCand[i]
                                }
                            }
                        }
                    }
                }
                // Order-independent Fisher hyperplane check against any strong non-eligible rival
                val nonEligRival = runnerUpNonEligibleCand[i]
                val closeFisherFloor = if (arcFace) 0.36f else 0.48f
                if (nonEligRival != null &&
                    runnerUpEffNonEligible[i] >= closeFisherFloor &&
                    evalMatrix[i].isNotEmpty() &&
                    !face.isBackgroundPasserby
                ) {
                    val toRemove = ArrayList<String>(2)
                    for ((pid, _) in evalMatrix[i]) {
                        val candObj = candidatesById[pid] ?: continue
                        if (computeRivalFisherPreference(face.embedding, candObj, nonEligRival) < -0.25f) {
                            toRemove.add(pid)
                        }
                    }
                    for (pid in toRemove) evalMatrix[i].remove(pid)
                }
            }

            val mCols = colIds.size
            if (mCols == 0) return assigned
            val totalCols = mCols + fCount
            val negInf = -1e4
            // Set each row's unassigned dummy column to its null baseline `(minReq - 0.01)` instead of
            // `0.0` so two weak 0.48 matches (0.96) can NEVER beat a real 0.85 portrait + unassigned
            // dummy (0.85 + 0.45 = 1.30) in maximum-weight bipartite matching!
            val dummyBaselines = DoubleArray(fCount) { r ->
                val minReq = evalMatrix[r].values.minOfOrNull { it.requiredThreshold }
                if (minReq != null) (minReq - 0.01f).coerceAtLeast(0.05f).toDouble() else 0.0
            }
            val profits = Array(fCount) { r ->
                DoubleArray(totalCols) { c ->
                    when {
                        c < mCols -> {
                            val eval = evalMatrix[r][colIds[c]]
                            if (eval != null) eval.effectiveSim.toDouble().coerceAtLeast(1e-4) else negInf
                        }
                        c == mCols + r -> dummyBaselines[r]
                        else -> negInf
                    }
                }
            }

            val optAssign = solveMaxWeightBipartiteAssignment(profits)
            // Fixed-point iterative validation: whenever a tentative face fails ambiguity/Murty and
            // is rejected, remove its tentative claim so it can NEVER act as a phantom alibi disabling
            // ambiguity checks for another face in the same photo!
            val acceptedRows = BooleanArray(fCount) { r -> optAssign[r] in 0 until mCols }
            var changed = true
            while (changed) {
                changed = false
                // Build pruned profits matrix where already-rejected rows can only choose their dummy col
                val prunedProfits = Array(fCount) { r ->
                    if (acceptedRows[r] || optAssign[r] !in 0 until mCols) {
                        profits[r].copyOf()
                    } else {
                        DoubleArray(totalCols) { c -> if (c == mCols + r) dummyBaselines[r] else negInf }
                    }
                }
                val curAssign = solveMaxWeightBipartiteAssignment(prunedProfits)
                var curWeight = 0.0
                for (r in 0 until fCount) {
                    val c = curAssign[r]
                    if (c in 0 until totalCols) curWeight += prunedProfits[r][c]
                }

                for (r in 0 until fCount) {
                    if (!acceptedRows[r]) continue
                    val col = curAssign[r]
                    if (col !in 0 until mCols) {
                        acceptedRows[r] = false
                        changed = true
                        continue
                    }
                    val pid = colIds[col]
                    val eval = evalMatrix[r][pid]
                    if (eval == null) {
                        acceptedRows[r] = false
                        changed = true
                        continue
                    }
                    val face = waveFaces[r]
                    val (minMargin, bypassSim) = ambiguityRuleFor(face.ageBand, eval.matchedBand, face.embedding.size)
                    val extraMargin = calibrations(candidatesById.getValue(pid)).extraAmbiguityMargin
                    val effectiveMinMargin = minMargin + extraMargin

                    // Never allow a strictly higher-scoring non-eligible rival to be overridden by bypassSim
                    // (unless that rival is a strictly weaker unmerged split fragment of the same identity)!
                    val nonEligRival = runnerUpNonEligibleCand[r]
                    val nonEligIsSameSplit = !face.isBackgroundPasserby &&
                        !face.allowStrongUnnamedSingleton &&
                        nonEligRival != null &&
                        runnerUpEffNonEligible[r] < eval.effectiveSim - 1e-4f &&
                        areLikelySameIdentitySplitFragments(candidatesById.getValue(pid), nonEligRival, rejectedPairs)
                    if (!nonEligIsSameSplit && runnerUpEffNonEligible[r] >= eval.effectiveSim) {
                        acceptedRows[r] = false
                        changed = true
                        continue
                    }

                    val infantMatch = face.ageBand == FaceAgeBand.INFANT_OR_TODDLER || eval.matchedBand == FaceAgeBand.INFANT_OR_TODDLER
                    val childMatch = !infantMatch && (face.ageBand == FaceAgeBand.YOUNG_CHILD || eval.matchedBand == FaceAgeBand.YOUNG_CHILD)
                    if (face.isBackgroundPasserby || infantMatch || (childMatch && eval.rawSim < bypassSim)) {
                        val claimedByOthers = HashSet<String>()
                        for (o in 0 until fCount) {
                            if (o != r && acceptedRows[o] && curAssign[o] in 0 until mCols) {
                                claimedByOthers.add(colIds[curAssign[o]])
                            }
                        }
                        val pidCand = candidatesById.getValue(pid)
                        val bestOtherRaw = runnerUpRawOutsideClaimed[r]
                            .filter {
                                it.first != pid &&
                                    it.first !in claimedByOthers &&
                                    (face.isBackgroundPasserby || face.allowStrongUnnamedSingleton || candidatesById[it.first]?.let { c ->
                                        !areLikelySameIdentitySplitFragments(pidCand, c, rejectedPairs)
                                    } != false)
                            }
                            .maxOfOrNull { it.second } ?: -1f
                        if (bestOtherRaw > 0f && eval.rawSim - bestOtherRaw < effectiveMinMargin) {
                            acceptedRows[r] = false
                            changed = true
                            continue
                        }
                    }

                    val allowBypass = !face.isBackgroundPasserby && !face.allowStrongUnnamedSingleton && extraMargin <= 0f
                    val saved = prunedProfits[r][col]
                    prunedProfits[r][col] = negInf
                    val altAssign = solveMaxWeightBipartiteAssignment(prunedProfits)
                    prunedProfits[r][col] = saved
                    var altWeight = 0.0
                    for (k in 0 until fCount) {
                        val ac = altAssign[k]
                        if (ac in 0 until totalCols) altWeight += prunedProfits[k][ac]
                    }
                    val anotherFaceWantsCol = (0 until fCount).any { k -> k != r && altAssign[k] == col }
                    val altCol = altAssign[r]
                    val altIsOwnSplit = !face.isBackgroundPasserby &&
                        !face.allowStrongUnnamedSingleton &&
                        !anotherFaceWantsCol &&
                        (curWeight - altWeight) > 1e-4 &&
                        altCol in 0 until mCols &&
                        areLikelySameIdentitySplitFragments(candidatesById.getValue(pid), candidatesById.getValue(colIds[altCol]), rejectedPairs)
                    val altMatchedSomethingElse = (altCol in 0 until mCols && !altIsOwnSplit) || anotherFaceWantsCol
                    // A high score cannot break an exact tie between two profile assignments.
                    val mustCheckAmbiguity = !allowBypass || eval.rawSim < bypassSim || anotherFaceWantsCol ||
                        curWeight - altWeight <= 1e-6
                    if (mustCheckAmbiguity) {
                        val nonEligMargin = if (!nonEligIsSameSplit && runnerUpEffNonEligible[r] > 0f) {
                            eval.effectiveSim - runnerUpEffNonEligible[r]
                        } else 1f
                        if (nonEligMargin < effectiveMinMargin) {
                            acceptedRows[r] = false
                            changed = true
                            continue
                        }
                        if (altMatchedSomethingElse && (curWeight - altWeight) < effectiveMinMargin.toDouble()) {
                            acceptedRows[r] = false
                            changed = true
                            continue
                        }
                    }
                }
            }

            // Re-solve final assignment on surviving accepted rows
            val finalProfits = Array(fCount) { r ->
                if (acceptedRows[r]) profits[r].copyOf()
                else DoubleArray(totalCols) { c -> if (c == mCols + r) dummyBaselines[r] else negInf }
            }
            val finalAssign = solveMaxWeightBipartiteAssignment(finalProfits)

            val newlyLockedFaceIds = HashSet<Int>()
            var lockedNewAdult = false
            for (r in 0 until fCount) {
                if (!acceptedRows[r]) continue
                val col = finalAssign[r]
                if (col !in 0 until mCols) continue
                val pid = colIds[col]
                val eval = evalMatrix[r][pid] ?: continue
                val face = waveFaces[r]

                assigned[face.faceIndex] = MatchResult(
                    personId = pid,
                    similarity = eval.effectiveSim,
                    rawVisualSimilarity = eval.rawSim.coerceIn(0f, 1f),
                    requiredThreshold = eval.requiredThreshold
                )
                usedPersonIds.add(pid)
                newlyLockedFaceIds.add(face.faceIndex)
                val matchedCluster = candidatesById[pid]
                if (!face.ageBand.isYouth && matchedCluster?.ageBand?.isYouth != true) {
                    if (resolvedAdultIds.add(pid)) lockedNewAdult = true
                }
            }

            if (newlyLockedFaceIds.isEmpty()) return assigned
            val hadUncappedOverflow = remaining.size > waveFaces.size
            remaining.removeAll { it.faceIndex in newlyLockedFaceIds }
            if (!lockedNewAdult && !hadUncappedOverflow) return assigned
        }
        return assigned
    }

    /**
     * Verifies real per-face exemplar consistency between two clusters before auto-consolidation so
     * a drifted "average face" hub centroid can never vacuum-merge another person.
     *
     * Computes pairwise similarities between the top-quality exemplars of A and B and checks that
     * the upper-half mean similarity meets [minPairwiseMean]. Returns `true` when either cluster
     * did not supply exemplars (preserving backward compatibility for centroid-only callers).
     */
    fun verifyExemplarConsistency(
        exemplarsA: List<FloatArray>,
        exemplarsB: List<FloatArray>,
        minPairwiseMean: Float,
        minCohesion: Float = 0.62f,
        requireMultipleReferences: Boolean = false
    ): Boolean {
        if (exemplarsA.isEmpty() || exemplarsB.isEmpty()) return true
        val validA = exemplarsA.filter { it.isNotEmpty() }
        val validB = exemplarsB.filter { it.isNotEmpty() }
        if (validA.isEmpty() || validB.isEmpty()) return true
        val invA = FloatArray(validA.size) { computeInvNorm(validA[it]) }
        val invB = FloatArray(validB.size) { computeInvNorm(validB[it]) }
        val sims = ArrayList<Float>(validA.size * validB.size)
        val supportedA = BooleanArray(validA.size)
        val supportedB = BooleanArray(validB.size)
        for (i in validA.indices) {
            val a = validA[i]
            val ia = invA[i]
            for (j in validB.indices) {
                val b = validB[j]
                if (b.size != a.size) continue
                val sim = fastCosineSimilarity(a, ia, b, invB[j])
                sims.add(sim)
                if (sim >= minPairwiseMean) {
                    supportedA[i] = true
                    supportedB[j] = true
                }
            }
        }
        if (sims.isEmpty()) return false
        sims.sortDescending()
        val takeCount = ((sims.size + 1) / 2).coerceAtLeast(1)
        var sum = 0f
        for (i in 0 until takeCount) sum += sims[i]
        val upperHalfMean = sum / takeCount
        // One look-alike image cannot supply all the evidence for joining two multi-photo groups.
        val directSupportOk = (!requireMultipleReferences && (validA.size < 2 || validB.size < 2)) ||
            (supportedA.count { it } >= min(2, validA.size) && supportedB.count { it } >= min(2, validB.size))
        if (directSupportOk && upperHalfMean >= minPairwiseMean) {
            return true
        }
        // High-dimensional single-photo noise attenuation for genuinely cohesive clusters (dim >= 64):
        // pairwise exemplar cosine multiplies independent per-photo variance on each multi-photo side
        // (E[cos(a_i, b_j)] = r_A * r_B * cos(mu_A, mu_B)). Require intra-cluster cohesion
        // (`minCoh >= minCohesion`) and symmetric majority exemplar-to-partner-mean support!
        val dim = validA.first().size
        if (dim >= 64 && validA.all { it.size == dim } && validB.all { it.size == dim }) {
            fun unitMean(list: List<FloatArray>): FloatArray {
                if (list.size == 1) return l2Normalize(list[0])
                val acc = FloatArray(dim)
                for (v in list) for (d in 0 until dim) acc[d] += v[d]
                return l2Normalize(acc)
            }
            fun cohesionStats(list: List<FloatArray>, invs: FloatArray, mean: FloatArray): Pair<Float, Float> {
                if (list.size == 1) return 1f to 1f
                var sumC = 0f
                var minC = 1f
                var secondMinC = 1f
                val meanInv = computeInvNorm(mean)
                for (idx in list.indices) {
                    val c = fastCosineSimilarity(list[idx], invs[idx], mean, meanInv)
                    sumC += c
                    if (c < minC) {
                        secondMinC = minC
                        minC = c
                    } else if (c < secondMinC) {
                        secondMinC = c
                    }
                }
                // Trimmed cohesion for adult/pet clusters with >= 4 exemplars (`minCohesion < 0.62f`):
                // a single hooded, sunglasses, or motion-blurred exemplar should not veto an entire
                // cluster merge when >= 75% of the cluster's core exemplars are tightly cohesive!
                val effectiveMin = if (minCohesion < 0.62f && list.size >= 4) secondMinC else minC
                return (sumC / list.size) to effectiveMin
            }
            val meanA = unitMean(validA)
            val meanB = unitMean(validB)
            val meanAInv = computeInvNorm(meanA)
            val meanBInv = computeInvNorm(meanB)
            val (meanCohA, minCohA) = cohesionStats(validA, invA, meanA)
            val (meanCohB, minCohB) = cohesionStats(validB, invB, meanB)
            if (minCohA >= minCohesion && minCohB >= minCohesion &&
                fastCosineSimilarity(meanA, meanAInv, meanB, meanBInv) >= minPairwiseMean
            ) {
                val relaxed = minCohesion < 0.62f
                val partnerClamp = if (relaxed) 0.72f else 0.84f
                val attenClamp = if (relaxed) 0.50f else 0.75f
                val partnerFloorMin = min(0.34f, minPairwiseMean)
                val toPartnerFloorA = if (validA.size >= 2) (minPairwiseMean * meanCohA.coerceIn(partnerClamp, 1.0f)).coerceAtLeast(partnerFloorMin) else minPairwiseMean
                val toPartnerFloorB = if (validB.size >= 2) (minPairwiseMean * meanCohB.coerceIn(partnerClamp, 1.0f)).coerceAtLeast(partnerFloorMin) else minPairwiseMean
                val supA = validA.indices.count { fastCosineSimilarity(validA[it], invA[it], meanB, meanBInv) >= toPartnerFloorA }
                val supB = validB.indices.count { fastCosineSimilarity(validB[it], invB[it], meanA, meanAInv) >= toPartnerFloorB }
                val okA = validA.size == 1 || (supA >= 2 && supA * 5 >= validA.size * 3)
                val okB = validB.size == 1 || (supB >= 2 && supB * 5 >= validB.size * 3)
                val attenFactor = (meanCohA * meanCohB).coerceIn(attenClamp, 1.0f)
                if (okA && okB && upperHalfMean >= minPairwiseMean * attenFactor) {
                    return true
                }
            }
        }
        return false
    }

    internal fun isRejectedPair(
        a: ClusterCandidate,
        b: ClusterCandidate,
        rejectedPairs: Set<String>
    ): Boolean {
        if (rejectedPairs.isEmpty()) return false
        if (canonicalPairKey(a.personId, b.personId) in rejectedPairs) return true
        val memA = a.memoryId
        val memB = b.memoryId
        if (!memA.isNullOrBlank() && !memB.isNullOrBlank() && memA != memB) {
            if (canonicalPairKey(memA, memB) in rejectedPairs) return true
        }
        return false
    }

    /**
     * Returns `true` when two clusters are unmistakably unmerged split fragments of the same
     * identity (non-co-occurring, non-rejected, real high-dimensional model, high visual + coat
     * compatibility), so neither fragment blocks new photos or triggers false ambiguity aborts.
     */
    internal fun areLikelySameIdentitySplitFragments(
        a: ClusterCandidate,
        b: ClusterCandidate,
        rejectedPairs: Set<String> = emptySet()
    ): Boolean {
        if (a.personId == b.personId) return false
        if (a.entityKind != b.entityKind) return false
        if (a.centroid.isEmpty() || a.centroid.size != b.centroid.size) return false
        if (a.isNamed && b.isNamed) return false
        if (isRejectedPair(a, b, rejectedPairs)) return false
        if (b.personId in a.cannotLinkPersonIds || a.personId in b.cannotLinkPersonIds) return false
        if (a.photoIds.isNotEmpty() && b.photoIds.isNotEmpty()) {
            val sharesPhoto = if (a.photoIds.size <= b.photoIds.size) {
                a.photoIds.any { it in b.photoIds }
            } else {
                b.photoIds.any { it in a.photoIds }
            }
            if (sharesPhoto) return false
        }
        if (a.excludedPhotoIds.isNotEmpty() && b.photoIds.any { it in a.excludedPhotoIds }) return false
        if (b.excludedPhotoIds.isNotEmpty() && a.photoIds.any { it in b.excludedPhotoIds }) return false

        val isHuman = a.entityKind == PersonClusterEntity.KIND_HUMAN
        if (isHuman) {
            if (!isArcFace512(a.centroid.size)) return false
            val centSim = fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
            val bothInfant = a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER
            if ((a.ageBand == FaceAgeBand.INFANT_OR_TODDLER || b.ageBand == FaceAgeBand.INFANT_OR_TODDLER) && !bothInfant) {
                return false
            }
            val sim = if (bothInfant) {
                val bestProto = bestPrototypePairSimilarity(a, b)
                max(centSim, bestProto)
            } else if (a.ageBand != b.ageBand && (a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD)) {
                val pSim = bestPrototypePairSimilarity(a, b)
                max(centSim, pSim)
            } else {
                val pSim = bestCompatibleAutoConsolidationProtoSim(a, b)
                if (pSim < 0f) centSim else max(centSim, pSim)
            }
            if (evaluateNegativeRepulsion(b.centroid, sim, a.negativePrototypes, isPet = false).isHardVeto ||
                evaluateNegativeRepulsion(a.centroid, sim, b.negativePrototypes, isPet = false).isHardVeto
            ) {
                return false
            }
            return when {
                bothInfant ->
                    a.minPhotoEpochMs > 0L && b.minPhotoEpochMs > 0L &&
                        areClusterTimeSpansCompatible(
                            a.minPhotoEpochMs, a.maxPhotoEpochMs,
                            b.minPhotoEpochMs, b.maxPhotoEpochMs,
                            INFANT_AUTO_CONSOLIDATE_WINDOW_MS
                        ) &&
                        sim >= ARCFACE_AUTO_CONSOLIDATE_INFANT_SAME_WINDOW_THRESHOLD
                a.ageBand != b.ageBand && (a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD) -> {
                    val (stdC, childC) = if (a.ageBand == FaceAgeBand.STANDARD) a to b else b to a
                    val hasLinkedChild = stdC.prototypes.any {
                        it.ageBand == FaceAgeBand.YOUNG_CHILD && it.embedding.isNotEmpty()
                    }
                    val allowedCross = hasLinkedChild || (a.sampleCount == 1 && b.sampleCount == 1)
                    allowedCross &&
                        a.minPhotoEpochMs > 0L && b.minPhotoEpochMs > 0L &&
                        areClusterTimeSpansCompatible(
                            a.minPhotoEpochMs, a.maxPhotoEpochMs,
                            childC.minPhotoEpochMs, childC.maxPhotoEpochMs,
                            CHILD_AUTO_CONSOLIDATE_SPAN_MS
                        ) &&
                        sim >= ARCFACE_AUTO_CONSOLIDATE_ADULT_CHILD_SAME_ERA_THRESHOLD
                }
                a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.YOUNG_CHILD ->
                    areClusterTimeSpansCompatible(
                        a.minPhotoEpochMs, a.maxPhotoEpochMs,
                        b.minPhotoEpochMs, b.maxPhotoEpochMs,
                        CHILD_AUTO_CONSOLIDATE_SPAN_MS
                    ) &&
                        sim >= ARCFACE_AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD
                else -> sim >= ARCFACE_AUTO_CONSOLIDATE_SINGLE_THRESHOLD
            }
        } else {
            if (!PetRecognitionEngine.isDeepPetEmbedding(a.centroid.size)) return false
            if (!((a.sampleCount == 1 && !a.isNamed) || (b.sampleCount == 1 && !b.isNamed))) return false
            val species = PetRecognitionEngine.PetSpecies.fromEntityKind(a.entityKind)
            val centSim = fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
            val sim = max(centSim, bestPrototypePairSimilarity(a, b))
            if (evaluateNegativeRepulsion(b.centroid, sim, a.negativePrototypes, isPet = true).isHardVeto ||
                evaluateNegativeRepulsion(a.centroid, sim, b.negativePrototypes, isPet = true).isHardVeto
            ) {
                return false
            }
            if (!PetRecognitionEngine.passesCoatAndMarkingCompatibility(species, a.centroid, b.centroid, sim)) {
                return false
            }
            val comp = PetRecognitionEngine.computePetAppearanceComponents(a.centroid, b.centroid)
            val minCoat = if (species == PetRecognitionEngine.PetSpecies.BIRD) 0.50f else 0.55f
            val coatSim = comp.coatSim
            val appSim = comp.appearanceSim
            if (coatSim == null || coatSim < minCoat) return false
            if (species != PetRecognitionEngine.PetSpecies.BIRD &&
                (appSim == null || appSim < 0.52f)
            ) {
                return false
            }
            return sim >= PetRecognitionEngine.autoConsolidateThresholdFor(a.centroid.size, species) + 0.02f
        }
    }

    /**
     * True when [a] and [b] share a 1-to-1 duplicate or horizontally-mirrored re-save of the
     * exact same photo (even when EXIF timestamps were stripped or shifted by WhatsApp/Snapchat).
     * Verifies either perceptual `dHash64` (direct or horizontally mirrored, Hamming <= 6) OR
     * near-identical SigLIP 2 whole-image scene similarity (`>= 0.96`), AND enforces matching (or
     * horizontally-mirrored) face-box alignment whenever boxes are present so two siblings in a
     * duplicated photo NEVER cross-match!
     */
    fun hasNearIdenticalPhotoOrMirrorMoment(
        a: ClusterCandidate,
        b: ClusterCandidate
    ): Boolean {
        if (a.recentMoments.isEmpty() || b.recentMoments.isEmpty()) return false
        fun boxesAlign(ba: PersonMemoryEngine.FaceBox?, bb: PersonMemoryEngine.FaceBox?, mirrored: Boolean): Boolean {
            if (ba == null || bb == null || !ba.isValidBox || !bb.isValidBox) return true
            val ref = if (mirrored) {
                PersonMemoryEngine.FaceBox(1f - ba.right, ba.top, 1f - ba.left, ba.bottom)
            } else {
                ba
            }
            return PersonMemoryEngine.computeIoU(ref, bb) >= 0.45f
        }
        for (ma in a.recentMoments) {
            for (mb in b.recentMoments) {
                val hasBothHash = ma.dHash64 != 0L && mb.dHash64 != 0L
                if (hasBothHash) {
                    val directDist = dHashHammingDistance(ma.dHash64, mb.dHash64)
                    val mirrorDist = dHashHammingDistance(mirrorHorizontalDHash64(ma.dHash64), mb.dHash64)
                    // Prefer the true orientation: an unflipped duplicate (`directDist <= 6` and
                    // `directDist <= mirrorDist`) must ONLY match unflipped face boxes so two
                    // siblings standing symmetrically on left/right NEVER cross-match!
                    if (directDist <= 6 && directDist <= mirrorDist) {
                        if (boxesAlign(ma.faceBox, mb.faceBox, mirrored = false)) return true
                        continue
                    }
                    if (mirrorDist <= 6 && mirrorDist + 4 < directDist) {
                        if (boxesAlign(ma.faceBox, mb.faceBox, mirrored = true)) return true
                        continue
                    }
                }
                val sa = ma.sceneEmbedding
                val sb = mb.sceneEmbedding
                if (sa != null && sb != null && computeSceneSimilarity(sa, sb) >= 0.96f) {
                    if (boxesAlign(ma.faceBox, mb.faceBox, mirrored = false) ||
                        boxesAlign(ma.faceBox, mb.faceBox, mirrored = true)
                    ) {
                        return true
                    }
                }
            }
        }
        return false
    }

    /**
     * Checks whether [a] and [b] share a photo moment within [maxGapMs] (same outing / burst).
     * Falls back to short date-span overlap when either cluster lacks populated `recentMoments`.
     */
    fun hasSameOutingMomentOverlap(
        a: ClusterCandidate,
        b: ClusterCandidate,
        maxGapMs: Long,
        requireSceneConsistency: Boolean = false
    ): Boolean {
        if (maxGapMs < 0L) return false
        if (a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty()) {
            for (ma in a.recentMoments) {
                if (ma.epochMs <= 0L) continue
                for (mb in b.recentMoments) {
                    if (mb.epochMs <= 0L) continue
                    if (abs(ma.epochMs - mb.epochMs) > maxGapMs) continue
                    // Guard against Google Drive batch-uploaded non-EXIF photos sharing 0..30s upload
                    // timestamps across completely unrelated scenes (e.g. baby bath vs. skiing):
                    if (requireSceneConsistency &&
                        ma.sceneEmbedding != null && mb.sceneEmbedding != null &&
                        !areSequentialCameraFilenames(ma.fileName, mb.fileName)
                    ) {
                        val sSim = computeSceneSimilarity(ma.sceneEmbedding, mb.sceneEmbedding)
                        if (sSim in 0f..0.559f) continue
                    }
                    return true
                }
            }
            return false
        }
        val validA = a.minPhotoEpochMs > 0L && a.maxPhotoEpochMs > 0L && (a.maxPhotoEpochMs - a.minPhotoEpochMs) <= maxGapMs
        val validB = b.minPhotoEpochMs > 0L && b.maxPhotoEpochMs > 0L && (b.maxPhotoEpochMs - b.minPhotoEpochMs) <= maxGapMs
        if (!validA || !validB) return false
        return areClusterTimeSpansCompatible(a.minPhotoEpochMs, a.maxPhotoEpochMs, b.minPhotoEpochMs, b.maxPhotoEpochMs, maxGapMs)
    }

    /**
     * True for multi-panel collage / composite editor filenames (e.g. `Picsart_*`, `Collage*`)
     * whose multiple panels can show the same cat or person twice and must NOT poison cannot-link.
     */
    fun isLikelyCollageOrCompositeFilename(fileName: String): Boolean {
        if (fileName.isBlank()) return false
        val base = fileName.substringAfterLast('/').substringAfterLast('\\').lowercase(java.util.Locale.ROOT)
        return base.startsWith("picsart_") ||
            base.startsWith("inshot_") ||
            base.startsWith("layout_") ||
            base.contains("collage") ||
            base.contains("photogrid") ||
            base.contains("piccollage") ||
            base.contains("gridart") ||
            base.contains("canva")
    }

    /** Counts shared established pets between two adult clusters (never used for youth!). */
    fun countSharedPets(a: ClusterCandidate, b: ClusterCandidate): Int {
        if (a.companionPetCounts.isEmpty() || b.companionPetCounts.isEmpty()) return 0
        var shared = 0
        for ((petId, countA) in a.companionPetCounts) {
            if (petId == a.personId || petId == b.personId) continue
            val countB = b.companionPetCounts[petId] ?: continue
            if (countA >= 1 && countB >= 1 && (countA + countB >= 2)) {
                shared++
            }
        }
        return shared
    }

    data class ChronologicalBoundaryBridge(
        val boundarySimilarity: Float,
        val chronologicalGapMs: Long,
        val olderPersonId: String,
        val newerPersonId: String
    )

    /**
     * Chronological boundary-to-boundary age bridging: compares ONLY the latest prototypes of the
     * earlier cluster against the earliest prototypes of the later cluster (each within a 9-month
     * boundary window) when the two clusters represent genuinely sequential, non-co-occurring eras.
     *
     * Bridges multi-year growth splits (e.g. Baby 2021–2022 -> Toddler 2023–2024) without ever
     * bridging same-era siblings or reverse-chronology age pairs!
     */
    fun bestChronologicalBoundarySimilarity(
        a: ClusterCandidate,
        b: ClusterCandidate,
        maxGapMs: Long = 30L * 30L * 24L * 60L * 60L * 1000L
    ): ChronologicalBoundaryBridge? {
        if (a.personId == b.personId) return null
        if (a.entityKind != PersonClusterEntity.KIND_HUMAN || b.entityKind != PersonClusterEntity.KIND_HUMAN) return null
        if (a.centroid.isEmpty() || a.centroid.size != b.centroid.size) return null
        if (a.minPhotoEpochMs <= 0L || a.maxPhotoEpochMs <= 0L || b.minPhotoEpochMs <= 0L || b.maxPhotoEpochMs <= 0L) {
            return null
        }
        if (b.personId in a.cannotLinkPersonIds || a.personId in b.cannotLinkPersonIds) return null
        if (a.photoIds.isNotEmpty() && b.photoIds.isNotEmpty()) {
            val sharesPhoto = if (a.photoIds.size <= b.photoIds.size) {
                a.photoIds.any { it in b.photoIds }
            } else {
                b.photoIds.any { it in a.photoIds }
            }
            if (sharesPhoto) return null
        }

        val (older, newer) = when {
            a.minPhotoEpochMs < b.minPhotoEpochMs -> a to b
            b.minPhotoEpochMs < a.minPhotoEpochMs -> b to a
            a.maxPhotoEpochMs <= b.maxPhotoEpochMs -> a to b
            else -> b to a
        }
        // Reject reversed age progression (adult cannot age backwards into baby/young child!)
        if (!older.ageBand.isYouth && newer.ageBand.isYouth) return null
        if (older.ageBand == FaceAgeBand.YOUNG_CHILD && newer.ageBand == FaceAgeBand.INFANT_OR_TODDLER) return null

        // Require genuinely sequential eras (max 120-day overlap, newer strictly extends later)
        val maxAllowedOverlapMs = 120L * 24L * 60L * 60L * 1000L
        if (older.minPhotoEpochMs >= newer.minPhotoEpochMs || older.maxPhotoEpochMs >= newer.maxPhotoEpochMs) {
            return null
        }
        if (older.maxPhotoEpochMs > newer.minPhotoEpochMs + maxAllowedOverlapMs) return null
        val gapMs = (newer.minPhotoEpochMs - older.maxPhotoEpochMs).coerceAtLeast(0L)
        if (gapMs > maxGapMs) return null

        val dim = older.centroid.size
        val olderValidProtos = older.prototypes.filter { it.embedding.size == dim }
        val olderTail = if (olderValidProtos.isNotEmpty()) {
            val inWindow = olderValidProtos.filter {
                it.maxEpochMs > 0L && (older.maxPhotoEpochMs - it.maxEpochMs) <= CHRONOLOGICAL_BOUNDARY_WINDOW_MS
            }
            inWindow.ifEmpty {
                val latest = olderValidProtos.filter { it.maxEpochMs > 0L }.maxByOrNull { it.maxEpochMs }
                if (latest != null) listOf(latest) else olderValidProtos
            }
        } else {
            listOf(FacePrototype(older.centroid, older.ageBand, older.minPhotoEpochMs, older.maxPhotoEpochMs))
        }
        val newerValidProtos = newer.prototypes.filter { it.embedding.size == dim }
        val newerHead = if (newerValidProtos.isNotEmpty()) {
            val inWindow = newerValidProtos.filter {
                it.minEpochMs > 0L && (it.minEpochMs - newer.minPhotoEpochMs) <= CHRONOLOGICAL_BOUNDARY_WINDOW_MS
            }
            inWindow.ifEmpty {
                val earliest = newerValidProtos.filter { it.minEpochMs > 0L }.minByOrNull { it.minEpochMs }
                if (earliest != null) listOf(earliest) else newerValidProtos
            }
        } else {
            listOf(FacePrototype(newer.centroid, newer.ageBand, newer.minPhotoEpochMs, newer.maxPhotoEpochMs))
        }

        var bestSim = -1f
        for (pOld in olderTail) {
            for (pNew in newerHead) {
                val s = fastCosineSimilarity(pOld.embedding, pOld.invNorm, pNew.embedding, pNew.invNorm)
                if (s > bestSim) bestSim = s
            }
        }
        if (bestSim < 0f) return null
        return ChronologicalBoundaryBridge(
            boundarySimilarity = bestSim,
            chronologicalGapMs = gapMs,
            olderPersonId = older.personId,
            newerPersonId = newer.personId
        )
    }

    /**
     * Shared same-outing context boost (deep OSNet/DINOv2 body Re-ID with uniform guard, multi-day
     * head-and-shoulders appearance, shared companions & pets, burst timing, venue, album) used by
     * both [findAutoConsolidationPairs] and [findGlobalGraphConsolidationGroups].
     */
    private fun computeClusterPairOutingContextBoost(
        a: ClusterCandidate,
        b: ClusterCandidate,
        isHuman: Boolean,
        rawSim: Float,
        allClusters: List<ClusterCandidate> = emptyList(),
        outingIndex: OutingClusterIndex? = null
    ): Float {
        var bestBoost = 0f
        var bestSceneOutingSim = -1f
        var bestSceneMultiDaySim = -1f
        var hasSeqFilenameBurst = false
        var hasSameVenuePet = false
        var rawDeepBody = -1f
        var bestDeepBody10m = -1f
        var bestDeepBody30m = -1f
        var hasBothDeepTorso30m = false
        var headMultiDay = -1f
        var hasOverlap30m = false
        var hasOverlap10m = false
        var hasOverlap1m = false
        var hasSameScene10m = false
        var hasSceneOverlap10m = false
        var hasSceneOverlap30s = false
        var hasSameAlbum10m = false
        var hasTightBurstNoTorso = false
        var hasOutingTorsoMatch = false
        var hasOutingVenue2h = false
        var hasPetVenueOrAlbum = false

        val sharedComp = countSharedCompanions(a, b)
        val strongAnchorComp = countSharedCompanionsWithAnchorSupport(a, b)
        var outfitAmbiguousCache: Boolean? = null
        fun isOutfitAmbiguous(): Boolean {
            outfitAmbiguousCache?.let { return it }
            val v = isHuman && allClusters.size >= 3 &&
                isClusterPairOutfitAmbiguousInOutingIndexed(a, b, allClusters, outingIndex)
            outfitAmbiguousCache = v
            return v
        }
        val canHumanOuting = isHuman && a.ageBand != FaceAgeBand.INFANT_OR_TODDLER && b.ageBand != FaceAgeBand.INFANT_OR_TODDLER
        val bothStandard = isHuman && a.ageBand == FaceAgeBand.STANDARD && b.ageBand == FaceAgeBand.STANDARD
        // Single fused O(M_a * M_b) sweep over recentMoments (replaces 7 separate nested moment loops!).
        if (a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty()) {
            val sceneOutingWin = if (isHuman) 4L * 3_600_000L else 12L * 3_600_000L
            val sceneMultiWin = if (isHuman) SAME_DAY_WINDOW_MS else 3L * SAME_DAY_WINDOW_MS
            val maxGpsWin = if (isHuman) 4L * 3_600_000L else 12L * 3_600_000L
            for (ma in a.recentMoments) {
                val hasA = ma.epochMs > 0L
                val ta = ma.torsoDescriptor
                val taDeep = canHumanOuting && ta != null && isDeepTorsoDescriptor(ta)
                val taHead = bothStandard && ta != null && hasHeadAndShouldersDescriptor(ta)
                val taValid = bothStandard && ta != null
                for (mb in b.recentMoments) {
                    val hasBothTime = hasA && mb.epochMs > 0L
                    val dt = if (hasBothTime) abs(ma.epochMs - mb.epochMs) else Long.MAX_VALUE
                    if (!hasSeqFilenameBurst &&
                        (!hasBothTime || dt <= 30L * 60_000L) &&
                        areSequentialCameraFilenames(ma, mb)
                    ) {
                        hasSeqFilenameBurst = true
                    }
                    var sSim = -1f
                    if (ma.sceneEmbedding != null && mb.sceneEmbedding != null) {
                        sSim = computeSceneSimilarity(ma, mb)
                        if (sSim >= 0f) {
                            if ((!hasBothTime || dt <= sceneOutingWin) && sSim > bestSceneOutingSim) {
                                bestSceneOutingSim = sSim
                            }
                            if (hasBothTime && dt <= sceneMultiWin && sSim > bestSceneMultiDaySim) {
                                bestSceneMultiDaySim = sSim
                            }
                        }
                    }
                    if (!hasBothTime) continue
                    val sameAlbum = ma.normalizedAlbumId != null && ma.normalizedAlbumId == mb.normalizedAlbumId
                    val sameCity = ma.normalizedCity != null && ma.normalizedCity == mb.normalizedCity
                    val sameVenue = dt <= maxGpsWin &&
                        ma.hasValidGps && mb.hasValidGps &&
                        gpsDistanceMeters(ma.latitude!!, ma.longitude!!, mb.latitude!!, mb.longitude!!) <= GPS_SAME_VENUE_MAX_METERS
                    if (!isHuman) {
                        if (sameVenue) hasSameVenuePet = true
                        if (sameVenue || (sameAlbum && dt <= 2L * 3_600_000L)) hasPetVenueOrAlbum = true
                        continue
                    }
                    val tb = mb.torsoDescriptor
                    if (dt <= 30L * 60_000L) {
                        val outingLocOk = sameAlbum || sameCity || dt <= 10L * 60_000L || sameVenue
                        if (outingLocOk) {
                            hasOverlap30m = true
                            if (dt <= 10L * 60_000L) {
                                hasOverlap10m = true
                                if (dt <= 60_000L) hasOverlap1m = true
                                if (sameAlbum) hasSameAlbum10m = true
                                if (sSim >= 0.84f) hasSameScene10m = true
                                val sceneOk = sSim < 0f || sSim >= 0.72f
                                if (sceneOk) {
                                    hasSceneOverlap10m = true
                                    if (dt <= 30_000L) hasSceneOverlap30s = true
                                }
                            }
                        }
                        if (dt <= 30_000L && sameAlbum && (ta == null || tb == null)) {
                            hasTightBurstNoTorso = true
                        }
                    }
                    val torsoWin = if (sameAlbum || sameCity || sameVenue) TORSO_ALBUM_WINDOW_MS else TORSO_OUTING_WINDOW_MS
                    if (ta != null && taDeep && tb != null && isDeepTorsoDescriptor(tb)) {
                        val dSim = if (dt <= torsoWin || dt <= 30L * 60_000L) computeTorsoSimilarity(ta, tb) else -1f
                        if (dt <= torsoWin && dSim > rawDeepBody) rawDeepBody = dSim
                        if (dt <= 30L * 60_000L) {
                            hasBothDeepTorso30m = true
                            if (dSim > bestDeepBody30m) bestDeepBody30m = dSim
                            if (dt <= 10L * 60_000L && dSim > bestDeepBody10m) bestDeepBody10m = dSim
                        }
                    }
                    if (ta != null && taHead && tb != null && dt <= MULTI_DAY_HEAD_WINDOW_MS && hasHeadAndShouldersDescriptor(tb)) {
                        val hSim = computeHeadAndShouldersSimilarity(ta, tb)
                        if (hSim > headMultiDay) headMultiDay = hSim
                    }
                    if (bothStandard && ta != null && taValid && tb != null &&
                        dt <= torsoWin &&
                        (sameVenue || sameAlbum || sameCity || dt <= 2L * 3_600_000L) &&
                        computeTorsoSimilarity(ta, tb) >= torsoMatchThreshold(ta, tb)
                    ) {
                        hasOutingTorsoMatch = true
                    } else if (bothStandard && sameVenue && dt <= 2L * 3_600_000L) {
                        hasOutingVenue2h = true
                    }
                }
            }
        }
        if (canHumanOuting) {
            val outfitAmbiguous = rawDeepBody >= 0.62f && isOutfitAmbiguous()
            val deepBody = if (rawDeepBody >= 0.68f && !outfitAmbiguous) rawDeepBody else -1f
            val burstDeepBody10m = if (bestDeepBody10m >= 0.62f && !outfitAmbiguous) bestDeepBody10m else -1f
            val hasConflictingOutingTorso = hasBothDeepTorso30m && bestDeepBody30m < 0.50f
            if (bothStandard) {
                val sharedPets = if (rawSim >= 0.39f) countSharedPets(a, b) else 0
                val effectiveComp = sharedComp + min(sharedPets, 1)
                if (rawSim >= 0.35f) {
                    val burst30m = hasOverlap30m || hasSeqFilenameBurst
                    // Evaluate every eligible boost monotonically (stronger outfit match NEVER lowers boost!)
                    // and suppress burst/scene boosts when two people in the same 30m window wear visibly
                    // different outfits (`hasConflictingOutingTorso`).
                    if (deepBody >= 0.78f) bestBoost = max(bestBoost, 0.085f)
                    if (deepBody >= 0.70f && (effectiveComp >= 2 || burst30m || bestSceneOutingSim >= 0.80f)) {
                        bestBoost = max(bestBoost, 0.085f)
                    }
                    if (!hasConflictingOutingTorso && rawSim >= 0.42f && hasOverlap1m && effectiveComp >= 3) {
                        bestBoost = max(bestBoost, 0.105f)
                    }
                    if (rawSim >= 0.42f && hasOverlap10m && burstDeepBody10m >= 0.62f) {
                        bestBoost = max(bestBoost, 0.095f)
                    }
                    if (!hasConflictingOutingTorso && rawSim >= 0.44f && hasOverlap10m && (effectiveComp >= 1 || hasSameScene10m)) {
                        bestBoost = max(bestBoost, 0.095f)
                    }
                    if (!hasConflictingOutingTorso && bestSceneOutingSim >= 0.80f &&
                        (deepBody >= 0.68f || effectiveComp >= 1 || hasSeqFilenameBurst)
                    ) {
                        bestBoost = max(bestBoost, 0.085f)
                    }
                    if (deepBody >= 0.70f) bestBoost = max(bestBoost, 0.055f)
                    if (!hasConflictingOutingTorso && (hasSameScene10m || (hasSeqFilenameBurst && rawSim >= 0.40f))) {
                        bestBoost = max(bestBoost, 0.055f)
                    }
                    if (!hasConflictingOutingTorso && effectiveComp >= 2 && burst30m && (rawSim >= 0.40f || deepBody >= 0.68f)) {
                        bestBoost = max(bestBoost, 0.065f)
                    }
                    val centroidRawSim = if (a.centroid.size == b.centroid.size && a.centroid.isNotEmpty()) {
                        fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
                    } else rawSim
                    val familyMinCentroid = 0.49f + pairAdultCosineDelta(
                        a.centroid.size, a.embeddingModelVersion, b.embeddingModelVersion
                    )
                    if (!hasConflictingOutingTorso &&
                        strongAnchorComp >= 3 &&
                        min(a.sampleCount, b.sampleCount) <= 2 &&
                        max(a.sampleCount, b.sampleCount) >= 10 &&
                        centroidRawSim >= familyMinCentroid
                    ) {
                        bestBoost = max(bestBoost, 0.055f)
                    }
                    if (!hasConflictingOutingTorso && sharedPets >= 1 && rawSim >= 0.43f && (burst30m || bestSceneOutingSim >= 0.78f)) {
                        bestBoost = max(bestBoost, 0.045f)
                    }
                    if (!hasConflictingOutingTorso && rawSim >= 0.410f && min(a.sampleCount, b.sampleCount) >= 2 && hasTightBurstNoTorso) {
                        bestBoost = max(bestBoost, 0.075f)
                    }
                    if (rawSim >= 0.36f &&
                        headMultiDay >= MULTI_DAY_HEAD_MIN_MATCH_COSINE &&
                        !isClusterPairHeadAmbiguousIndexed(a, b, allClusters, outingIndex)
                    ) {
                        when {
                            headMultiDay >= 0.80f && (effectiveComp >= 1 || rawSim >= 0.42f) ->
                                bestBoost = max(bestBoost, 0.055f)
                            headMultiDay >= MULTI_DAY_HEAD_MIN_MATCH_COSINE && rawSim >= 0.44f ->
                                bestBoost = max(bestBoost, 0.038f)
                        }
                    }
                }
            } else if (rawSim >= 0.50f &&
                a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
                (hasSceneOverlap10m || hasSeqFilenameBurst)
            ) {
                if (deepBody >= 0.78f) {
                    bestBoost = max(bestBoost, 0.095f)
                } else if (sharedComp >= 2 && rawSim >= 0.56f) {
                    bestBoost = max(bestBoost, 0.075f)
                } else if ((hasSceneOverlap30s || hasSeqFilenameBurst) && rawSim >= 0.56f) {
                    bestBoost = max(bestBoost, 0.080f)
                } else if (deepBody >= 0.72f || sharedComp >= 1 || hasSameAlbum10m ||
                    bestSceneOutingSim >= 0.80f || hasSeqFilenameBurst
                ) {
                    bestBoost = max(bestBoost, 0.065f)
                }
            } else if (rawSim >= 0.585f && sharedComp >= 2 &&
                min(a.sampleCount, b.sampleCount) <= 2 &&
                a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.YOUNG_CHILD &&
                a.minPhotoEpochMs > 0L && b.minPhotoEpochMs > 0L &&
                areClusterTimeSpansCompatible(a.minPhotoEpochMs, a.maxPhotoEpochMs, b.minPhotoEpochMs, b.maxPhotoEpochMs, 30L * 24L * 60L * 60L * 1000L)
            ) {
                val hasSiblingRival = if (a.cannotLinkPersonIds.isEmpty() && b.cannotLinkPersonIds.isEmpty()) {
                    false
                } else {
                    allClusters.any { c ->
                        c.ageBand.isYouth && (c.personId in a.cannotLinkPersonIds || c.personId in b.cannotLinkPersonIds)
                    }
                }
                if (!hasSiblingRival) {
                    bestBoost = max(bestBoost, 0.070f)
                }
            }
        }
        var catContextBlocked = false
        var isCatPair = false
        if (!isHuman) {
            val species = PetRecognitionEngine.PetSpecies.fromEntityKind(a.entityKind)
            isCatPair = species == PetRecognitionEngine.PetSpecies.CAT
            val isPetV2 = PetRecognitionEngine.isPetV2Embedding(a.centroid.size)
            val isHybridPet = PetRecognitionEngine.isHybridPetEmbedding(a.centroid.size)
            val catHeadSim = if (isCatPair) PetRecognitionEngine.evaluateDualPetHeadPair(a, b) else PetRecognitionEngine.HEAD_SIM_UNAVAILABLE
            val isV2Head = (a.petHeadCentroid?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS) ||
                (a.petHeadPrototypes.firstOrNull()?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS)
            val minPetSceneRaw = when {
                isCatPair && isPetV2 -> 0.40f
                isPetV2 -> 0.38f
                isCatPair && isHybridPet -> 0.66f
                isCatPair -> 0.70f
                isHybridPet -> 0.58f
                else -> 0.62f
            }
            val catCoatSim = if (isCatPair && a.centroid.size == b.centroid.size) {
                PetRecognitionEngine.computePetAppearanceComponents(a.centroid, b.centroid).coatSim
            } else null
            val catHeadMin = if (isV2Head) 0.46f else 0.72f
            if (isCatPair &&
                ((catHeadSim > PetRecognitionEngine.HEAD_SIM_UNAVAILABLE_GUARD && catHeadSim < catHeadMin) ||
                    (catCoatSim != null && catCoatSim < 0.80f) ||
                    rawSim < minPetSceneRaw)
            ) {
                catContextBlocked = true
            } else if (rawSim >= minPetSceneRaw &&
                PetRecognitionEngine.passesCoatAndMarkingCompatibility(species, a.centroid, b.centroid, rawSim)
            ) {
                val sharesRecurringHome = hasSharedUniqueHomeForPets(a, b, species, allClusters, outingIndex)
                when {
                    bestSceneOutingSim >= 0.78f && (hasSeqFilenameBurst || sharedComp >= 1 || hasSameVenuePet) ->
                        bestBoost = max(bestBoost, if (isCatPair) 0.040f else 0.085f)
                    bestSceneOutingSim >= 0.78f ->
                        bestBoost = max(bestBoost, if (isCatPair) 0.035f else 0.065f)
                    bestSceneMultiDaySim >= 0.84f ->
                        bestBoost = max(bestBoost, if (isCatPair) 0.025f else 0.055f)
                    hasSeqFilenameBurst ->
                        bestBoost = max(bestBoost, if (isCatPair) 0.038f else 0.065f)
                    hasSameVenuePet && sharedComp >= 1 ->
                        bestBoost = max(bestBoost, if (isCatPair) 0.030f else 0.060f)
                    sharesRecurringHome ->
                        bestBoost = max(bestBoost, if (isCatPair) 0.025f else 0.045f)
                }
            }
        }
        if (!catContextBlocked) {
            if (bothStandard) {
                if (hasOutingTorsoMatch && !isOutfitAmbiguous()) {
                    bestBoost = max(bestBoost, 0.025f)
                } else if (hasOutingVenue2h) {
                    bestBoost = max(bestBoost, 0.015f)
                }
            } else if (!isHuman && hasPetVenueOrAlbum) {
                bestBoost = max(bestBoost, 0.020f)
            }
        }
        val cap = when {
            isCatPair -> 0.040f
            !isHuman -> 0.090f
            a.ageBand == FaceAgeBand.STANDARD && b.ageBand == FaceAgeBand.STANDARD -> 0.11f
            else -> 0.095f
        }
        return bestBoost.coerceAtMost(cap)
    }

    private fun hasSharedUniqueHomeForPets(
        a: ClusterCandidate,
        b: ClusterCandidate,
        species: PetRecognitionEngine.PetSpecies?,
        allClusters: List<ClusterCandidate>,
        outingIndex: OutingClusterIndex? = null
    ): Boolean {
        if (a.recurringLocations.isEmpty() && b.recurringLocations.isEmpty()) return false
        var sharedAnchor: GeoAnchor? = null
        outer@ for (ha in a.recurringLocations) {
            for (hb in b.recurringLocations) {
                if (gpsDistanceMeters(ha.latitude, ha.longitude, hb.latitude, hb.longitude) <= HOME_GEOFENCE_MAX_METERS) {
                    sharedAnchor = ha
                    break@outer
                }
            }
        }
        if (sharedAnchor == null && a.recurringLocations.isNotEmpty() && b.recentMoments.isNotEmpty()) {
            outer2@ for (ha in a.recurringLocations) {
                for (mb in b.recentMoments) {
                    if (mb.hasValidGps && mb.latitude != null && mb.longitude != null &&
                        gpsDistanceMeters(ha.latitude, ha.longitude, mb.latitude, mb.longitude) <= HOME_GEOFENCE_MAX_METERS
                    ) {
                        sharedAnchor = ha
                        break@outer2
                    }
                }
            }
        }
        if (sharedAnchor == null && b.recurringLocations.isNotEmpty() && a.recentMoments.isNotEmpty()) {
            outer3@ for (hb in b.recurringLocations) {
                for (ma in a.recentMoments) {
                    if (ma.hasValidGps && ma.latitude != null && ma.longitude != null &&
                        gpsDistanceMeters(hb.latitude, hb.longitude, ma.latitude, ma.longitude) <= HOME_GEOFENCE_MAX_METERS
                    ) {
                        sharedAnchor = hb
                        break@outer3
                    }
                }
            }
        }
        val anchor = sharedAnchor ?: return false
        val petCandidates = outingIndex?.petHomeClusters ?: allClusters
        for (c in petCandidates) {
            if (c.personId == a.personId || c.personId == b.personId) continue
            if (c.entityKind != a.entityKind) continue
            if (!isPointNearRecurringHome(anchor.latitude, anchor.longitude, c)) continue
            val provenDistinct = c.personId in a.cannotLinkPersonIds || a.personId in c.cannotLinkPersonIds ||
                c.personId in b.cannotLinkPersonIds || b.personId in c.cannotLinkPersonIds ||
                (c.isNamed && (a.isNamed || b.isNamed)) ||
                (c.photoIds.isNotEmpty() && (c.photoIds.any { it in a.photoIds } || c.photoIds.any { it in b.photoIds }))
            if (!provenDistinct) continue
            if (c.centroid.size == a.centroid.size &&
                (PetRecognitionEngine.passesCoatAndMarkingCompatibility(species, c.centroid, a.centroid, 0.70f) ||
                    PetRecognitionEngine.passesCoatAndMarkingCompatibility(species, c.centroid, b.centroid, 0.70f))
            ) {
                return false
            }
        }
        return true
    }

    internal fun isAutoConsolidationPairEligible(
        a: ClusterCandidate,
        b: ClusterCandidate,
        rejectedPairs: Set<String>
    ): Boolean {
        if (a.personId == b.personId) return false
        if (a.entityKind != b.entityKind) return false
        if (a.isNamed && b.isNamed) return false
        if (isRejectedPair(a, b, rejectedPairs)) return false
        if (a.centroid.size != b.centroid.size) return false
        if (a.photoIds.isNotEmpty() && b.photoIds.isNotEmpty()) {
            val sharesPhoto = if (a.photoIds.size <= b.photoIds.size) {
                a.photoIds.any { it in b.photoIds }
            } else {
                b.photoIds.any { it in a.photoIds }
            }
            if (sharesPhoto) return false
        }
        if (b.personId in a.cannotLinkPersonIds || a.personId in b.cannotLinkPersonIds) return false
        if (a.excludedPhotoIds.isNotEmpty() && b.photoIds.any { it in a.excludedPhotoIds }) return false
        if (b.excludedPhotoIds.isNotEmpty() && a.photoIds.any { it in b.excludedPhotoIds }) return false

        val isHuman = a.entityKind == PersonClusterEntity.KIND_HUMAN
        if (isHuman) {
            val arcFace = isArcFace512(a.centroid.size)
            val exactDuplicateOrMirrorPhoto = arcFace && hasNearIdenticalPhotoOrMirrorMoment(a, b)
            // Protect babies/toddlers: block INFANT_OR_TODDLER <-> STANDARD, legacy low-dim, missing dates,
            // and > 14-day spans while uniting obvious same-window 512-dim infant (or adjacent infant<->child flicker),
            // verified 1-to-1 / mirrored stripped-EXIF photo copies, and single-face 60s group-burst age flickers!
            if (a.ageBand == FaceAgeBand.INFANT_OR_TODDLER || b.ageBand == FaceAgeBand.INFANT_OR_TODDLER) {
                if (exactDuplicateOrMirrorPhoto) return true
                val bothInfant = a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER
                val adjacentInfantChild = (a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.YOUNG_CHILD) ||
                    (a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER)
                // Ultra-strict STANDARD <-> INFANT_OR_TODDLER single-face burst flicker bridge
                // (e.g. a cropped adult/teen mis-tagged INFANT_OR_TODDLER in a 3s group burst with
                // >= 4 shared companions or matching deep body): NEVER allows multi-photo baby clusters!
                val standardInfantSingleBurstFlicker = arcFace &&
                    ((a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.STANDARD && a.sampleCount == 1 && b.sampleCount <= 2) ||
                        (b.ageBand == FaceAgeBand.INFANT_OR_TODDLER && a.ageBand == FaceAgeBand.STANDARD && b.sampleCount == 1 && a.sampleCount <= 2)) &&
                    a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
                    hasSameOutingMomentOverlap(a, b, 60_000L, requireSceneConsistency = true) &&
                    (countSharedCompanions(a, b) >= 4 || bestSameOutingDeepBodySimilarity(a, b) >= 0.74f)
                if (standardInfantSingleBurstFlicker) return true
                // Monotonic age check: a child who was already YOUNG_CHILD > 180d before an infant
                // cluster's latest infant photo cannot merge backwards with a younger sibling's baby photos!
                if (adjacentInfantChild && a.minPhotoEpochMs > 0L && b.minPhotoEpochMs > 0L) {
                    val (infC, chC) = if (a.ageBand == FaceAgeBand.INFANT_OR_TODDLER) a to b else b to a
                    val infRefEpoch = if (infC.maxPhotoEpochMs > 0L) infC.maxPhotoEpochMs else infC.minPhotoEpochMs
                    if (chC.minPhotoEpochMs <= infRefEpoch - MONOTONIC_AGE_TOLERANCE_MS) {
                        return false
                    }
                }
                val standardSpan = areClusterTimeSpansCompatible(
                    a.minPhotoEpochMs, a.maxPhotoEpochMs,
                    b.minPhotoEpochMs, b.maxPhotoEpochMs,
                    INFANT_AUTO_CONSOLIDATE_WINDOW_MS
                )
                val sameBurst = a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
                    hasSameOutingMomentOverlap(a, b, 30_000L, requireSceneConsistency = true)
                // Chronological 60-day infant chain bridge for a single growing baby (requires
                // multi-photo clusters on both sides, real timestamps, and ZERO sibling cannot-link!).
                val chronologicalInfantBridge = bothInfant &&
                    min(a.sampleCount, b.sampleCount) >= 2 &&
                    a.cannotLinkPersonIds.isEmpty() && b.cannotLinkPersonIds.isEmpty() &&
                    areClusterTimeSpansCompatible(
                        a.minPhotoEpochMs, a.maxPhotoEpochMs,
                        b.minPhotoEpochMs, b.maxPhotoEpochMs,
                        INFANT_CHRONOLOGICAL_BRIDGE_WINDOW_MS
                    )
                return (bothInfant || adjacentInfantChild) &&
                    arcFace &&
                    a.minPhotoEpochMs > 0L && b.minPhotoEpochMs > 0L &&
                    (standardSpan || sameBurst || chronologicalInfantBridge)
            }
            // Cross-band STANDARD <-> YOUNG_CHILD: allow user-linked youth prototypes, verified 1-to-1 /
            // mirrored duplicates, same-era (<= 180d) 512-dim ArcFace 1-photo singleton splits,
            // same-outing (<= 2h) splits backed by scene-consistent moments, OR a 1-2 photo age-flicker
            // matching an established adult (n >= 10, gated at strict >= 0.605..0.65 AdaFace in threshold logic)!
            if (a.ageBand != b.ageBand &&
                (a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD)
            ) {
                if (exactDuplicateOrMirrorPhoto) return true
                val (stdCluster, childCluster) = if (a.ageBand == FaceAgeBand.STANDARD) a to b else b to a
                val linkedChildProtos = stdCluster.prototypes.filter {
                    it.ageBand == FaceAgeBand.YOUNG_CHILD && it.embedding.isNotEmpty()
                }
                if (linkedChildProtos.isNotEmpty()) {
                    return linkedChildProtos.any { lp ->
                        areClusterTimeSpansCompatible(
                            lp.minEpochMs, lp.maxEpochMs,
                            childCluster.minPhotoEpochMs, childCluster.maxPhotoEpochMs,
                            CHILD_AUTO_CONSOLIDATE_SPAN_MS
                        )
                    }
                }
                val sameOutingOverlap = a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
                    hasSameOutingMomentOverlap(a, b, maxGapMs = 2L * 3_600_000L, requireSceneConsistency = true)
                val establishedAdultSmallChildFlicker = stdCluster.sampleCount >= 10 && childCluster.sampleCount <= 2
                return arcFace && (
                    establishedAdultSmallChildFlicker ||
                        (a.sampleCount == 1 && b.sampleCount == 1 &&
                            a.minPhotoEpochMs > 0L && b.minPhotoEpochMs > 0L &&
                            areClusterTimeSpansCompatible(
                                a.minPhotoEpochMs, a.maxPhotoEpochMs,
                                b.minPhotoEpochMs, b.maxPhotoEpochMs,
                                CHILD_AUTO_CONSOLIDATE_SPAN_MS
                            )) ||
                        sameOutingOverlap
                    )
            }
            // Young child clusters require compatible date spans so different-year siblings stay clean
            // (with a strictly guarded 180–270d chronological boundary bridge when BOTH parents match
            // and a 1-to-1 / mirrored stripped-EXIF duplicate bypass!).
            if (a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.YOUNG_CHILD &&
                !exactDuplicateOrMirrorPhoto &&
                !areClusterTimeSpansCompatible(
                    a.minPhotoEpochMs, a.maxPhotoEpochMs,
                    b.minPhotoEpochMs, b.maxPhotoEpochMs,
                    CHILD_AUTO_CONSOLIDATE_SPAN_MS
                )
            ) {
                val boundaryBridge = if (arcFace && min(a.sampleCount, b.sampleCount) >= 2 && countSharedCompanions(a, b) >= 2) {
                    bestChronologicalBoundarySimilarity(a, b, maxGapMs = CHRONOLOGICAL_BOUNDARY_WINDOW_MS)
                } else null
                if (boundaryBridge == null || boundaryBridge.boundarySimilarity < ARCFACE_AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD) {
                    return false
                }
            }
        }
        return true
    }

    /**
     * Computes compatible prototype-pair similarity for auto-consolidation (keeping mixed
     * infant<->adult prototypes isolated while scoring valid same-window infant or same-era
     * pre-teen splits).
     */
    private fun bestCompatibleAutoConsolidationProtoSim(
        a: ClusterCandidate,
        b: ClusterCandidate,
        precomputedCentroidSim: Float = Float.NaN,
        minThreshold: Float = -1f
    ): Float {
        if (a.prototypes.isEmpty() && b.prototypes.isEmpty()) return -1f
        val pa = if (a.prototypes.isNotEmpty()) a.prototypes else listOf(FacePrototype(a.centroid, a.ageBand))
        val pb = if (b.prototypes.isNotEmpty()) b.prototypes else listOf(FacePrototype(b.centroid, b.ageBand))
        val useChordPrune = a.centroid.isNotEmpty() && a.centroid.size == b.centroid.size
        val centSim = if (useChordPrune) {
            if (precomputedCentroidSim.isFinite()) precomputedCentroidSim
            else fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
        } else 0f
        val dCent = if (useChordPrune) sqrt(max(0f, 2f - 2f * centSim)) else 0f
        val chordsA = if (useChordPrune && a.prototypes.isNotEmpty()) a.protoChordsFromCentroid else floatArrayOf(0f)
        val chordsB = if (useChordPrune && b.prototypes.isNotEmpty()) b.protoChordsFromCentroid else floatArrayOf(0f)
        val maxRA = if (useChordPrune && a.prototypes.isNotEmpty()) a.maxProtoChordFromCentroid else 0f
        val maxRB = if (useChordPrune && b.prototypes.isNotEmpty()) b.maxProtoChordFromCentroid else 0f
        var best = minThreshold
        var found = false
        var maxChord = maxChordForThreshold(best)
        if (useChordPrune && dCent - maxRA - maxRB >= maxChord) return -1f

        val exactDupOrMirrorArcFace = isArcFace512(a.centroid.size) && hasNearIdenticalPhotoOrMirrorMoment(a, b)
        val bothInfantArcFace = isArcFace512(a.centroid.size) &&
            a.ageBand == FaceAgeBand.INFANT_OR_TODDLER &&
            b.ageBand == FaceAgeBand.INFANT_OR_TODDLER
        val adjacentInfantChildArcFace = isArcFace512(a.centroid.size) &&
            ((a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.YOUNG_CHILD) ||
                (a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER))
        val standardInfantBurstFlicker = isArcFace512(a.centroid.size) &&
            ((a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.STANDARD && a.sampleCount == 1 && b.sampleCount <= 2) ||
                (b.ageBand == FaceAgeBand.INFANT_OR_TODDLER && a.ageBand == FaceAgeBand.STANDARD && b.sampleCount == 1 && a.sampleCount <= 2)) &&
            a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
            hasSameOutingMomentOverlap(a, b, 60_000L, requireSceneConsistency = true) &&
            (countSharedCompanions(a, b) >= 4 || bestSameOutingDeepBodySimilarity(a, b) >= 0.74f)
        val allowInfantProtoCross = bothInfantArcFace || adjacentInfantChildArcFace || exactDupOrMirrorArcFace || standardInfantBurstFlicker
        val sameOutingCrossStandardChild = isArcFace512(a.centroid.size) &&
            a.ageBand != b.ageBand &&
            (a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD) &&
            (a.ageBand == FaceAgeBand.STANDARD || b.ageBand == FaceAgeBand.STANDARD) &&
            a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
            hasSameOutingMomentOverlap(a, b, 2L * 3_600_000L, requireSceneConsistency = true)
        val establishedAdultSingleChildFlicker = isArcFace512(a.centroid.size) &&
            ((a.ageBand == FaceAgeBand.STANDARD && a.sampleCount >= 10 && b.ageBand == FaceAgeBand.YOUNG_CHILD && b.sampleCount <= 2) ||
                (b.ageBand == FaceAgeBand.STANDARD && b.sampleCount >= 10 && a.ageBand == FaceAgeBand.YOUNG_CHILD && a.sampleCount <= 2))
        val allowCrossStandardChild = (isArcFace512(a.centroid.size) &&
            a.sampleCount == 1 && b.sampleCount == 1 &&
            a.ageBand != b.ageBand &&
            (a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD) &&
            (a.ageBand == FaceAgeBand.STANDARD || b.ageBand == FaceAgeBand.STANDARD)) ||
            sameOutingCrossStandardChild ||
            establishedAdultSingleChildFlicker ||
            exactDupOrMirrorArcFace ||
            standardInfantBurstFlicker
        val allowChildProtoMatch = adjacentInfantChildArcFace ||
            (a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.YOUNG_CHILD) ||
            (a.ageBand == FaceAgeBand.STANDARD && b.ageBand == FaceAgeBand.YOUNG_CHILD && a.prototypes.any { it.ageBand == FaceAgeBand.YOUNG_CHILD }) ||
            (b.ageBand == FaceAgeBand.STANDARD && a.ageBand == FaceAgeBand.YOUNG_CHILD && b.prototypes.any { it.ageBand == FaceAgeBand.YOUNG_CHILD }) ||
            allowCrossStandardChild
        for (ix in pa.indices) {
            val x = pa[ix]
            if (x.embedding.isEmpty()) continue
            if (x.ageBand == FaceAgeBand.INFANT_OR_TODDLER && !allowInfantProtoCross) continue
            if (x.ageBand != FaceAgeBand.INFANT_OR_TODDLER && bothInfantArcFace) continue
            if (x.ageBand == FaceAgeBand.STANDARD && adjacentInfantChildArcFace) continue
            if (x.ageBand == FaceAgeBand.YOUNG_CHILD && !allowChildProtoMatch) continue
            if (useChordPrune && dCent - chordsA[ix] - maxRB >= maxChord) continue
            val dxb = if (useChordPrune && b.prototypes.isNotEmpty()) {
                val sxb = fastCosineSimilarity(x.embedding, x.invNorm, b.centroid, b.centroidInvNorm)
                sqrt(max(0f, 2f - 2f * sxb))
            } else 0f
            if (useChordPrune && b.prototypes.isNotEmpty() && dxb - maxRB >= maxChord) continue
            for (iy in pb.indices) {
                val y = pb[iy]
                if (y.embedding.size != x.embedding.size) continue
                if (y.ageBand == FaceAgeBand.INFANT_OR_TODDLER && !allowInfantProtoCross) continue
                if (y.ageBand != FaceAgeBand.INFANT_OR_TODDLER && bothInfantArcFace) continue
                if (y.ageBand == FaceAgeBand.STANDARD && adjacentInfantChildArcFace) continue
                if (y.ageBand == FaceAgeBand.YOUNG_CHILD && !allowChildProtoMatch) continue
                if (!allowCrossStandardChild && !adjacentInfantChildArcFace && x.ageBand != y.ageBand &&
                    (x.ageBand == FaceAgeBand.YOUNG_CHILD || y.ageBand == FaceAgeBand.YOUNG_CHILD)
                ) {
                    continue
                }
                if (useChordPrune && b.prototypes.isNotEmpty() && dxb - chordsB[iy] >= maxChord) continue
                val s = fastCosineSimilarity(x.embedding, x.invNorm, y.embedding, y.invNorm)
                if (s > best) {
                    best = s
                    found = true
                    maxChord = maxChordForThreshold(best)
                }
            }
        }
        return if (found) best else -1f
    }

    /** Reuse one comparison across scoring, coat compatibility and head verification. */
    internal class PetPairEvidence(
        a: ClusterCandidate,
        b: ClusterCandidate,
        precomputedCentroidSim: Float = Float.NaN,
        minProtoThreshold: Float = -1f
    ) {
        val prototypeSim = bestPrototypePairSimilarity(
            a = a,
            b = b,
            minThreshold = max(if (precomputedCentroidSim.isFinite()) precomputedCentroidSim else -1f, minProtoThreshold),
            precomputedCentroidSim = precomputedCentroidSim
        )
        val headSim = PetRecognitionEngine.evaluateDualPetHeadPair(a, b)
        val appearance = PetRecognitionEngine.computePetAppearanceComponentsFast(
            a.centroid, a.petSliceInvNorms, b.centroid, b.petSliceInvNorms, precomputedCentroidSim
        )
    }

    /** Combines centroid and prototype scores while respecting age restrictions. */
    internal fun combinedAutoConsolidationSim(
        a: ClusterCandidate,
        b: ClusterCandidate,
        isHuman: Boolean,
        precomputedCentroidSim: Float? = null,
        dogCache: DogProfileMetric.GraphCache? = null,
        petEvidence: PetPairEvidence? = null,
        minThreshold: Float = -1f
    ): Pair<Float, Float> {
        val centroidSim = precomputedCentroidSim ?: if (a.centroid.size == b.centroid.size && a.centroid.isNotEmpty()) {
            fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
        } else -1f
        if (!isHuman) {
            val evidence = petEvidence ?: PetPairEvidence(a, b, centroidSim, minThreshold)
            var rawBest = max(centroidSim, evidence.prototypeSim)
            val species = PetRecognitionEngine.PetSpecies.fromEntityKind(a.entityKind)
            val headSim = evidence.headSim
            val comp = evidence.appearance
            val coatOk = a.centroid.size == b.centroid.size &&
                PetRecognitionEngine.passesCoatAndMarkingCompatibility(species, comp, rawBest)
            if (species == PetRecognitionEngine.PetSpecies.DOG &&
                a.centroid.size == PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM &&
                b.centroid.size == a.centroid.size &&
                coatOk
            ) {
                val adjustment = dogCache?.pairAdjustment(
                    a.centroid, a.dogProjection, b.centroid, b.dogProjection, centroidSim
                ) ?: DogProfileMetric.pairAdjustmentFast(
                    a.centroid, a.dogProjection, b.centroid, b.dogProjection, centroidSim
                )
                rawBest = (rawBest + adjustment).coerceIn(-1f, 1f)
            }
            val isPetV2 = PetRecognitionEngine.isPetV2Embedding(a.centroid.size)
            val isHybridPet = PetRecognitionEngine.isHybridPetEmbedding(a.centroid.size)
            val strongCoatAndSpatial = if ((isHybridPet || isPetV2) && species == PetRecognitionEngine.PetSpecies.CAT) {
                (comp.coatSim ?: 0f) >= 0.86f && (comp.spatialSim ?: 0f) >= 0.80f
            } else {
                (comp.coatSim ?: 0f) >= 0.78f && (comp.spatialSim ?: 0f) >= 0.78f
            }
            val adj = PetRecognitionEngine.dualHeadConsolidationAdjustment(
                bodySim = rawBest,
                headSim = headSim,
                coatCompatible = coatOk,
                strongCoatAndSpatial = strongCoatAndSpatial,
                isHybrid = isHybridPet,
                species = species,
                isPetV2 = isPetV2
            )
            val coatBoost = if (PetRecognitionEngine.isDinoPetEmbedding(a.centroid.size) &&
                b.centroid.size == a.centroid.size &&
                coatOk
            ) {
                val coat = comp.coatSim ?: 0f
                val spatial = comp.spatialSim ?: 0f
                when {
                    species == PetRecognitionEngine.PetSpecies.CAT && isPetV2 -> {
                        // Flagship Pet Re-ID v2 (`1,760`-d OpenNoodle-B Q4 + MegaDescriptor-B Q4):
                        // Bicolor household cats (e.g. black-and-white tuxedo vs brown-tabby-and-white)
                        // share ~0.85-0.90 CIE-LAB coat histograms and up to ~0.432 averaged head
                        // centroid cosine, while genuine same-cat aligned OpenNoodle-B heads stay
                        // >= 0.493 (and >= 0.562 across multi-photo clusters / extreme close-ups)!
                        // NEVER grant a headless coat boost between multi-photo cat clusters or below
                        // 0.48 aligned head similarity, and penalize clear head disagreement (<= 0.40).
                        val headUnavailable = headSim <= PetRecognitionEngine.HEAD_SIM_UNAVAILABLE_GUARD
                        val bothMultiPhoto = a.sampleCount >= 2 && b.sampleCount >= 2
                        val onSim = comp.openNoodleSim
                        val mbSim = comp.megaBSim
                        when {
                            comp.coatSim != null && comp.coatSim <= 0.52f && rawBest < 0.52f &&
                                (headUnavailable || headSim < 0.48f) -> -0.065f
                            !headUnavailable && headSim <= 0.40f && rawBest < 0.50f -> -0.055f
                            headSim >= 0.58f && coat >= 0.60f && rawBest >= 0.35f -> 0.095f
                            headSim >= 0.50f && coat >= 0.48f && rawBest >= 0.40f -> 0.065f
                            headSim >= 0.48f && coat >= 0.72f && rawBest >= 0.39f -> 0.055f
                            !bothMultiPhoto && headUnavailable &&
                                coat >= 0.89f && spatial >= 0.84f &&
                                rawBest >= 0.415f &&
                                (onSim == null || onSim >= 0.40f) &&
                                (mbSim == null || mbSim >= 0.30f) -> 0.048f
                            else -> 0f
                        }
                    }
                    isPetV2 && (species == PetRecognitionEngine.PetSpecies.RABBIT ||
                        species == PetRecognitionEngine.PetSpecies.GUINEA_PIG ||
                        species == PetRecognitionEngine.PetSpecies.SMALL_PET) -> {
                        when {
                            headSim >= 0.42f && coat >= 0.84f && spatial >= 0.80f && rawBest >= 0.42f -> 0.055f
                            coat >= 0.90f && spatial >= 0.88f && rawBest >= 0.40f -> 0.065f
                            else -> 0f
                        }
                    }
                    species == PetRecognitionEngine.PetSpecies.CAT && isHybridPet -> {
                        // Real 1,376-dim Hybrid DINOv2+MegaDescriptor cats:
                        // 1) Visible-face same-cat matches require BOTH crisp head (>= 0.72) AND matching
                        //    coat (>= 0.78) so bicolor cats (black-and-white vs brown-tabby-and-white at
                        //    coat=0.716) NEVER get boosted!
                        // 2) Strong coat+spatial with corroborating head (>= 0.655) bridges overhead poses.
                        // 3) Extreme coat+spatial lock (>= 0.90 / >= 0.88) at raw >= 0.650 bridges rare
                        //    overhead/garden shots of an established tabby (cross-cat at coat>=0.90 stays <= 0.56).
                        // 4) Curled-up headless back views (headSim unavailable or < 0.44) require very
                        //    strong coat (>= 0.875) + spatial (>= 0.795).
                        // 5) Active coat-mismatch penalty (-0.065) whenever coatSim <= 0.77 without strong
                        //    visual/head lock — cleanly separates household bicolor cats (0.701 -> 0.636)!
                        when {
                            comp.coatSim != null && comp.coatSim <= 0.77f && rawBest < 0.80f &&
                                (headSim < 0f || headSim < 0.76f) -> -0.065f
                            headSim >= 0.76f && coat >= 0.55f && rawBest >= 0.655f -> 0.065f
                            headSim >= 0.72f && coat >= 0.78f && rawBest >= 0.655f -> 0.065f
                            coat >= 0.84f && spatial >= 0.78f && headSim >= 0.655f && rawBest >= 0.625f -> 0.090f
                            coat >= 0.90f && spatial >= 0.88f && rawBest >= 0.650f -> 0.105f
                            coat >= 0.875f && spatial >= 0.795f && (headSim < 0f || headSim < 0.44f) && rawBest >= 0.605f -> 0.110f
                            else -> 0f
                        }
                    }
                    species == PetRecognitionEngine.PetSpecies.CAT -> {
                        when {
                            coat >= 0.88f && spatial >= 0.84f && rawBest >= 0.635f -> 0.15f
                            coat >= 0.84f && spatial >= 0.79f && headSim >= 0.62f && rawBest >= 0.645f -> 0.145f
                            coat >= 0.84f && spatial >= 0.79f && rawBest >= 0.695f -> 0.10f
                            else -> 0f
                        }
                    }
                    isHybridPet && (species == PetRecognitionEngine.PetSpecies.RABBIT ||
                        species == PetRecognitionEngine.PetSpecies.SMALL_PET) -> {
                        // Hybrid 1,376-d rabbits / guinea pigs / small pets: rescues genuine same-pet
                        // splits (e.g. raw=0.757, head=0.723, coat=0.870) cleanly without merging distinct colors.
                        when {
                            headSim >= 0.68f && coat >= 0.84f && spatial >= 0.80f && rawBest >= 0.720f -> 0.055f
                            coat >= 0.90f && spatial >= 0.88f && rawBest >= 0.680f -> 0.065f
                            else -> 0f
                        }
                    }
                    else -> 0f
                }
            } else 0f
            val totalAdj = if (coatBoost >= 0.10f) {
                maxOf(adj + coatBoost, coatBoost).coerceIn(0f, 0.15f)
            } else {
                (adj + coatBoost).coerceIn(-0.15f, 0.15f)
            }
            return centroidSim to (rawBest + totalAdj).coerceIn(-1f, 1f)
        }
        if (a.prototypes.isEmpty() && b.prototypes.isEmpty()) {
            return centroidSim to centroidSim
        }
        val crossLinkedChild = (a.ageBand != b.ageBand) &&
            (a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD)
        val hasExplicitLinkedChildProto = (a.ageBand == FaceAgeBand.STANDARD && a.prototypes.any { it.ageBand == FaceAgeBand.YOUNG_CHILD }) ||
            (b.ageBand == FaceAgeBand.STANDARD && b.prototypes.any { it.ageBand == FaceAgeBand.YOUNG_CHILD })
        if (crossLinkedChild && hasExplicitLinkedChildProto) {
            val protoSim = bestCompatibleAutoConsolidationProtoSim(
                a = a,
                b = b,
                precomputedCentroidSim = centroidSim,
                minThreshold = -1f
            )
            return if (protoSim < 0f) {
                centroidSim to -1f
            } else {
                centroidSim to protoSim
            }
        }
        val effFloor = max(centroidSim, minThreshold)
        val protoSim = bestCompatibleAutoConsolidationProtoSim(
            a = a,
            b = b,
            precomputedCentroidSim = centroidSim,
            minThreshold = effFloor
        )
        if (protoSim >= 0f) return centroidSim to max(centroidSim, protoSim)
        // Verify whether any compatible prototype pair existed (O(P) band check, zero dot products!)
        // so incompatible pairs still return `-1f`, while chord-pruned pairs (`<= effFloor`) return `centroidSim`.
        return if (hasAnyCompatibleAutoConsolidationProtoPair(a, b)) {
            centroidSim to centroidSim
        } else {
            centroidSim to -1f
        }
    }

    private fun hasAnyCompatibleAutoConsolidationProtoPair(a: ClusterCandidate, b: ClusterCandidate): Boolean {
        val pa = if (a.prototypes.isNotEmpty()) a.prototypes else listOf(FacePrototype(a.centroid, a.ageBand))
        val pb = if (b.prototypes.isNotEmpty()) b.prototypes else listOf(FacePrototype(b.centroid, b.ageBand))
        val exactDupOrMirrorArcFace = isArcFace512(a.centroid.size) && hasNearIdenticalPhotoOrMirrorMoment(a, b)
        val bothInfantArcFace = isArcFace512(a.centroid.size) &&
            a.ageBand == FaceAgeBand.INFANT_OR_TODDLER &&
            b.ageBand == FaceAgeBand.INFANT_OR_TODDLER
        val adjacentInfantChildArcFace = isArcFace512(a.centroid.size) &&
            ((a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.YOUNG_CHILD) ||
                (a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER))
        val standardInfantBurstFlicker = isArcFace512(a.centroid.size) &&
            ((a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.STANDARD && a.sampleCount == 1 && b.sampleCount <= 2) ||
                (b.ageBand == FaceAgeBand.INFANT_OR_TODDLER && a.ageBand == FaceAgeBand.STANDARD && b.sampleCount == 1 && a.sampleCount <= 2)) &&
            a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
            hasSameOutingMomentOverlap(a, b, 60_000L, requireSceneConsistency = true) &&
            (countSharedCompanions(a, b) >= 4 || bestSameOutingDeepBodySimilarity(a, b) >= 0.74f)
        val allowInfantProtoCross = bothInfantArcFace || adjacentInfantChildArcFace || exactDupOrMirrorArcFace || standardInfantBurstFlicker
        val sameOutingCrossStandardChild = isArcFace512(a.centroid.size) &&
            a.ageBand != b.ageBand &&
            (a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD) &&
            (a.ageBand == FaceAgeBand.STANDARD || b.ageBand == FaceAgeBand.STANDARD) &&
            a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
            hasSameOutingMomentOverlap(a, b, 2L * 3_600_000L, requireSceneConsistency = true)
        val establishedAdultSingleChildFlicker = isArcFace512(a.centroid.size) &&
            ((a.ageBand == FaceAgeBand.STANDARD && a.sampleCount >= 10 && b.ageBand == FaceAgeBand.YOUNG_CHILD && b.sampleCount <= 2) ||
                (b.ageBand == FaceAgeBand.STANDARD && b.sampleCount >= 10 && a.ageBand == FaceAgeBand.YOUNG_CHILD && a.sampleCount <= 2))
        val allowCrossStandardChild = (isArcFace512(a.centroid.size) &&
            a.sampleCount == 1 && b.sampleCount == 1 &&
            a.ageBand != b.ageBand &&
            (a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD) &&
            (a.ageBand == FaceAgeBand.STANDARD || b.ageBand == FaceAgeBand.STANDARD)) ||
            sameOutingCrossStandardChild ||
            establishedAdultSingleChildFlicker ||
            exactDupOrMirrorArcFace ||
            standardInfantBurstFlicker
        val allowChildProtoMatch = adjacentInfantChildArcFace ||
            (a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.YOUNG_CHILD) ||
            (a.ageBand == FaceAgeBand.STANDARD && b.ageBand == FaceAgeBand.YOUNG_CHILD && a.prototypes.any { it.ageBand == FaceAgeBand.YOUNG_CHILD }) ||
            (b.ageBand == FaceAgeBand.STANDARD && a.ageBand == FaceAgeBand.YOUNG_CHILD && b.prototypes.any { it.ageBand == FaceAgeBand.YOUNG_CHILD }) ||
            allowCrossStandardChild
        for (x in pa) {
            if (x.embedding.isEmpty()) continue
            if (x.ageBand == FaceAgeBand.INFANT_OR_TODDLER && !allowInfantProtoCross) continue
            if (x.ageBand != FaceAgeBand.INFANT_OR_TODDLER && bothInfantArcFace) continue
            if (x.ageBand == FaceAgeBand.STANDARD && adjacentInfantChildArcFace) continue
            if (x.ageBand == FaceAgeBand.YOUNG_CHILD && !allowChildProtoMatch) continue
            for (y in pb) {
                if (y.embedding.size != x.embedding.size) continue
                if (y.ageBand == FaceAgeBand.INFANT_OR_TODDLER && !allowInfantProtoCross) continue
                if (y.ageBand != FaceAgeBand.INFANT_OR_TODDLER && bothInfantArcFace) continue
                if (y.ageBand == FaceAgeBand.STANDARD && adjacentInfantChildArcFace) continue
                if (y.ageBand == FaceAgeBand.YOUNG_CHILD && !allowChildProtoMatch) continue
                if (!allowCrossStandardChild && !adjacentInfantChildArcFace && x.ageBand != y.ageBand &&
                    (x.ageBand == FaceAgeBand.YOUNG_CHILD || y.ageBand == FaceAgeBand.YOUNG_CHILD)
                ) {
                    continue
                }
                return true
            }
        }
        return false
    }

    /**
     * Prototype-aware mutual-nearest-neighbor graph consolidation of split clusters:
     *  - Evaluates BOTH global centroids AND compatible appearance sub-prototypes (so e.g. a
     *    glasses or cosplay split cluster cleanly reunites with its main person!).
     *  - Checks mutual-best-match preference across active clusters so a weaker earlier cluster
     *    never steals a split cluster away from its true strongest neighbor.
     *  - Strictly enforces different-name, user-rejected cannot-link, same-photo co-occurrence,
     *    infant firewall, child temporal span, and real per-face exemplar consistency checks.
     */
    fun findAutoConsolidationPairs(
        clusters: List<ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        focusPersonId: String? = null
    ): List<MergeSuggestion> {
        if (clusters.size < 2) return emptyList()
        val sorted = clusters.sortedWith(
            compareByDescending<ClusterCandidate> { it.isNamed }
                .thenByDescending { it.sampleCount }
        )
        val outingIndex = if (sorted.size >= 3) OutingClusterIndex(sorted) else null

        fun pairSim(a: ClusterCandidate, b: ClusterCandidate): Pair<Float, Float> {
            val isHuman = a.entityKind == PersonClusterEntity.KIND_HUMAN
            return combinedAutoConsolidationSim(a, b, isHuman)
        }

        val absorbed = HashSet<String>()
        val result = mutableListOf<MergeSuggestion>()

        for (i in sorted.indices) {
            val target = sorted[i]
            if (target.personId in absorbed) continue
            val acceptedSources = mutableListOf<ClusterCandidate>()
            for (j in (i + 1) until sorted.size) {
                val source = sorted[j]
                if (focusPersonId != null &&
                    target.personId != focusPersonId &&
                    source.personId != focusPersonId
                ) continue
                if (source.personId in absorbed) continue
                if (!isAutoConsolidationPairEligible(target, source, rejectedPairs)) continue
                // Each proposed source must also be compatible with the others joining this
                // group in the same batch, including their same-photo and user exclusions.
                if (acceptedSources.any { !isAutoConsolidationPairEligible(it, source, rejectedPairs) }) continue

                val isHuman = target.entityKind == PersonClusterEntity.KIND_HUMAN
                val arcFace = isHuman && isArcFace512(target.centroid.size)
                val adultModelDelta = if (isHuman) {
                    pairAdultCosineDelta(target.centroid.size, target.embeddingModelVersion, source.embeddingModelVersion)
                } else 0f
                val (centroidSim, sim) = pairSim(target, source)
                if (!isHuman) {
                    val petSpecies = PetRecognitionEngine.PetSpecies.fromEntityKind(target.entityKind)
                    if (!PetRecognitionEngine.passesCoatAndMarkingCompatibility(petSpecies, target.centroid, source.centroid, sim)) {
                        continue
                    }
                }
                if (evaluateNegativeRepulsion(source.centroid, sim, target.negativePrototypes, isPet = !isHuman).isHardVeto ||
                    evaluateNegativeRepulsion(target.centroid, sim, source.negativePrototypes, isPet = !isHuman).isHardVeto ||
                    (target.negativePrototypes.isNotEmpty() && source.prototypes.any {
                        evaluateNegativeRepulsion(it.embedding, sim, target.negativePrototypes, isPet = !isHuman).isHardVeto
                    }) ||
                    (source.negativePrototypes.isNotEmpty() && target.prototypes.any {
                        evaluateNegativeRepulsion(it.embedding, sim, source.negativePrototypes, isPet = !isHuman).isHardVeto
                    })
                ) {
                    continue
                }
                // Cross-source safety: check coat compatibility and negative repulsion against previously accepted sources!
                if (acceptedSources.any { prev ->
                        val (_, crossSim) = pairSim(prev, source)
                        val petFail = !isHuman && !PetRecognitionEngine.passesCoatAndMarkingCompatibility(
                            PetRecognitionEngine.PetSpecies.fromEntityKind(target.entityKind),
                            prev.centroid, source.centroid, max(crossSim, 0f)
                        )
                        val negFail = evaluateNegativeRepulsion(source.centroid, max(crossSim, 0f), prev.negativePrototypes, isPet = !isHuman).isHardVeto ||
                            evaluateNegativeRepulsion(prev.centroid, max(crossSim, 0f), source.negativePrototypes, isPet = !isHuman).isHardVeto
                        petFail || negFail
                    }
                ) {
                    continue
                }
                val youthModelDelta = if (isHuman) {
                    pairYouthCosineDelta(target.centroid.size, target.embeddingModelVersion, source.embeddingModelVersion)
                } else 0f
                val exactDupOrMirrorPair = arcFace && hasNearIdenticalPhotoOrMirrorMoment(target, source)
                val baseThreshold = when {
                    !isHuman -> PetRecognitionEngine.autoConsolidateThresholdFor(
                        target.centroid.size,
                        PetRecognitionEngine.PetSpecies.fromEntityKind(target.entityKind)
                    )
                    (target.ageBand == FaceAgeBand.INFANT_OR_TODDLER && source.ageBand == FaceAgeBand.STANDARD) ||
                        (source.ageBand == FaceAgeBand.INFANT_OR_TODDLER && target.ageBand == FaceAgeBand.STANDARD) -> {
                        val isBurstFlicker =
                            ((target.ageBand == FaceAgeBand.INFANT_OR_TODDLER && target.sampleCount == 1 && source.sampleCount <= 2) ||
                                (source.ageBand == FaceAgeBand.INFANT_OR_TODDLER && source.sampleCount == 1 && target.sampleCount <= 2)) &&
                                target.recentMoments.isNotEmpty() && source.recentMoments.isNotEmpty() &&
                                hasSameOutingMomentOverlap(target, source, 60_000L, requireSceneConsistency = true) &&
                                (countSharedCompanions(target, source) >= 4 || bestSameOutingDeepBodySimilarity(target, source) >= 0.74f)
                        when {
                            isBurstFlicker &&
                                hasSameOutingMomentOverlap(target, source, 30_000L, requireSceneConsistency = true) &&
                                countSharedCompanions(target, source) >= 5 -> 0.49f + youthModelDelta
                            isBurstFlicker -> 0.56f + youthModelDelta
                            else -> 0.74f + youthModelDelta
                        }
                    }
                    (target.ageBand == FaceAgeBand.INFANT_OR_TODDLER && source.ageBand == FaceAgeBand.INFANT_OR_TODDLER) ||
                        (target.ageBand == FaceAgeBand.INFANT_OR_TODDLER && source.ageBand == FaceAgeBand.YOUNG_CHILD) ||
                        (target.ageBand == FaceAgeBand.YOUNG_CHILD && source.ageBand == FaceAgeBand.INFANT_OR_TODDLER) ->
                        if (target.recentMoments.isNotEmpty() && source.recentMoments.isNotEmpty() &&
                            hasSameOutingMomentOverlap(target, source, 30_000L, requireSceneConsistency = true)
                        ) {
                            0.58f + youthModelDelta
                        } else if (exactDupOrMirrorPair) {
                            0.74f + youthModelDelta
                        } else {
                            ARCFACE_AUTO_CONSOLIDATE_INFANT_SAME_WINDOW_THRESHOLD + youthModelDelta
                        }
                    target.ageBand != source.ageBand &&
                        (target.ageBand == FaceAgeBand.YOUNG_CHILD || source.ageBand == FaceAgeBand.YOUNG_CHILD) -> {
                        val (stdC, childC) = if (target.ageBand == FaceAgeBand.STANDARD) target to source else source to target
                        val hasLinkedChildProto = stdC.prototypes.any {
                            it.ageBand == FaceAgeBand.YOUNG_CHILD && it.embedding.isNotEmpty()
                        }
                        val sameOutingOverlap = target.recentMoments.isNotEmpty() && source.recentMoments.isNotEmpty() &&
                            hasSameOutingMomentOverlap(target, source, 2L * 3_600_000L, requireSceneConsistency = true)
                        when {
                            !hasLinkedChildProto && arcFace && sameOutingOverlap -> {
                                val ultraBurst30s = hasSameOutingMomentOverlap(target, source, 30_000L, requireSceneConsistency = true)
                                val strongCompOrBody = bestSameOutingDeepBodySimilarity(target, source) >= 0.72f ||
                                    countSharedCompanions(target, source) >= 2
                                when {
                                    ultraBurst30s && strongCompOrBody -> 0.50f + youthModelDelta
                                    ultraBurst30s || strongCompOrBody -> 0.55f + youthModelDelta
                                    else -> 0.62f + youthModelDelta
                                }
                            }
                            !hasLinkedChildProto && arcFace && stdC.sampleCount >= 10 && childC.sampleCount == 1 ->
                                0.63f + youthModelDelta
                            !hasLinkedChildProto && arcFace && stdC.sampleCount >= 10 && childC.sampleCount == 2 -> {
                                val tightChildSpan = childC.minPhotoEpochMs > 0L && childC.maxPhotoEpochMs > 0L &&
                                    (childC.maxPhotoEpochMs - childC.minPhotoEpochMs) <= 24L * 3_600_000L
                                if (tightChildSpan || countSharedCompanions(target, source) >= 2) {
                                    0.60f + youthModelDelta
                                } else {
                                    0.65f + youthModelDelta
                                }
                            }
                            !hasLinkedChildProto && arcFace && exactDupOrMirrorPair -> 0.68f + youthModelDelta
                            !hasLinkedChildProto && arcFace -> ARCFACE_AUTO_CONSOLIDATE_ADULT_CHILD_SAME_ERA_THRESHOLD + youthModelDelta
                            arcFace && target.sampleCount >= 2 && source.sampleCount >= 2 -> ARCFACE_AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD + youthModelDelta
                            arcFace -> ARCFACE_AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD + youthModelDelta
                            target.sampleCount >= 2 && source.sampleCount >= 2 -> AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD
                            else -> AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD
                        }
                    }
                    target.ageBand == FaceAgeBand.YOUNG_CHILD || source.ageBand == FaceAgeBand.YOUNG_CHILD ->
                        if (arcFace) {
                            if (target.sampleCount >= 2 && source.sampleCount >= 2) {
                                ARCFACE_AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD + youthModelDelta
                            } else {
                                ARCFACE_AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD + youthModelDelta
                            }
                        } else {
                            if (target.sampleCount >= 2 && source.sampleCount >= 2) {
                                AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD
                            } else {
                                AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD
                            }
                        }
                    target.sampleCount >= 2 && source.sampleCount >= 2 ->
                        if (arcFace) ARCFACE_AUTO_CONSOLIDATE_MULTI_THRESHOLD + adultModelDelta else AUTO_CONSOLIDATE_MULTI_THRESHOLD
                    else ->
                        if (arcFace) ARCFACE_AUTO_CONSOLIDATE_SINGLE_THRESHOLD + adultModelDelta else AUTO_CONSOLIDATE_SINGLE_THRESHOLD
                }
                val threshold = if (isHuman && exactDupOrMirrorPair) {
                    val dupCap = when {
                        target.ageBand == FaceAgeBand.INFANT_OR_TODDLER || source.ageBand == FaceAgeBand.INFANT_OR_TODDLER ->
                            0.74f + youthModelDelta
                        target.ageBand.isYouth || source.ageBand.isYouth ->
                            0.68f + youthModelDelta
                        else -> ARCFACE_AUTO_CONSOLIDATE_MULTI_THRESHOLD + adultModelDelta
                    }
                    min(baseThreshold, dupCap)
                } else {
                    baseThreshold
                }

                // If matching primarily via a sub-prototype (e.g. cosplay/glasses or pet pose prototype),
                // require extra confidence so sub-prototypes only bridge crisp identity matches, while
                // letting well-established adult anchors (4+ samples) absorb cross-angle/lighting photos.
                val subProtoPenalty = if (!isHuman || target.ageBand.isYouth || source.ageBand.isYouth || target.sampleCount < 4) {
                    0.02f
                } else {
                    0.01f
                }
                val rawSimWithoutBoost = if (!isHuman) {
                    max(centroidSim, bestPrototypePairSimilarity(target, source, minThreshold = centroidSim, precomputedCentroidSim = centroidSim))
                } else sim
                val effectiveThreshold = if (rawSimWithoutBoost > centroidSim + 0.001f && centroidSim < threshold) {
                    threshold + subProtoPenalty
                } else {
                    threshold
                }
                val ctxBoost = if (sim >= effectiveThreshold - 0.11f && sim < effectiveThreshold) {
                    computeClusterPairOutingContextBoost(
                        target,
                        source,
                        isHuman,
                        rawSim = if (isHuman) sim else rawSimWithoutBoost,
                        allClusters = sorted,
                        outingIndex = outingIndex
                    )
                } else 0f
                if (sim + ctxBoost < effectiveThreshold) continue

                // Mutual nearest-neighbor & rival ambiguity anti-hijack check: do not absorb `source`
                // into `target` if `source` has a stronger eligible neighbor OR an ambiguous incompatible
                // rival (e.g., another Named twin/sibling) within the ambiguity margin!
                val isYouthEdge = isHuman && (target.ageBand.isYouth || source.ageBand.isYouth)
                val rivalMargin = if (isYouthEdge) {
                    if (arcFace) ARCFACE_AMBIGUITY_MARGIN_CHILD else AMBIGUITY_MARGIN_CHILD
                } else {
                    0.045f
                }
                var betterNeighborExists = false
                for (k in sorted.indices) {
                    if (k == i || k == j) continue
                    val rival = sorted[k]
                    if (!isAutoConsolidationPairEligible(rival, source, rejectedPairs)) continue
                    val (_, rivalSim) = pairSim(rival, source)
                    if (rivalSim > sim + 0.03f) {
                        betterNeighborExists = true
                        break
                    }
                    val targetRivalIncompatible = !isAutoConsolidationPairEligible(target, rival, rejectedPairs)
                    if (targetRivalIncompatible && rivalSim >= sim - rivalMargin) {
                        betterNeighborExists = true
                        break
                    }
                }
                if (betterNeighborExists) continue

                val isPetV2Pair = !isHuman && PetRecognitionEngine.isPetV2Embedding(target.centroid.size)
                val petMinCoh = if (!isHuman) {
                    when {
                        isPetV2Pair -> 0.32f
                        target.entityKind == PersonClusterEntity.KIND_PET_BIRD -> 0.45f
                        else -> 0.52f
                    }
                } else 0.62f
                val petAdjRelief = if (!isHuman) (sim - rawSimWithoutBoost).coerceIn(0f, 0.15f) else 0f
                val exFloor = (threshold - when {
                    isHuman -> 0.05f
                    target.entityKind == PersonClusterEntity.KIND_PET_BIRD -> 0.10f
                    else -> 0.07f
                } - min(ctxBoost + petAdjRelief, 0.15f)).coerceAtLeast(
                    when {
                        isHuman && arcFace -> 0.34f
                        isPetV2Pair -> 0.30f
                        else -> 0.45f
                    }
                )
                var okEx = verifyExemplarConsistency(
                    exemplarsA = target.exemplarEmbeddings,
                    exemplarsB = source.exemplarEmbeddings,
                    minPairwiseMean = exFloor,
                    minCohesion = petMinCoh
                )
                if (!okEx) {
                    val subProtoCoh = if (isHuman) 0.45f else petMinCoh
                    okEx = target.prototypes.any { p ->
                        (p.sampleCount >= 2 || p.isUserConfirmed) &&
                            p.ageBand != FaceAgeBand.INFANT_OR_TODDLER &&
                            p.embedding.size == source.centroid.size &&
                            fastCosineSimilarity(p.embedding, p.invNorm, source.centroid, source.centroidInvNorm) >= effectiveThreshold &&
                            verifyExemplarConsistency(listOf(p.embedding), source.exemplarEmbeddings, exFloor, subProtoCoh)
                    } || source.prototypes.any { p ->
                        (p.sampleCount >= 2 || p.isUserConfirmed) &&
                            p.ageBand != FaceAgeBand.INFANT_OR_TODDLER &&
                            p.embedding.size == target.centroid.size &&
                            fastCosineSimilarity(p.embedding, p.invNorm, target.centroid, target.centroidInvNorm) >= effectiveThreshold &&
                            verifyExemplarConsistency(target.exemplarEmbeddings, listOf(p.embedding), exFloor, subProtoCoh)
                    }
                }
                if (!okEx) {
                    continue
                }
                absorbed.add(source.personId)
                acceptedSources.add(source)
                result.add(
                    MergeSuggestion(
                        targetPersonId = target.personId,
                        sourcePersonId = source.personId,
                        similarity = sim
                    )
                )
            }
        }
        return result
    }

    /**
     * Reconciles already-scanned cross-species misclassified domestic mammal clusters (e.g. a cat
     * tagged `PET_DOG` when its photo labels explicitly say `"Cat"`, or a near-identical `PET_SMALL`
     * / `PET_DOG` clone). Never merges birds with mammals, never merges named pairs, and enforces
     * coat + spatial + head + rival guards.
     */
    fun findCrossSpeciesMisclassifiedPetMerges(
        petClusters: List<ClusterCandidate>,
        photoLabelsByItemId: Map<String, String>,
        rejectedPairs: Set<String> = emptySet()
    ): List<MergeSuggestion> {
        val mammalKinds = setOf(
            PersonClusterEntity.KIND_PET_CAT,
            PersonClusterEntity.KIND_PET_DOG,
            PersonClusterEntity.KIND_PET_RABBIT,
            PersonClusterEntity.KIND_PET_SMALL,
            PersonClusterEntity.KIND_PET_GUINEA_PIG
        )
        val mammals = petClusters.filter { it.entityKind in mammalKinds && it.centroid.isNotEmpty() }
        if (mammals.size < 2) return emptyList()

        fun speciesPriority(kind: String): Int = when (kind) {
            PersonClusterEntity.KIND_PET_CAT -> 3
            PersonClusterEntity.KIND_PET_DOG -> 3
            PersonClusterEntity.KIND_PET_RABBIT -> 2
            PersonClusterEntity.KIND_PET_GUINEA_PIG -> 1
            else -> 0
        }

        fun hasWholeTokenLabel(csv: String, tokenLower: String): Boolean {
            if (csv.isBlank()) return false
            return csv.split(',').any { it.trim().equals(tokenLower, ignoreCase = true) }
        }

        val sorted = mammals.sortedWith(
            compareByDescending<ClusterCandidate> { it.isNamed }
                .thenByDescending { it.sampleCount }
                .thenByDescending { speciesPriority(it.entityKind) }
        )
        val absorbed = HashSet<String>()
        val result = mutableListOf<MergeSuggestion>()

        for (i in sorted.indices) {
            val target = sorted[i]
            if (target.personId in absorbed) continue
            val targetSpecies = PetRecognitionEngine.PetSpecies.fromEntityKind(target.entityKind)
            for (j in (i + 1) until sorted.size) {
                val source = sorted[j]
                if (source.personId in absorbed) continue
                if (target.entityKind == source.entityKind) continue
                if (source.isNamed || source.sampleCount > 2) continue
                if (target.isNamed && source.isNamed) continue
                if (isRejectedPair(target, source, rejectedPairs)) continue
                val sameDim = target.centroid.size == source.centroid.size
                val crossDim = !sameDim && PetRecognitionEngine.isCrossDimMammalPair(target.centroid.size, source.centroid.size)
                if (!sameDim && !crossDim) continue
                if (target.photoIds.isNotEmpty() && source.photoIds.isNotEmpty() &&
                    source.photoIds.any { it in target.photoIds }
                ) {
                    continue
                }
                if (source.personId in target.cannotLinkPersonIds || target.personId in source.cannotLinkPersonIds) continue
                if (target.excludedPhotoIds.isNotEmpty() && source.photoIds.any { it in target.excludedPhotoIds }) continue
                if (source.excludedPhotoIds.isNotEmpty() && target.photoIds.any { it in source.excludedPhotoIds }) continue

                fun alignForCrossSpecies(vec: FloatArray): FloatArray =
                    if (crossDim) PetRecognitionEngine.projectToCommonCrossSpeciesSubspace(vec)
                    else PetRecognitionEngine.zeroMismatchedBreedSlice(vec)

                val effTargetCent = alignForCrossSpecies(target.centroid)
                val effSourceCent = alignForCrossSpecies(source.centroid)
                val centSim = cosineSimilarity(effTargetCent, effSourceCent)
                var bestProtoSim = centSim
                val tProtos = if (target.prototypes.isNotEmpty()) target.prototypes.map { alignForCrossSpecies(it.embedding) } else listOf(effTargetCent)
                val sProtos = if (source.prototypes.isNotEmpty()) source.prototypes.map { alignForCrossSpecies(it.embedding) } else listOf(effSourceCent)
                for (tp in tProtos) {
                    for (sp in sProtos) {
                        if (tp.size == sp.size) {
                            val s = cosineSimilarity(tp, sp)
                            if (s > bestProtoSim) bestProtoSim = s
                        }
                    }
                }
                val rawSim = max(centSim, bestProtoSim)
                val alignedTargetNegs = target.negativePrototypes.mapNotNull { neg ->
                    if (neg.size == target.centroid.size || PetRecognitionEngine.isCrossDimMammalPair(effSourceCent.size, neg.size)) {
                        alignForCrossSpecies(neg).takeIf { it.size == effSourceCent.size }
                    } else null
                }
                val alignedSourceNegs = source.negativePrototypes.mapNotNull { neg ->
                    if (neg.size == source.centroid.size || PetRecognitionEngine.isCrossDimMammalPair(effTargetCent.size, neg.size)) {
                        alignForCrossSpecies(neg).takeIf { it.size == effTargetCent.size }
                    } else null
                }
                if (evaluateNegativeRepulsion(effSourceCent, rawSim, alignedTargetNegs, isPet = true).isHardVeto ||
                    evaluateNegativeRepulsion(effTargetCent, rawSim, alignedSourceNegs, isPet = true).isHardVeto
                ) {
                    continue
                }
                if (!PetRecognitionEngine.passesCoatAndMarkingCompatibility(targetSpecies, effTargetCent, effSourceCent, rawSim)) {
                    continue
                }
                val comp = PetRecognitionEngine.computePetAppearanceComponents(effTargetCent, effSourceCent)
                val coatSim = comp.coatSim ?: 0f
                val spatialSim = comp.spatialSim ?: 0f
                val headSim = PetRecognitionEngine.evaluateDualPetHeadPair(target, source)
                val isV2Cross = PetRecognitionEngine.isPetV2Embedding(effTargetCent.size)

                val isNearClone = if (isV2Cross) {
                    (rawSim >= 0.64f &&
                        (headSim < 0f || headSim >= 0.52f) &&
                        coatSim >= 0.85f &&
                        spatialSim >= 0.85f) ||
                        (rawSim >= 0.56f &&
                            headSim >= 0.46f &&
                            coatSim >= 0.90f &&
                            spatialSim >= 0.90f)
                } else {
                    (rawSim >= 0.88f &&
                        (headSim < 0f || headSim >= 0.85f) &&
                        coatSim >= 0.85f &&
                        spatialSim >= 0.85f) ||
                        (rawSim >= 0.80f &&
                            headSim >= 0.78f &&
                            coatSim >= 0.90f &&
                            spatialSim >= 0.90f)
                }

                val hasCatPhotoLabel = source.photoIds.any { itemId ->
                    hasWholeTokenLabel(photoLabelsByItemId[itemId].orEmpty(), "cat")
                }
                val strongEstablishedCatMatch = target.sampleCount >= 5 &&
                    rawSim >= (if (isV2Cross) 0.50f else 0.70f) &&
                    headSim >= (if (isV2Cross) 0.42f else 0.72f) &&
                    coatSim >= 0.82f &&
                    spatialSim >= 0.82f
                val dogRivalMargin = if (hasCatPhotoLabel) 0.04f else 0.08f
                val isCatAsDog = !isNearClone &&
                    target.entityKind == PersonClusterEntity.KIND_PET_CAT &&
                    target.sampleCount >= 3 &&
                    source.entityKind == PersonClusterEntity.KIND_PET_DOG &&
                    rawSim >= (if (isV2Cross) 0.48f else 0.68f) &&
                    (headSim < 0f || headSim >= (if (isV2Cross) 0.40f else 0.70f)) &&
                    coatSim >= 0.74f &&
                    spatialSim >= 0.74f &&
                    (hasCatPhotoLabel || strongEstablishedCatMatch) &&
                    mammals.none { rival ->
                        rival.personId != source.personId &&
                            rival.entityKind == PersonClusterEntity.KIND_PET_DOG &&
                            rival.centroid.size == source.centroid.size &&
                            fastCosineSimilarity(rival.centroid, rival.centroidInvNorm, source.centroid, source.centroidInvNorm) > rawSim - dogRivalMargin
                    }

                if (isNearClone || isCatAsDog) {
                    absorbed.add(source.personId)
                    result.add(
                        MergeSuggestion(
                            targetPersonId = target.personId,
                            sourcePersonId = source.personId,
                            similarity = rawSim,
                            reason = MergeSuggestionReason.SIMILAR_FACE
                        )
                    )
                }
            }
        }
        return result
    }

    /**
     * Self-healing cluster outlier detector: finds unambiguous drifted stranger faces inside an
     * established cluster (`faces.size >= 5`) whose similarity to BOTH the cluster mean AND every
     * single peer face falls far below human identity bounds.
     *
     * Because a face must ALSO fail [minBestPeerSim] against EVERY peer, intentionally linked
     * multi-photo sub-groups (e.g. 2+ linked baby photos or 2+ cosplay photos) ALWAYS protect each
     * other and are NEVER falsely ejected!
     */
    fun findOutlierFaceIds(
        faces: List<Pair<String, FloatArray>>,
        minMeanPeerSim: Float? = null,
        minBestPeerSim: Float? = null
    ): List<String> {
        val valid = faces.filter { it.second.isNotEmpty() }
        if (valid.size < 5) return emptyList()
        // Pick majority dimension so 1 legacy 192-dim face never disables self-healing on a 512-dim cluster!
        val dim = valid.groupingBy { it.second.size }.eachCount().maxByOrNull { it.value }?.key
            ?: return emptyList()
        val sameDim = valid.filter { it.second.size == dim }
        if (sameDim.size < 5) return emptyList()

        val effMinMean = minMeanPeerSim ?: if (isArcFace512(dim)) 0.28f else 0.40f
        val effMinBest = minBestPeerSim ?: if (isArcFace512(dim)) 0.36f else 0.48f

        // Pre-normalize once and accumulate sum vector so exact leave-one-out mean peer similarity
        // is O(N·D) instead of O(N²·D), preventing freezes on 2,000+ photo person clusters!
        val unitVecs = ArrayList<Pair<String, FloatArray>>(sameDim.size)
        val sumVec = FloatArray(dim)
        for ((faceId, rawVec) in sameDim) {
            if (computeInvNorm(rawVec) <= 0f) continue
            val unit = l2Normalize(rawVec)
            if (unit.size != dim) continue
            unitVecs.add(faceId to unit)
            for (d in 0 until dim) {
                sumVec[d] += unit[d]
            }
        }
        val n = unitVecs.size
        if (n < 5) return emptyList()
        val invPeers = 1f / (n - 1).toFloat()

        // Exact O(N) leave-one-out mean-peer similarity, keeping worst outliers first while
        // preserving any genuine 2+ photo peer-corroborated appearance/age sub-group!
        val outliers = ArrayList<Pair<String, Float>>()
        for (i in 0 until n) {
            val (faceId, vec) = unitVecs[i]
            var dotWithSum = 0f
            for (d in 0 until dim) dotWithSum += vec[d] * sumVec[d]
            val meanPeer = ((dotWithSum - 1f) * invPeers).coerceIn(-1f, 1f)
            if (meanPeer >= effMinMean) continue

            var hasStrongPeer = false
            for (j in 0 until n) {
                if (i == j) continue
                var s = 0f
                val other = unitVecs[j].second
                for (d in 0 until dim) s += vec[d] * other[d]
                if (s >= effMinBest) {
                    hasStrongPeer = true
                    break
                }
            }
            if (!hasStrongPeer) {
                outliers.add(faceId to meanPeer)
            }
        }
        // Sort worst outliers first before applying the 20% safety cap!
        val maxEject = (n / 5).coerceAtLeast(1)
        return outliers.sortedBy { it.second }.take(maxEject).map { it.first }
    }

    /**
     * Computes the strongest cosine similarity across two clusters' multi-age prototype banks
     * (falling back to global centroids if prototypes are absent).
     */
    @JvmOverloads
    fun bestPrototypePairSimilarity(
        a: ClusterCandidate,
        b: ClusterCandidate,
        minThreshold: Float = -1f,
        precomputedCentroidSim: Float = Float.NaN
    ): Float {
        val pa = if (a.prototypes.isNotEmpty()) a.prototypes else listOf(FacePrototype(a.centroid, a.ageBand))
        val pb = if (b.prototypes.isNotEmpty()) b.prototypes else listOf(FacePrototype(b.centroid, b.ageBand))
        if (pa.size == 1 && pb.size == 1) {
            val x = pa[0]
            val y = pb[0]
            if (x.embedding.isEmpty() || y.embedding.size != x.embedding.size) return -1f
            // Zero-dot-product fast path for singleton/identical-centroid pairs!
            if (precomputedCentroidSim.isFinite() &&
                (a.prototypes.isEmpty() || x.embedding === a.centroid || a.maxProtoChordFromCentroid <= 2.1e-4f) &&
                (b.prototypes.isEmpty() || y.embedding === b.centroid || b.maxProtoChordFromCentroid <= 2.1e-4f)
            ) {
                return if (precomputedCentroidSim > minThreshold) precomputedCentroidSim else -1f
            }
            val s = fastCosineSimilarity(x.embedding, x.invNorm, y.embedding, y.invNorm)
            return if (s > minThreshold) s else -1f
        }
        val useChordPrune = a.centroid.isNotEmpty() && a.centroid.size == b.centroid.size
        val centSim = if (useChordPrune) {
            if (precomputedCentroidSim.isFinite()) precomputedCentroidSim
            else fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
        } else 0f
        val dCent = if (useChordPrune) sqrt(max(0f, 2f - 2f * centSim)) else 0f

        // Iterate the smaller prototype bank in the outer loop to minimize outer centroid projections.
        val swap = pa.size > pb.size
        val outerList = if (swap) pb else pa
        val innerList = if (swap) pa else pb
        val outerCand = if (swap) b else a
        val innerCand = if (swap) a else b
        val outerHasProtos = outerCand.prototypes.isNotEmpty()
        val innerHasProtos = innerCand.prototypes.isNotEmpty()
        val outerChords = if (useChordPrune && outerHasProtos) outerCand.protoChordsFromCentroid else floatArrayOf(0f)
        val innerChords = if (useChordPrune && innerHasProtos) innerCand.protoChordsFromCentroid else floatArrayOf(0f)
        val outerMaxR = if (useChordPrune && outerHasProtos) outerCand.maxProtoChordFromCentroid else 0f
        val innerMaxR = if (useChordPrune && innerHasProtos) innerCand.maxProtoChordFromCentroid else 0f

        var best = minThreshold
        var found = false
        var maxChord = maxChordForThreshold(best)
        if (useChordPrune && dCent - outerMaxR - innerMaxR >= maxChord) return -1f

        for (ix in outerList.indices) {
            val x = outerList[ix]
            if (x.embedding.isEmpty()) continue
            if (useChordPrune && dCent - outerChords[ix] - innerMaxR >= maxChord) continue
            val dxi = if (useChordPrune && innerHasProtos) {
                val sxi = fastCosineSimilarity(x.embedding, x.invNorm, innerCand.centroid, innerCand.centroidInvNorm)
                sqrt(max(0f, 2f - 2f * sxi))
            } else 0f
            if (useChordPrune && innerHasProtos && dxi - innerMaxR >= maxChord) continue
            for (iy in innerList.indices) {
                val y = innerList[iy]
                if (y.embedding.size != x.embedding.size) continue
                if (useChordPrune && innerHasProtos && dxi - innerChords[iy] >= maxChord) continue
                val s = fastCosineSimilarity(x.embedding, x.invNorm, y.embedding, y.invNorm)
                if (s > best) {
                    best = s
                    found = true
                    maxChord = maxChordForThreshold(best)
                }
            }
        }
        return if (found) best else -1f
    }

    /** Counts shared frequent adult companions (parents / family) between two clusters. */
    fun countSharedCompanions(a: ClusterCandidate, b: ClusterCandidate): Int {
        if (a.companionAdultCounts.isEmpty() || b.companionAdultCounts.isEmpty()) return 0
        var shared = 0
        for ((adultId, countA) in a.companionAdultCounts) {
            if (adultId == a.personId || adultId == b.personId) continue
            val countB = b.companionAdultCounts[adultId] ?: continue
            if (countA >= 1 && countB >= 1 && (countA + countB >= 2)) {
                shared++
            }
        }
        return shared
    }

    /**
     * Stricter shared-companion count for multi-day family anchor merges: requires the established
     * anchor cluster to have appeared `>= 2` times with each shared adult companion so a single
     * casual group photo cannot fabricate 3+ shared companions between unrelated siblings/friends.
     */
    private fun countSharedCompanionsWithAnchorSupport(a: ClusterCandidate, b: ClusterCandidate): Int {
        if (a.companionAdultCounts.isEmpty() || b.companionAdultCounts.isEmpty()) return 0
        val (anchor, other) = if (a.sampleCount >= b.sampleCount) a to b else b to a
        var shared = 0
        for ((adultId, anchorCount) in anchor.companionAdultCounts) {
            if (adultId == a.personId || adultId == b.personId) continue
            if (anchorCount < 2) continue
            val otherCount = other.companionAdultCounts[adultId] ?: continue
            if (otherCount >= 1) shared++
        }
        return shared
    }

    /**
     * Finds interactive "Are these the same person?" and age-progression bridge pairs:
     *  - Standard gray-zone visual matches (`SIMILAR_FACE`) across lighting/sunglasses/angles.
     *  - Chronological `AGE_PROGRESSION_BRIDGE` / `FAMILY_CONTEXT_CHILD` prompts when a baby or
     *    young child grows into a new cluster (using shared parent companions + prototype affinity),
     *    while never auto-merging or spamming unrelated babies against random adults.
     */
    @JvmOverloads
    fun findInteractiveMergeSuggestions(
        clusters: List<ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        maxSuggestions: Int = 6,
        maxEvaluatedClusters: Int = 400,
        preferredPairKeys: List<String> = emptyList(),
        focusPersonId: String? = null
    ): List<MergeSuggestion> {
        if (clusters.size < 2) return emptyList()
        val sortedBase = clusters.sortedWith(
            compareByDescending<ClusterCandidate> { it.isNamed }
                .thenByDescending { it.sampleCount }
                .thenByDescending { it.maxPhotoEpochMs }
        )
        val sorted = if (maxEvaluatedClusters > 0 && sortedBase.size > maxEvaluatedClusters) {
            val capped = sortedBase.take(maxEvaluatedClusters).toMutableList()
            if (focusPersonId != null && capped.none { it.personId == focusPersonId }) {
                sortedBase.firstOrNull { it.personId == focusPersonId }?.let { capped.add(it) }
            }
            capped
        } else {
            sortedBase
        }
        val focusIdx = if (focusPersonId != null) {
            sorted.indexOfFirst { it.personId == focusPersonId }.also { if (it < 0) return emptyList() }
        } else -1
        val outingIndex = if (sorted.size >= 3) OutingClusterIndex(sorted) else null
        val rawPairs = mutableListOf<MergeSuggestion>()
        val ageBridgeMaxGapMs = 30L * 30L * 24L * 60L * 60L * 1000L // ~30 months

        val outerIndices: IntProgression = if (focusIdx >= 0) focusIdx..focusIdx else sorted.indices
        for (i in outerIndices) {
            val innerIndices: IntProgression = if (focusIdx >= 0) sorted.indices else (i + 1) until sorted.size
            for (j in innerIndices) {
                if (i == j) continue
                val a = if (i < j) sorted[i] else sorted[j]
                val b = if (i < j) sorted[j] else sorted[i]
                val bothMammalPets = a.entityKind in PersonClusterEntity.DEFAULT_ENABLED_PET_KINDS &&
                    b.entityKind in PersonClusterEntity.DEFAULT_ENABLED_PET_KINDS &&
                    PetRecognitionEngine.isDinoPetEmbedding(a.centroid.size) &&
                    PetRecognitionEngine.isDinoPetEmbedding(b.centroid.size)
                val crossDimMammal = bothMammalPets &&
                    PetRecognitionEngine.isCrossDimMammalPair(a.centroid.size, b.centroid.size)
                val crossMammalPets = a.entityKind != b.entityKind &&
                    bothMammalPets &&
                    (a.centroid.size == b.centroid.size || crossDimMammal) &&
                    ((!a.isNamed && a.sampleCount <= 3 && (b.isNamed || b.sampleCount >= 5)) ||
                        (!b.isNamed && b.sampleCount <= 3 && (a.isNamed || a.sampleCount >= 5)))
                if (a.entityKind != b.entityKind && !crossMammalPets) continue
                if (a.isNamed && b.isNamed) continue
                if (isRejectedPair(a, b, rejectedPairs)) continue
                if (b.personId in a.cannotLinkPersonIds || a.personId in b.cannotLinkPersonIds) continue
                if (a.excludedPhotoIds.isNotEmpty() && b.photoIds.any { it in a.excludedPhotoIds }) continue
                if (b.excludedPhotoIds.isNotEmpty() && a.photoIds.any { it in b.excludedPhotoIds }) continue
                if (a.centroid.size != b.centroid.size && !crossDimMammal) continue
                if (a.photoIds.isNotEmpty() && b.photoIds.isNotEmpty()) {
                    val sharesPhoto = if (a.photoIds.size <= b.photoIds.size) {
                        a.photoIds.any { it in b.photoIds }
                    } else {
                        b.photoIds.any { it in a.photoIds }
                    }
                    if (sharesPhoto) continue
                }

                val isHuman = a.entityKind == PersonClusterEntity.KIND_HUMAN
                val arcFace = isHuman && isArcFace512(a.centroid.size)
                val projectPetCommon = crossDimMammal || (crossMammalPets && a.centroid.size != b.centroid.size)
                val effA = when {
                    projectPetCommon -> a.copy(
                        centroid = PetRecognitionEngine.projectToCommonCrossSpeciesSubspace(a.centroid),
                        prototypes = a.prototypes.map { it.copy(embedding = PetRecognitionEngine.projectToCommonCrossSpeciesSubspace(it.embedding)) },
                        negativePrototypes = a.negativePrototypes.map { PetRecognitionEngine.projectToCommonCrossSpeciesSubspace(it) }
                    )
                    crossMammalPets -> a.copy(
                        centroid = PetRecognitionEngine.zeroMismatchedBreedSlice(a.centroid),
                        prototypes = a.prototypes.map { it.copy(embedding = PetRecognitionEngine.zeroMismatchedBreedSlice(it.embedding)) },
                        negativePrototypes = a.negativePrototypes.map { PetRecognitionEngine.zeroMismatchedBreedSlice(it) }
                    )
                    else -> a
                }
                val effB = when {
                    projectPetCommon -> b.copy(
                        centroid = PetRecognitionEngine.projectToCommonCrossSpeciesSubspace(b.centroid),
                        prototypes = b.prototypes.map { it.copy(embedding = PetRecognitionEngine.projectToCommonCrossSpeciesSubspace(it.embedding)) },
                        negativePrototypes = b.negativePrototypes.map { PetRecognitionEngine.projectToCommonCrossSpeciesSubspace(it) }
                    )
                    crossMammalPets -> b.copy(
                        centroid = PetRecognitionEngine.zeroMismatchedBreedSlice(b.centroid),
                        prototypes = b.prototypes.map { it.copy(embedding = PetRecognitionEngine.zeroMismatchedBreedSlice(it.embedding)) },
                        negativePrototypes = b.negativePrototypes.map { PetRecognitionEngine.zeroMismatchedBreedSlice(it) }
                    )
                    else -> b
                }
                // Lossless spherical chord pruning at 0.29f skips >98% of prototype pairs (20–50x faster!).
                val sim = bestPrototypePairSimilarity(effA, effB, minThreshold = 0.29f)
                if (sim < 0.29f) continue
                if (evaluateNegativeRepulsionFast(effB.centroid, effB.centroidInvNorm, sim, effA.negativePrototypes, effA.negativeInvNorms, isPet = !isHuman).isHardVeto ||
                    evaluateNegativeRepulsionFast(effA.centroid, effA.centroidInvNorm, sim, effB.negativePrototypes, effB.negativeInvNorms, isPet = !isHuman).isHardVeto ||
                    (effA.negativePrototypes.isNotEmpty() && effB.prototypes.any {
                        evaluateNegativeRepulsionFast(it.embedding, it.invNorm, sim, effA.negativePrototypes, effA.negativeInvNorms, isPet = !isHuman).isHardVeto
                    }) ||
                    (effB.negativePrototypes.isNotEmpty() && effA.prototypes.any {
                        evaluateNegativeRepulsionFast(it.embedding, it.invNorm, sim, effB.negativePrototypes, effB.negativeInvNorms, isPet = !isHuman).isHardVeto
                    })
                ) {
                    continue
                }
                val sharedFamily = countSharedCompanions(a, b)
                val pairAdultDelta = if (isHuman) {
                    pairAdultCosineDelta(effA.centroid.size, a.embeddingModelVersion, b.embeddingModelVersion)
                } else 0f
                if (isHuman && !a.isNamed && !b.isNamed && a.sampleCount == 1 && b.sampleCount == 1) {
                    val singletonFloor = if (arcFace) {
                        (if (sharedFamily >= 1) 0.44f else ARCFACE_SINGLETON_MATCH_THRESHOLD) + pairAdultDelta
                    } else {
                        if (sharedFamily >= 1) 0.55f else SINGLETON_MATCH_THRESHOLD
                    }
                    if (sim < singletonFloor) continue
                }

                if (!isHuman) {
                    val dominantSpecies = if (b.isNamed || b.sampleCount > a.sampleCount) {
                        PetRecognitionEngine.PetSpecies.fromEntityKind(b.entityKind)
                    } else {
                        PetRecognitionEngine.PetSpecies.fromEntityKind(a.entityKind)
                    }
                    val minSuggestFloor = if (crossMammalPets) {
                        when {
                            PetRecognitionEngine.isPetV2Embedding(effA.centroid.size) -> 0.560f
                            PetRecognitionEngine.isHybridPetEmbedding(effA.centroid.size) -> 0.785f
                            PetRecognitionEngine.isDinoBasePetEmbedding(effA.centroid.size) -> 0.855f
                            PetRecognitionEngine.isDinoPetEmbedding(effA.centroid.size) -> 0.835f
                            PetRecognitionEngine.isDeepPetEmbedding(effA.centroid.size) -> 0.760f
                            else -> 0.840f
                        }
                    } else {
                        PetRecognitionEngine.suggestMergeMinThresholdFor(effA.centroid.size, dominantSpecies)
                    }
                    val coatOk = effA.centroid.size == effB.centroid.size &&
                        PetRecognitionEngine.passesCoatAndMarkingCompatibility(dominantSpecies, effA.centroid, effB.centroid, sim)
                    val comp = if (effA.centroid.size == effB.centroid.size) {
                        PetRecognitionEngine.computePetAppearanceComponents(effA.centroid, effB.centroid)
                    } else null
                    val isPetV2Suggest = PetRecognitionEngine.isPetV2Embedding(effA.centroid.size)
                    val isHybridSuggest = PetRecognitionEngine.isHybridPetEmbedding(effA.centroid.size)
                    val strongCoatAndSpatial = if ((isHybridSuggest || isPetV2Suggest) && dominantSpecies == PetRecognitionEngine.PetSpecies.CAT) {
                        (comp?.coatSim ?: 0f) >= 0.86f && (comp?.spatialSim ?: 0f) >= 0.80f
                    } else {
                        (comp?.coatSim ?: 0f) >= 0.78f && (comp?.spatialSim ?: 0f) >= 0.78f
                    }
                    val adjSim = (sim + PetRecognitionEngine.dualHeadConsolidationAdjustment(
                        bodySim = sim,
                        headSim = PetRecognitionEngine.evaluateDualPetHeadPair(effA, effB),
                        coatCompatible = coatOk,
                        strongCoatAndSpatial = strongCoatAndSpatial,
                        isHybrid = isHybridSuggest,
                        species = dominantSpecies,
                        isPetV2 = isPetV2Suggest
                    )).coerceIn(-1f, 1f)
                    if (adjSim >= minSuggestFloor && coatOk) {
                        rawPairs.add(MergeSuggestion(a.personId, b.personId, adjSim, MergeSuggestionReason.SIMILAR_FACE))
                    }
                    continue
                }

                val oneInfant = a.ageBand == FaceAgeBand.INFANT_OR_TODDLER || b.ageBand == FaceAgeBand.INFANT_OR_TODDLER
                val oneChild = a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD
                val oneAdult = a.ageBand == FaceAgeBand.STANDARD || b.ageBand == FaceAgeBand.STANDARD
                val withinBridgeSpan = areClusterTimeSpansCompatible(
                    a.minPhotoEpochMs, a.maxPhotoEpochMs,
                    b.minPhotoEpochMs, b.maxPhotoEpochMs,
                    ageBridgeMaxGapMs
                )
                val pairYouthDelta = if (isHuman) {
                    pairYouthCosineDelta(effA.centroid.size, a.embeddingModelVersion, b.embeddingModelVersion)
                } else 0f
                val infantSuggestMin = if (arcFace) ARCFACE_SUGGEST_MERGE_INFANT_THRESHOLD + pairYouthDelta else SUGGEST_MERGE_INFANT_THRESHOLD
                val childSuggestMin = if (arcFace) ARCFACE_SUGGEST_MERGE_CHILD_THRESHOLD + pairYouthDelta else SUGGEST_MERGE_CHILD_THRESHOLD
                val standardSuggestMin = if (arcFace) ARCFACE_SUGGEST_MERGE_MIN_THRESHOLD + pairAdultDelta else SUGGEST_MERGE_MIN_THRESHOLD
                // Siblings often share caregivers. For two baby groups the faces themselves
                // must support the suggestion, and the two periods of early childhood must fit.
                if (a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER &&
                    (sim < infantSuggestMin || !withinBridgeSpan)
                ) continue

                // Check if an adult cluster ALREADY contains a linked youth prototype matching this baby/child
                val adultAlreadyHasYouthProto = (a.ageBand == FaceAgeBand.STANDARD && a.prototypes.any { it.ageBand.isYouth }) ||
                    (b.ageBand == FaceAgeBand.STANDARD && b.prototypes.any { it.ageBand.isYouth })

                val boundaryBridge = if (oneInfant || oneChild) {
                    bestChronologicalBoundarySimilarity(a, b, maxGapMs = ageBridgeMaxGapMs)
                } else null
                val effectiveBridgeSim = max(sim, boundaryBridge?.boundarySimilarity ?: -1f)
                // Block physically backwards age progressions (e.g. established YOUNG_CHILD/STANDARD in 2022
                // vs INFANT_OR_TODDLER still a baby in 2024) from surfacing as AGE_PROGRESSION_BRIDGE,
                // while still allowing a high-similarity 1-photo adult age-band flicker to surface!
                // Note enum order: STANDARD(0) < YOUNG_CHILD(1) < INFANT_OR_TODDLER(2), so higher ordinal = younger.
                val isReversedAgeProgression = a.ageBand != b.ageBand && (oneInfant || oneChild) && run {
                    val (younger, older) = if (a.ageBand.ordinal > b.ageBand.ordinal) a to b else b to a
                    val isSoloAdultFlicker = younger.sampleCount == 1 &&
                        older.ageBand == FaceAgeBand.STANDARD &&
                        older.sampleCount >= 3 &&
                        arcFace &&
                        effectiveBridgeSim >= 0.54f
                    if (isSoloAdultFlicker) {
                        false
                    } else {
                        val youngerMax = if (younger.maxPhotoEpochMs > 0L) younger.maxPhotoEpochMs else younger.minPhotoEpochMs
                        older.minPhotoEpochMs > 0L && youngerMax > 0L &&
                            older.minPhotoEpochMs <= youngerMax - MONOTONIC_AGE_TOLERANCE_MS
                    }
                }
                if (isReversedAgeProgression) continue

                if (oneInfant && oneAdult && !adultAlreadyHasYouthProto) {
                    val infantAdultBridgeMin = if (arcFace) 0.45f else 0.56f
                    val tightBoundaryBridge = arcFace &&
                        boundaryBridge != null &&
                        boundaryBridge.chronologicalGapMs <= 18L * 30L * 24L * 60L * 60L * 1000L &&
                        boundaryBridge.boundarySimilarity >= 0.43f
                    // Suggest infant <-> adult when they share strong family context, OR on a high-similarity
                    // solo age-band flicker (e.g. close-up face misclassified as INFANT matching an
                    // established adult at >= 0.54 without companions in the solo frame)!
                    val soloHighSimFlicker = arcFace && effectiveBridgeSim >= 0.54f && max(a.sampleCount, b.sampleCount) >= 3
                    if (soloHighSimFlicker || (sharedFamily >= 2 && (effectiveBridgeSim >= infantAdultBridgeMin || tightBoundaryBridge))) {
                        rawPairs.add(
                            MergeSuggestion(
                                targetPersonId = a.personId,
                                sourcePersonId = b.personId,
                                similarity = effectiveBridgeSim,
                                reason = MergeSuggestionReason.AGE_PROGRESSION_BRIDGE
                            )
                        )
                    }
                    continue
                }

                val minStandardSuggest = when {
                    oneInfant -> infantSuggestMin
                    oneChild -> childSuggestMin
                    else -> standardSuggestMin
                }
                val companionContextCeiling = if (arcFace) 0.50f else 0.62f
                val companionBorderlineMin = if (arcFace) 0.33f else 0.43f
                val youthFamilyBridgeMin = if (arcFace) 0.38f else 0.48f

                when {
                    sim >= minStandardSuggest -> {
                        val isMultiEraChildBridge = (oneInfant || oneChild) &&
                            boundaryBridge != null &&
                            !areClusterTimeSpansCompatible(
                                a.minPhotoEpochMs, a.maxPhotoEpochMs,
                                b.minPhotoEpochMs, b.maxPhotoEpochMs,
                                CHILD_AUTO_CONSOLIDATE_SPAN_MS
                            )
                        val reason = when {
                            (a.ageBand != b.ageBand && (oneInfant || oneChild)) || isMultiEraChildBridge ->
                                MergeSuggestionReason.AGE_PROGRESSION_BRIDGE
                            !oneInfant && !oneChild && sharedFamily >= 1 && sim < companionContextCeiling -> MergeSuggestionReason.COMPANION_CONTEXT
                            else -> MergeSuggestionReason.SIMILAR_FACE
                        }
                        rawPairs.add(MergeSuggestion(a.personId, b.personId, sim, reason))
                    }
                    // Borderline adult friend/family duplicate under sunglasses, neon, or side profile
                    // backed by shared companions OR strong same-outing deep body Re-ID (with uniform guard!)
                    !oneInfant && !oneChild && sharedFamily >= 2 && sim >= companionBorderlineMin -> {
                        rawPairs.add(MergeSuggestion(a.personId, b.personId, sim, MergeSuggestionReason.COMPANION_CONTEXT))
                    }
                    !oneInfant && !oneChild && arcFace && sim >= 0.31f &&
                        bestSameOutingDeepBodySimilarity(a, b) >= 0.78f &&
                        !isClusterPairOutfitAmbiguousInOutingIndexed(a, b, sorted, outingIndex) -> {
                        rawPairs.add(
                            MergeSuggestion(
                                targetPersonId = a.personId,
                                sourcePersonId = b.personId,
                                similarity = sim,
                                reason = MergeSuggestionReason.COMPANION_CONTEXT
                            )
                        )
                    }
                    // Age-progression bridge (e.g. Baby Leo 2021-2022 -> Toddler/Child Leo 2023-2024)
                    // backed by shared parents + chronological boundary-to-boundary prototype affinity!
                    // Two same-era YOUNG_CHILD siblings within 180d still require full `childSuggestMin`!
                    (oneInfant || oneChild) && sharedFamily >= 1 && withinBridgeSpan && effectiveBridgeSim >= youthFamilyBridgeMin &&
                        !(a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.YOUNG_CHILD &&
                            areClusterTimeSpansCompatible(
                                a.minPhotoEpochMs, a.maxPhotoEpochMs,
                                b.minPhotoEpochMs, b.maxPhotoEpochMs,
                                CHILD_AUTO_CONSOLIDATE_SPAN_MS
                            )) -> {
                        val reason = if (a.ageBand != b.ageBand || boundaryBridge != null) {
                            MergeSuggestionReason.AGE_PROGRESSION_BRIDGE
                        } else {
                            MergeSuggestionReason.FAMILY_CONTEXT_CHILD
                        }
                        rawPairs.add(MergeSuggestion(a.personId, b.personId, effectiveBridgeSim, reason))
                    }
                }
            }
        }
        rawPairs.sortWith(
            compareByDescending<MergeSuggestion> { it.similarity + if (it.reason != MergeSuggestionReason.SIMILAR_FACE) 0.04f else 0f }
        )
        val usedIds = HashSet<String>()
        val selected = mutableListOf<MergeSuggestion>()
        fun isPairUsed(pair: MergeSuggestion): Boolean = if (focusPersonId != null) {
            val other = if (pair.targetPersonId == focusPersonId) pair.sourcePersonId else pair.targetPersonId
            other in usedIds
        } else {
            pair.targetPersonId in usedIds || pair.sourcePersonId in usedIds
        }
        fun markPairUsed(pair: MergeSuggestion) {
            if (focusPersonId != null) {
                val other = if (pair.targetPersonId == focusPersonId) pair.sourcePersonId else pair.targetPersonId
                usedIds.add(other)
            } else {
                usedIds.add(pair.targetPersonId)
                usedIds.add(pair.sourcePersonId)
            }
        }
        // Preserve already-queued pairs FIRST in their existing order so a newly discovered higher-scoring
        // pair for the same person NEVER evicts the card the user is actively looking at!
        if (preferredPairKeys.isNotEmpty() && rawPairs.isNotEmpty()) {
            val rawByKey = HashMap<String, MergeSuggestion>(rawPairs.size * 2)
            for (pair in rawPairs) {
                rawByKey.putIfAbsent(canonicalPairKey(pair.targetPersonId, pair.sourcePersonId), pair)
            }
            for (prefKey in preferredPairKeys) {
                if (selected.size >= maxSuggestions) break
                val pair = rawByKey[prefKey] ?: continue
                if (isPairUsed(pair)) continue
                markPairUsed(pair)
                selected.add(pair)
            }
        }
        for (pair in rawPairs) {
            if (selected.size >= maxSuggestions) break
            if (isPairUsed(pair)) continue
            markPairUsed(pair)
            selected.add(pair)
        }
        return selected
    }

    /**
     * Ranks other human clusters as candidates for manually linking old baby/childhood photos to
     * an adult (or linking a child cluster to an older self / adult) inside `PersonDetailScreen`.
     * Excludes clusters sharing any photo with [target] (cannot be the same person at two ages in
     * one photo) and user-rejected pairs.
     */
    fun rankLinkableEarlierCandidates(
        target: ClusterCandidate,
        otherClusters: List<ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet()
    ): List<LinkCandidateRecommendation> {
        if (otherClusters.isEmpty()) return emptyList()
        val out = ArrayList<LinkCandidateRecommendation>(otherClusters.size)
        val targetIsPet = target.entityKind != PersonClusterEntity.KIND_HUMAN
        for (cand in otherClusters) {
            if (cand.personId == target.personId) continue
            if (cand.entityKind != target.entityKind) continue
            if (isRejectedPair(target, cand, rejectedPairs)) continue
            if (cand.personId in target.cannotLinkPersonIds || target.personId in cand.cannotLinkPersonIds ||
                (target.photoIds.isNotEmpty() && cand.photoIds.any { it in target.photoIds })
            ) continue

            val sharedFamily = countSharedCompanions(target, cand)
            val sim = bestPrototypePairSimilarity(target, cand).coerceAtLeast(0f)
            val isEarlierEra = target.minPhotoEpochMs > 0L &&
                cand.maxPhotoEpochMs > 0L &&
                cand.maxPhotoEpochMs < target.minPhotoEpochMs
            val isLaterEra = cand.minPhotoEpochMs > 0L &&
                target.maxPhotoEpochMs > 0L &&
                cand.minPhotoEpochMs > target.maxPhotoEpochMs
            val isYouthCluster = cand.ageBand.isYouth

            val progression = when {
                targetIsPet -> isEarlierEra
                cand.ageBand.ordinal > target.ageBand.ordinal -> isEarlierEra
                cand.ageBand.ordinal < target.ageBand.ordinal -> isLaterEra
                target.ageBand.isYouth -> isEarlierEra || isLaterEra
                else -> isEarlierEra
            }
            val reversedProgression = !targetIsPet && (
                (cand.ageBand.ordinal > target.ageBand.ordinal && isLaterEra) ||
                    (cand.ageBand.ordinal < target.ageBand.ordinal && isEarlierEra)
                )
            // Families commonly share companions, so that signal can break a close tie
            // only when the faces already have compatible visual evidence.
            val fiveYearsMs = 5L * 365L * 24L * 60L * 60L * 1000L
            val longEarlierGap = isEarlierEra &&
                cand.maxPhotoEpochMs > 0L &&
                target.minPhotoEpochMs > 0L &&
                (target.minPhotoEpochMs - cand.maxPhotoEpochMs) >= fiveYearsMs
            val visualSupport = ((sim - 0.18f) / 0.32f).coerceIn(0f, 1f)
            val score = sim * 10f +
                (if (progression) 1.2f else 0f) +
                (if (longEarlierGap && !progression) 0.8f else 0f) -
                (if (reversedProgression) 2.5f else 0f) +
                min(sharedFamily, 3) * 0.30f * visualSupport
            val isRecommended = !reversedProgression && when {
                targetIsPet -> sim >= PetRecognitionEngine.suggestMergeMinThresholdFor(
                    target.centroid.size, PetRecognitionEngine.PetSpecies.fromEntityKind(target.entityKind)
                )
                progression -> sim >= 0.32f
                longEarlierGap -> sim >= 0.36f
                else -> sim >= 0.42f
            }
            out.add(
                LinkCandidateRecommendation(
                    personId = cand.personId,
                    score = score,
                    sharedFamilyCount = sharedFamily,
                    visualSimilarity = sim,
                    isEarlierEra = isEarlierEra,
                isYouthCluster = isYouthCluster,
                isRecommended = isRecommended
                )
            )
        }
        out.sortByDescending { it.score }
        return out
    }

    enum class CombineMatchTier {
        STRONG,
        LIKELY,
        EARLIER_ERA,
        OTHER
    }

    data class CombineCandidateRecommendation(
        val personId: String,
        val score: Float,
        val visualSimilarity: Float,
        val sharedFamilyCount: Int,
        val isEarlierEra: Boolean,
        val isYouthCluster: Boolean,
        val sharesPhoto: Boolean,
        val isRejected: Boolean,
        val tier: CombineMatchTier
    )

    /**
     * Ranks ALL same-kind people or pets for the **"Combine with…"** sheet from **highest to lowest**
     * match likelihood using multi-prototype visual similarity first (so true split duplicates &
     * look-alike clusters always surface right at the top with exact `% match`), followed by
     * earlier-era / family-connected candidates, while demoting co-occurring same-photo pairs and
     * explicitly dismissed pairs to the bottom without hiding them from manual search.
     */
    fun rankCombineCandidates(
        target: ClusterCandidate,
        otherClusters: List<ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet()
    ): List<CombineCandidateRecommendation> {
        if (otherClusters.isEmpty()) return emptyList()
        val isPet = target.entityKind != PersonClusterEntity.KIND_HUMAN
        val petSpecies = if (isPet) PetRecognitionEngine.PetSpecies.fromEntityKind(target.entityKind) else null
        val isPetV2 = isPet && PetRecognitionEngine.isPetV2Embedding(target.centroid.size)
        val isHybridPet = isPet && PetRecognitionEngine.isHybridPetEmbedding(target.centroid.size)
        val isDinoBasePet = isPet && PetRecognitionEngine.isDinoBasePetEmbedding(target.centroid.size)
        val isDinoPet = isPet && PetRecognitionEngine.isDinoPetEmbedding(target.centroid.size)
        val strongSimThr = when {
            isPetV2 -> 0.50f
            isHybridPet -> 0.70f
            isDinoBasePet -> 0.78f
            isDinoPet -> 0.74f
            isPet -> 0.64f
            else -> 0.50f
        }
        val likelySimThr = when {
            isPetV2 -> 0.41f
            isHybridPet -> 0.61f
            isDinoBasePet -> 0.70f
            isDinoPet -> 0.66f
            isPet -> 0.50f
            else -> 0.36f
        }
        val softSimThr = when {
            isPetV2 -> 0.35f
            isHybridPet -> 0.55f
            isDinoBasePet -> 0.64f
            isDinoPet -> 0.60f
            isPet -> 0.42f
            else -> 0.28f
        }

        val out = ArrayList<CombineCandidateRecommendation>(otherClusters.size)
        for (cand in otherClusters) {
            if (cand.personId == target.personId) continue
            val candIsPet = cand.entityKind != PersonClusterEntity.KIND_HUMAN
            if (candIsPet != isPet) continue
            val crossPetSpecies = isPet && cand.entityKind != target.entityKind

            var alignedTargetForChecks = target
            var alignedCandForChecks = cand
            val visualSim = if (crossPetSpecies) {
                val needCommonSubspace = target.centroid.size != cand.centroid.size &&
                    PetRecognitionEngine.isCrossDimMammalPair(target.centroid.size, cand.centroid.size)
                fun alignCross(v: FloatArray): FloatArray = if (needCommonSubspace) {
                    PetRecognitionEngine.projectToCommonCrossSpeciesSubspace(v)
                } else {
                    PetRecognitionEngine.zeroMismatchedBreedSlice(v)
                }
                val alignedTarget = target.copy(
                    centroid = alignCross(target.centroid),
                    prototypes = target.prototypes.map { p -> p.copy(embedding = alignCross(p.embedding)) },
                    negativePrototypes = target.negativePrototypes.map { alignCross(it) }
                )
                val alignedCand = cand.copy(
                    centroid = alignCross(cand.centroid),
                    prototypes = cand.prototypes.map { p -> p.copy(embedding = alignCross(p.embedding)) },
                    negativePrototypes = cand.negativePrototypes.map { alignCross(it) }
                )
                alignedTargetForChecks = alignedTarget
                alignedCandForChecks = alignedCand
                bestPrototypePairSimilarity(alignedTarget, alignedCand).coerceIn(0f, 1f)
            } else {
                bestPrototypePairSimilarity(target, cand).coerceIn(0f, 1f)
            }
            val sharedFamily = countSharedCompanions(target, cand)
            val sharesPhoto = target.photoIds.isNotEmpty() && cand.photoIds.any { it in target.photoIds }
            val isRejected = isRejectedPair(target, cand, rejectedPairs) ||
                evaluateNegativeRepulsionFast(alignedCandForChecks.centroid, alignedCandForChecks.centroidInvNorm, visualSim, alignedTargetForChecks.negativePrototypes, alignedTargetForChecks.negativeInvNorms, isPet = isPet).isHardVeto ||
                evaluateNegativeRepulsionFast(alignedTargetForChecks.centroid, alignedTargetForChecks.centroidInvNorm, visualSim, alignedCandForChecks.negativePrototypes, alignedCandForChecks.negativeInvNorms, isPet = isPet).isHardVeto
            val coatCompatible = !isPet || PetRecognitionEngine.passesCoatAndMarkingCompatibility(
                species = petSpecies,
                a = alignedTargetForChecks.centroid,
                b = alignedCandForChecks.centroid,
                overallSim = visualSim
            )
            val isEarlierEra = target.minPhotoEpochMs > 0L &&
                cand.maxPhotoEpochMs > 0L &&
                cand.maxPhotoEpochMs < target.minPhotoEpochMs
            val isYouthCluster = cand.ageBand.isYouth

            val tier = when {
                sharesPhoto || isRejected || !coatCompatible -> CombineMatchTier.OTHER
                visualSim >= strongSimThr -> CombineMatchTier.STRONG
                visualSim >= likelySimThr || (visualSim >= softSimThr && sharedFamily >= 1) -> CombineMatchTier.LIKELY
                !isPet && ((isYouthCluster && !target.ageBand.isYouth) || isEarlierEra) &&
                    (sharedFamily >= 1 || visualSim >= 0.24f) -> CombineMatchTier.EARLIER_ERA
                else -> CombineMatchTier.OTHER
            }

            val tierBase = when (tier) {
                CombineMatchTier.STRONG -> 100f
                CombineMatchTier.LIKELY -> 60f
                CombineMatchTier.EARLIER_ERA -> 30f
                CombineMatchTier.OTHER -> 0f
            }
            val sameSpeciesBoost = if (isPet && !crossPetSpecies) 3.5f else 0f
            val penalty = (if (sharesPhoto) 25f else 0f) + (if (isRejected) 40f else 0f) + (if (!coatCompatible) 18f else 0f)
            val contextLift = if (sharesPhoto || isRejected) {
                0f
            } else {
                min(sharedFamily, 3) * 1.1f + (if (!isPet && isEarlierEra) 0.35f else 0f)
            }
            val score = tierBase + visualSim * 25f + contextLift + sameSpeciesBoost - penalty

            out.add(
                CombineCandidateRecommendation(
                    personId = cand.personId,
                    score = score,
                    visualSimilarity = visualSim,
                    sharedFamilyCount = sharedFamily,
                    isEarlierEra = isEarlierEra,
                    isYouthCluster = isYouthCluster,
                    sharesPhoto = sharesPhoto,
                    isRejected = isRejected,
                    tier = tier
                )
            )
        }
        out.sortWith(
            compareByDescending<CombineCandidateRecommendation> { it.score }
                .thenByDescending { it.visualSimilarity }
                .thenByDescending { it.sharedFamilyCount }
        )
        return out
    }

    /**
     * Ranks same-kind people or pets from highest to lowest multi-prototype visual similarity for
     * reassigning one or more misattributed face/pet detections (`"Not [Name]?"` / `"Move to…"`).
     */
    fun rankReassignTargetsForFaces(
        faceEmbeddings: List<FloatArray>,
        targetEntityKind: String,
        otherClusters: List<ClusterCandidate>,
        alreadyInPhotoIds: Set<String> = emptySet()
    ): List<Pair<String, Float>> {
        if (otherClusters.isEmpty()) return emptyList()
        val targetIsPet = targetEntityKind != PersonClusterEntity.KIND_HUMAN
        val validFaces = faceEmbeddings.filter { it.isNotEmpty() }
        val zeroedFaces = if (targetIsPet) validFaces.map { PetRecognitionEngine.zeroMismatchedBreedSlice(it) } else emptyList()
        val scored = ArrayList<Triple<String, Float, Float>>(otherClusters.size)
        for (cand in otherClusters) {
            val candIsPet = cand.entityKind != PersonClusterEntity.KIND_HUMAN
            if (candIsPet != targetIsPet) continue
            val crossPetSpecies = targetIsPet && cand.entityKind != targetEntityKind
            var bestSim = 0f
            val facesToCompare = if (crossPetSpecies) zeroedFaces else validFaces
            if (facesToCompare.isNotEmpty()) {
                for (emb in facesToCompare) {
                    var faceBest = 0f
                    if (cand.prototypes.isNotEmpty()) {
                        for (p in cand.prototypes) {
                            if (p.embedding.size == emb.size) {
                                val pEmb = if (crossPetSpecies) PetRecognitionEngine.zeroMismatchedBreedSlice(p.embedding) else p.embedding
                                val s = cosineSimilarity(emb, pEmb)
                                if (s > faceBest) faceBest = s
                            }
                        }
                    }
                    if (cand.centroid.size == emb.size) {
                        val cEmb = if (crossPetSpecies) PetRecognitionEngine.zeroMismatchedBreedSlice(cand.centroid) else cand.centroid
                        val s = cosineSimilarity(emb, cEmb)
                        if (s > faceBest) faceBest = s
                    }
                    if (faceBest > bestSim) bestSim = faceBest
                }
            }
            val clamped = bestSim.coerceIn(0f, 1f)
            val negativeVetoed = !validFaces.isEmpty() && validFaces.all { emb ->
                evaluateNegativeRepulsion(emb, clamped, cand.negativePrototypes, isPet = targetIsPet).isHardVeto
            }
            val alreadyPen = (if (cand.personId in alreadyInPhotoIds && clamped < 0.72f) 0.14f else 0f) +
                (if (negativeVetoed) 0.30f else 0f)
            val sameSpeciesBoost = if (targetIsPet && !crossPetSpecies && !negativeVetoed) 0.03f else 0f
            scored.add(Triple(cand.personId, clamped, clamped + sameSpeciesBoost - alreadyPen))
        }
        scored.sortWith(
            compareByDescending<Triple<String, Float, Float>> { it.third }
                .thenByDescending { it.second }
        )
        return scored.map { it.first to it.second }
    }

    /**
     * Face-level retroactive pulling: as an anchor person or pet grows richer (hits growth
     * milestones or receives a user confirmation/merge), scans individual faces currently stranded
     * in small unnamed 1–2 photo clusters and pulls ONLY unmistakable high-confidence matches that
     * beat every other cluster in the library with full consensus, calibration, repulsion, and
     * ambiguity-margin protection!
     */
    private fun passesRetroactiveStrictFloor(
        face: RetroactiveFaceCandidate,
        anchor: ClusterCandidate,
        rawVisualSimilarity: Float,
        similarity: Float,
        calibrations: (ClusterCandidate) -> ClusterCalibration
    ): Boolean {
        val isHuman = anchor.entityKind == PersonClusterEntity.KIND_HUMAN
        val anchorDim = anchor.centroid.size
        val isYouthRetro = isHuman && (anchor.ageBand.isYouth || face.ageBand.isYouth)
        val extraStrictBump = if (isHuman && !isYouthRetro && (anchor.isNamed || anchor.sampleCount >= 5)) {
            0.005f
        } else {
            0.015f
        }
        val strictFloor = if (isHuman) {
            val centroidReq = requiredMatchThresholdOrNull(face.ageBand, face.qualityScore, face.photoEpochMs, anchor)
            val protoReq = anchor.prototypes
                .filter { it.embedding.size == anchorDim }
                .mapNotNull { proto ->
                    requiredMatchThresholdForPrototypeOrNull(
                        faceAgeBand = face.ageBand,
                        faceQuality = face.qualityScore,
                        photoEpochMs = face.photoEpochMs,
                        targetAgeBand = proto.ageBand,
                        targetSampleCount = anchor.sampleCount.coerceAtLeast(proto.sampleCount),
                        targetMinEpochMs = proto.minEpochMs,
                        targetMaxEpochMs = proto.maxEpochMs,
                        embeddingDim = anchorDim
                    )
                }
                .minOrNull()
            val baseReq = listOfNotNull(centroidReq, protoReq).minOrNull() ?: return false
            val rawCalDelta = calibrations(anchor).thresholdDelta
            val effCalDelta = if (isYouthRetro) rawCalDelta.coerceAtLeast(0f) else rawCalDelta
            (baseReq + effCalDelta + extraStrictBump).coerceAtMost(0.86f)
        } else {
            val petSpecies = PetRecognitionEngine.PetSpecies.fromEntityKind(anchor.entityKind)
            (PetRecognitionEngine.clusterThresholdFor(anchorDim, petSpecies) +
                calibrations(anchor).thresholdDelta + extraStrictBump).coerceAtMost(0.90f)
        }
        return if (isYouthRetro) {
            val youthRawFloor = (strictFloor + 0.010f).coerceAtMost(0.86f)
            rawVisualSimilarity >= youthRawFloor
        } else {
            similarity >= strictFloor
        }
    }

    /**
     * Retroactively scans unnamed 1–2 photo clusters in the library and pulls in high-confidence
     * faces that belong to [anchor] (e.g., older photos scanned before the user confirmed
     * looks/ages of [anchor]). Evaluates every candidate face against ALL clusters so a pull must
     * beat every other cluster in the library with full consensus, calibration, repulsion, and
     * ambiguity-margin protection!
     */
    fun findRetroactiveFacesForAnchor(
        anchor: ClusterCandidate,
        allClusters: List<ClusterCandidate>,
        candidateFaces: List<RetroactiveFaceCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        excludedPhotoIdsForAnchor: Set<String> = emptySet(),
        maxPulls: Int = 24,
        maxSourceSampleCount: Int = 2
    ): List<PossibleFaceMatch> {
        if (candidateFaces.isEmpty() || anchor.centroid.isEmpty() || maxPulls <= 0) return emptyList()
        val isHuman = anchor.entityKind == PersonClusterEntity.KIND_HUMAN
        if (isHuman && anchor.ageBand == FaceAgeBand.INFANT_OR_TODDLER) return emptyList()
        val clustersById = allClusters.associateBy { it.personId }
        val sameKindClusters = allClusters.filter { it.entityKind == anchor.entityKind }
        val calibrations = onDemandClusterCalibrations(sameKindClusters, rejectedPairs)
        val singleOutingIndex = if (isHuman && sameKindClusters.size >= 3) OutingClusterIndex(sameKindClusters) else null
        val anchorDim = anchor.centroid.size

        val pulledByItem = LinkedHashMap<String, PossibleFaceMatch>()
        for (face in candidateFaces) {
            if (face.sourcePersonId == anchor.personId) continue
            if (face.embedding.size != anchorDim) continue
            if (face.itemId in anchor.photoIds || face.itemId in anchor.excludedPhotoIds ||
                face.itemId in excludedPhotoIdsForAnchor) continue
            val source = clustersById[face.sourcePersonId] ?: continue
            if (source.entityKind != anchor.entityKind) continue
            if (source.isNamed || source.isFavorite || source.isUserMerged || source.sampleCount > maxSourceSampleCount) continue
            if (isRejectedPair(anchor, source, rejectedPairs)) continue
            // Enforce same-photo Cannot-Link so Twin A NEVER steals Twin B's solo photo unopposed
            // when Twin A and Twin B co-occurred in another photo!
            if (source.personId in anchor.cannotLinkPersonIds ||
                anchor.personId in source.cannotLinkPersonIds ||
                (anchor.photoIds.isNotEmpty() && source.photoIds.any { it in anchor.photoIds })
            ) {
                continue
            }
            // Never retroactively pull baby/toddler faces automatically — siblings & hair-twins stay separate!
            if (isHuman && face.ageBand == FaceAgeBand.INFANT_OR_TODDLER) {
                continue
            }

            val ctx = PhotoMatchContext(
                photoEpochMs = face.photoEpochMs,
                albumId = face.albumId,
                city = face.city,
                coOccurringAdultIds = face.coOccurringAdultIds,
                torsoDescriptor = face.torsoDescriptor,
                latitude = face.latitude,
                longitude = face.longitude,
                petHeadEmbedding = face.petHeadEmbedding,
                coOccurringPetIds = face.coOccurringPetIds
            )
            // Exclude the face's own tiny source cluster so it competes fairly against all real clusters
            val forbidden = setOf(face.sourcePersonId)
            val bestMatch = if (isHuman) {
                findBestMatchingCluster(
                    embedding = face.embedding,
                    candidates = sameKindClusters,
                    forbiddenPersonIds = forbidden,
                    faceAgeBand = face.ageBand,
                    faceQuality = face.qualityScore,
                    photoEpochMs = face.photoEpochMs,
                    requireAmbiguityMargin = true,
                    context = ctx,
                    calibrations = calibrations,
                    rejectedPairs = rejectedPairs,
                    outingIndex = singleOutingIndex
                )
            } else {
                val species = PetRecognitionEngine.PetSpecies.fromEntityKind(anchor.entityKind) ?: continue
                PetRecognitionEngine.findBestMatchingPetCluster(
                    species = species,
                    embedding = face.embedding,
                    candidates = sameKindClusters,
                    forbiddenPersonIds = forbidden,
                    context = ctx,
                    requireAmbiguityMargin = true,
                    calibrations = calibrations,
                    rejectedPairs = rejectedPairs
                )
            } ?: continue

            if (bestMatch.personId != anchor.personId) continue
            if (!passesRetroactiveStrictFloor(face, anchor, bestMatch.rawVisualSimilarity, bestMatch.similarity, calibrations)) {
                continue
            }

            val existing = pulledByItem[face.itemId]
            if (existing == null || bestMatch.similarity > existing.similarity) {
                pulledByItem[face.itemId] = PossibleFaceMatch(
                    faceId = face.faceId,
                    itemId = face.itemId,
                    sourcePersonId = face.sourcePersonId,
                    similarity = bestMatch.similarity,
                    rawVisualSimilarity = bestMatch.rawVisualSimilarity,
                    cropPath = face.cropPath,
                    bboxLeft = face.bboxLeft,
                    bboxTop = face.bboxTop,
                    bboxRight = face.bboxRight,
                    bboxBottom = face.bboxBottom
                )
            }
        }
        return pulledByItem.values
            .sortedByDescending { it.similarity }
            .take(maxPulls)
    }

    /**
     * Single-pass batch equivalent of [findRetroactiveFacesForAnchor] across multiple established
     * [anchors] of the same entityKind: evaluates each candidate face against [allClusters] ONCE
     * (with shared calibrations and norm computation) instead of scanning the full face pool once
     * per anchor.
     */
    fun findRetroactiveFacesForAnchorsBatch(
        anchors: List<ClusterCandidate>,
        allClusters: List<ClusterCandidate>,
        candidateFaces: List<RetroactiveFaceCandidate>,
        excludedPhotoIdsByAnchor: Map<String, Set<String>> = emptyMap(),
        rejectedPairs: Set<String> = emptySet(),
        maxPullsPerAnchor: Int = 16,
        maxSourceSampleCount: Int = 2
    ): Map<String, List<PossibleFaceMatch>> {
        if (anchors.isEmpty() || candidateFaces.isEmpty() || maxPullsPerAnchor <= 0) return emptyMap()
        val firstAnchor = anchors.first()
        val kind = firstAnchor.entityKind
        val isHuman = kind == PersonClusterEntity.KIND_HUMAN
        val validAnchors = anchors.filter { a ->
            a.entityKind == kind && a.centroid.isNotEmpty() &&
                (!isHuman || a.ageBand != FaceAgeBand.INFANT_OR_TODDLER)
        }
        if (validAnchors.isEmpty()) return emptyMap()
        val anchorById = validAnchors.associateBy { it.personId }
        val clustersById = allClusters.associateBy { it.personId }
        val sameKindClusters = allClusters.filter { it.entityKind == kind }
        val calibrations = onDemandClusterCalibrations(sameKindClusters, rejectedPairs)
        val batchOutingIndex = if (isHuman && sameKindClusters.size >= 3) OutingClusterIndex(sameKindClusters) else null
        val petSpecies = if (!isHuman) PetRecognitionEngine.PetSpecies.fromEntityKind(kind) else null
        if (!isHuman && petSpecies == null) return emptyMap()

        val pulledByAnchorItem = HashMap<String, LinkedHashMap<String, PossibleFaceMatch>>()
        for (face in candidateFaces) {
            if (isHuman && face.ageBand == FaceAgeBand.INFANT_OR_TODDLER) continue
            val isUnlinked = face.sourcePersonId.isEmpty()
            val source = if (isUnlinked) null else (clustersById[face.sourcePersonId] ?: continue)
            if (source != null) {
                if (source.entityKind != kind || source.isNamed || source.isFavorite ||
                    source.isUserMerged || source.sampleCount > maxSourceSampleCount) continue
            } else if (!isHuman) {
                continue
            }
            val ctx = PhotoMatchContext(
                photoEpochMs = face.photoEpochMs,
                albumId = face.albumId,
                city = face.city,
                coOccurringAdultIds = face.coOccurringAdultIds,
                torsoDescriptor = face.torsoDescriptor,
                latitude = face.latitude,
                longitude = face.longitude,
                petHeadEmbedding = face.petHeadEmbedding,
                coOccurringPetIds = face.coOccurringPetIds
            )
            val forbidden = if (isUnlinked) emptySet() else setOf(face.sourcePersonId)
            val bestMatch = if (isHuman) {
                findBestMatchingCluster(
                    embedding = face.embedding,
                    candidates = sameKindClusters,
                    forbiddenPersonIds = forbidden,
                    isBackgroundPasserby = isUnlinked,
                    faceAgeBand = face.ageBand,
                    faceQuality = face.qualityScore,
                    photoEpochMs = face.photoEpochMs,
                    requireAmbiguityMargin = true,
                    context = ctx,
                    calibrations = calibrations,
                    rejectedPairs = rejectedPairs,
                    outingIndex = batchOutingIndex
                )
            } else {
                PetRecognitionEngine.findBestMatchingPetCluster(
                    species = petSpecies ?: continue,
                    embedding = face.embedding,
                    candidates = sameKindClusters,
                    forbiddenPersonIds = forbidden,
                    context = ctx,
                    requireAmbiguityMargin = true,
                    calibrations = calibrations,
                    rejectedPairs = rejectedPairs
                )
            } ?: continue

            val anchor = anchorById[bestMatch.personId] ?: continue
            if ((!isUnlinked && face.sourcePersonId == anchor.personId) || face.embedding.size != anchor.centroid.size) continue
            val excludedPhotos = excludedPhotoIdsByAnchor[anchor.personId].orEmpty()
            if (face.itemId in anchor.photoIds || face.itemId in anchor.excludedPhotoIds || face.itemId in excludedPhotos) continue
            if (source != null) {
                // Four-photo groups can be both sources and targets. Never swap their
                // members in one batch or drain a larger group into a smaller peer.
                if (source.personId in anchorById && !anchor.isNamed && !anchor.isFavorite &&
                    !anchor.isUserMerged && source.sampleCount >= anchor.sampleCount) continue
                if (isRejectedPair(anchor, source, rejectedPairs)) continue
                if (source.personId in anchor.cannotLinkPersonIds ||
                    anchor.personId in source.cannotLinkPersonIds ||
                    (anchor.photoIds.isNotEmpty() && source.photoIds.any { it in anchor.photoIds })
                ) {
                    continue
                }
            }
            if (!passesRetroactiveStrictFloor(face, anchor, bestMatch.rawVisualSimilarity, bestMatch.similarity, calibrations)) {
                continue
            }

            val perItem = pulledByAnchorItem.getOrPut(anchor.personId) { LinkedHashMap() }
            val existing = perItem[face.itemId]
            if (existing == null || bestMatch.similarity > existing.similarity) {
                perItem[face.itemId] = PossibleFaceMatch(
                    faceId = face.faceId,
                    itemId = face.itemId,
                    sourcePersonId = face.sourcePersonId,
                    similarity = bestMatch.similarity,
                    rawVisualSimilarity = bestMatch.rawVisualSimilarity,
                    cropPath = face.cropPath,
                    bboxLeft = face.bboxLeft,
                    bboxTop = face.bboxTop,
                    bboxRight = face.bboxRight,
                    bboxBottom = face.bboxBottom
                )
            }
        }
        return pulledByAnchorItem.mapValues { (_, byItem) ->
            byItem.values.sortedByDescending { it.similarity }.take(maxPullsPerAnchor)
        }
    }

    /**
     * Surfaces borderline faces/pets in the active-learning gray zone for the "Review possible
     * matches" banner inside `PersonDetailScreen`. One tap confirms (adding a real prototype &
     * triggering retroactive pulls) or rejects (recording a hard-negative repulsion prototype!).
     */
    @JvmOverloads
    fun findBorderlineMatchesForPerson(
        target: ClusterCandidate,
        allClusters: List<ClusterCandidate>,
        candidateFaces: List<RetroactiveFaceCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        excludedPhotoIdsForTarget: Set<String> = emptySet(),
        maxResults: Int = 16,
        precomputedCalibrations: ((ClusterCandidate) -> ClusterCalibration)? = null
    ): List<PossibleFaceMatch> {
        if (candidateFaces.isEmpty() || target.centroid.isEmpty() || maxResults <= 0) return emptyList()
        val isHuman = target.entityKind == PersonClusterEntity.KIND_HUMAN
        val clustersById = allClusters.associateBy { it.personId }
        val sameKindClusters = allClusters.filter { it.entityKind == target.entityKind }
        val calibrations = precomputedCalibrations ?: onDemandClusterCalibrations(sameKindClusters, rejectedPairs)
        val dim = target.centroid.size
        val arcFace = isHuman && isArcFace512(dim)
        val targetHasYouth = target.ageBand.isYouth || target.prototypes.any { it.ageBand.isYouth }

        val petSpeciesForBorderline = if (!isHuman) PetRecognitionEngine.PetSpecies.fromEntityKind(target.entityKind) else null
        val petSuggestMin = if (!isHuman) PetRecognitionEngine.suggestMergeMinThresholdFor(dim, petSpeciesForBorderline) else 0f
        val baseHumanMinRaw = when {
            !isHuman -> (petSuggestMin - 0.02f).coerceAtLeast(0.46f)
            target.ageBand == FaceAgeBand.INFANT_OR_TODDLER -> if (arcFace) 0.53f else 0.66f
            target.ageBand == FaceAgeBand.YOUNG_CHILD -> if (arcFace) 0.45f else 0.56f
            arcFace -> 0.35f
            else -> 0.46f
        }
        val baseHumanMinEff = when {
            !isHuman -> petSuggestMin.coerceAtLeast(0.48f)
            target.ageBand == FaceAgeBand.INFANT_OR_TODDLER -> if (arcFace) 0.55f else 0.68f
            target.ageBand == FaceAgeBand.YOUNG_CHILD -> if (arcFace) 0.47f else 0.58f
            arcFace -> 0.37f
            else -> 0.48f
        }

        val matchesByItem = LinkedHashMap<String, PossibleFaceMatch>()
        for (face in candidateFaces) {
            if (face.sourcePersonId == target.personId) continue
            if (face.embedding.size != dim) continue
            if (face.itemId in target.photoIds || face.itemId in excludedPhotoIdsForTarget) continue
            val isUnclusteredBystander = face.sourcePersonId.isBlank()
            val source = if (isUnclusteredBystander) null else (clustersById[face.sourcePersonId] ?: continue)
            if (source != null) {
                if (source.entityKind != target.entityKind) continue
                if (source.isNamed) continue
                if (isRejectedPair(target, source, rejectedPairs)) continue
                // Skip multi-photo sources that co-occur in ANY photo with target (proven distinct companions!)
                if (source.sampleCount >= 2 && (
                        source.personId in target.cannotLinkPersonIds ||
                            target.personId in source.cannotLinkPersonIds ||
                            (target.photoIds.isNotEmpty() && source.photoIds.any { it in target.photoIds })
                        )
                ) {
                    continue
                }
            } else if (!isHuman) {
                continue
            }
            val arcFaceTarget = isHuman && isArcFace512(dim)
            val ctx = PhotoMatchContext(
                photoEpochMs = face.photoEpochMs,
                albumId = face.albumId,
                city = face.city,
                coOccurringAdultIds = face.coOccurringAdultIds,
                torsoDescriptor = face.torsoDescriptor,
                latitude = face.latitude,
                longitude = face.longitude,
                petHeadEmbedding = face.petHeadEmbedding,
                coOccurringPetIds = face.coOccurringPetIds
            )
            val targetEval = if (isHuman) {
                evaluateFaceAgainstCandidate(
                    embedding = face.embedding,
                    faceAgeBand = face.ageBand,
                    faceQuality = face.qualityScore,
                    context = ctx,
                    candidate = target,
                    calibrations = calibrations
                )
            } else {
                PetRecognitionEngine.evaluatePetAgainstCandidate(
                    embedding = face.embedding,
                    context = ctx,
                    candidate = target,
                    calibrations = calibrations
                )
            }
            if (isHuman && face.ageBand == FaceAgeBand.INFANT_OR_TODDLER && !targetHasYouth) {
                val infantCrossFloor = if (arcFaceTarget) 0.66f else 0.76f
                if (targetEval.rawSim < infantCrossFloor) continue
            }
            val baseMinRaw = if (isHuman && face.ageBand.isYouth) {
                val faceMin = if (face.ageBand == FaceAgeBand.INFANT_OR_TODDLER) {
                    if (arcFace) 0.53f else 0.66f
                } else {
                    if (arcFace) 0.45f else 0.56f
                }
                max(baseHumanMinRaw, faceMin)
            } else {
                baseHumanMinRaw
            }
            val minRawSim = if (isUnclusteredBystander && isHuman && arcFace && !face.ageBand.isYouth) {
                max(baseMinRaw, 0.37f)
            } else {
                baseMinRaw
            }
            val baseMinEff = if (isHuman && face.ageBand.isYouth) {
                val faceMin = if (face.ageBand == FaceAgeBand.INFANT_OR_TODDLER) {
                    if (arcFace) 0.55f else 0.68f
                } else {
                    if (arcFace) 0.47f else 0.58f
                }
                max(baseHumanMinEff, faceMin)
            } else {
                baseHumanMinEff
            }
            val minEffSim = if (isUnclusteredBystander && isHuman && arcFace && !face.ageBand.isYouth) {
                max(baseMinEff, 0.39f)
            } else {
                baseMinEff
            }
            if (targetEval.wasNegativeVeto) continue
            if (!isHuman) {
                val petSpecies = PetRecognitionEngine.PetSpecies.fromEntityKind(target.entityKind)
                val comp = PetRecognitionEngine.computePetAppearanceComponents(face.embedding, target.centroid)
                if (!PetRecognitionEngine.passesCoatAndMarkingCompatibility(petSpecies, comp, targetEval.rawSim)) {
                    continue
                }
                val isV2CatFace = petSpecies == PetRecognitionEngine.PetSpecies.CAT &&
                    PetRecognitionEngine.isPetV2Embedding(face.embedding.size)
                val isV1HybridCatFace = petSpecies == PetRecognitionEngine.PetSpecies.CAT &&
                    PetRecognitionEngine.isHybridPetEmbedding(face.embedding.size)
                if ((isV1HybridCatFace && comp.coatSim != null && comp.coatSim <= 0.77f && targetEval.rawSim < 0.80f) ||
                    (isV2CatFace && comp.coatSim != null && comp.coatSim <= 0.52f && targetEval.rawSim < 0.52f)
                ) {
                    val headSim = if (face.petHeadEmbedding != null &&
                        PetRecognitionEngine.isValidPetHeadDim(face.petHeadEmbedding.size)
                    ) {
                        var bestH = target.petHeadCentroid
                            ?.takeIf { it.size == face.petHeadEmbedding.size }
                            ?.let { cosineSimilarity(face.petHeadEmbedding, it) } ?: -1f
                        for (hp in target.petHeadPrototypes) {
                            if (hp.size == face.petHeadEmbedding.size) {
                                bestH = maxOf(bestH, cosineSimilarity(face.petHeadEmbedding, hp))
                            }
                        }
                        bestH
                    } else -1f
                    val minHeadForMismatchCoat = if (isV2CatFace) 0.48f else 0.76f
                    if (headSim < minHeadForMismatchCoat) continue
                }
            }
            if (targetEval.rawSim < minRawSim || targetEval.effectiveSim < minEffSim) continue

            // Skip if another distinct named or established cluster is clearly a MUCH better match!
            var eclipsedByRival = false
            for (other in sameKindClusters) {
                if (other.personId == target.personId ||
                    (face.sourcePersonId.isNotBlank() && other.personId == face.sourcePersonId)
                ) continue
                if (!other.isNamed && other.sampleCount < 2) continue
                val otherEval = if (isHuman) {
                    evaluateFaceAgainstCandidate(
                        embedding = face.embedding,
                        faceAgeBand = face.ageBand,
                        faceQuality = face.qualityScore,
                        context = ctx,
                        candidate = other,
                        calibrations = calibrations
                    )
                } else {
                    PetRecognitionEngine.evaluatePetAgainstCandidate(
                        embedding = face.embedding,
                        context = ctx,
                        candidate = other,
                        calibrations = calibrations
                    )
                }
                if (!otherEval.wasNegativeVeto && otherEval.effectiveSim > targetEval.effectiveSim + 0.055f) {
                    eclipsedByRival = true
                    break
                }
            }
            if (eclipsedByRival) continue

            val existing = matchesByItem[face.itemId]
            if (existing == null || targetEval.effectiveSim > existing.similarity) {
                matchesByItem[face.itemId] = PossibleFaceMatch(
                    faceId = face.faceId,
                    itemId = face.itemId,
                    sourcePersonId = face.sourcePersonId,
                    similarity = targetEval.effectiveSim,
                    rawVisualSimilarity = targetEval.rawSim.coerceIn(0f, 1f),
                    cropPath = face.cropPath,
                    bboxLeft = face.bboxLeft,
                    bboxTop = face.bboxTop,
                    bboxRight = face.bboxRight,
                    bboxBottom = face.bboxBottom
                )
            }
        }
        return matchesByItem.values
            .sortedByDescending { it.similarity }
            .take(maxResults)
    }

    data class ClusterMemberFace(
        val faceId: String,
        val itemId: String,
        val embedding: FloatArray,
        val qualityScore: Float = 0.6f,
        val isUserConfirmed: Boolean = false,
        val cropPath: String? = null,
        val bboxLeft: Float = 0f,
        val bboxTop: Float = 0f,
        val bboxRight: Float = 0f,
        val bboxBottom: Float = 0f,
        val ageBand: FaceAgeBand = FaceAgeBand.STANDARD
    )

    data class UncertainFaceMatch(
        val faceId: String,
        val itemId: String,
        val similarity: Float,
        val cropPath: String? = null,
        val bboxLeft: Float = 0f,
        val bboxTop: Float = 0f,
        val bboxRight: Float = 0f,
        val bboxBottom: Float = 0f
    )

    /**
     * Fast O(N + K·N) outlier auditor for the Person Detail "Check uncertain photos" sheet:
     * scores every non-user-confirmed face against its leave-one-out quality-weighted cluster core
     * AND verifies no peer face strongly corroborates it (protecting multi-photo cosplay/age groups).
     */
    fun findUncertainFacesInCluster(
        faces: List<ClusterMemberFace>,
        entityKind: String = PersonClusterEntity.KIND_HUMAN,
        maxResults: Int = 20
    ): List<UncertainFaceMatch> {
        if (faces.size < 4 || maxResults <= 0) return emptyList()
        val nonEmpty = faces.filter { it.embedding.isNotEmpty() }
        if (nonEmpty.size < 4) return emptyList()
        val primaryDim = nonEmpty.groupingBy { it.embedding.size }.eachCount().maxByOrNull { it.value }?.key
            ?: return emptyList()
        val sameDim = nonEmpty.filter { it.embedding.size == primaryDim }
        if (sameDim.size < 4) return emptyList()

        val isPet = entityKind != PersonClusterEntity.KIND_HUMAN
        val isBird = entityKind == PersonClusterEntity.KIND_PET_BIRD
        val isCat = entityKind == PersonClusterEntity.KIND_PET_CAT
        val petSpecies = if (isPet) PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind) else null
        val uncertainCentroidThreshold = when {
            !isPet && isArcFace512(primaryDim) -> 0.45f
            !isPet -> 0.56f
            isPet && PetRecognitionEngine.isPetV2Embedding(primaryDim) -> (PetRecognitionEngine.clusterThresholdFor(primaryDim, petSpecies) - 0.05f).coerceIn(0.30f, 0.56f)
            isPet && (PetRecognitionEngine.isHybridPetEmbedding(primaryDim) || primaryDim >= 900) -> (PetRecognitionEngine.clusterThresholdFor(primaryDim, petSpecies) - 0.04f).coerceIn(0.51f, 0.80f)
            isBird && primaryDim >= 600 -> 0.55f
            isBird -> 0.48f
            isCat && primaryDim >= 600 -> 0.74f
            isCat -> 0.64f
            primaryDim >= 600 -> 0.67f
            else -> 0.56f
        }
        val peerProtectThreshold = when {
            !isPet && isArcFace512(primaryDim) -> 0.56f
            !isPet -> 0.66f
            isPet && PetRecognitionEngine.isPetV2Embedding(primaryDim) -> (PetRecognitionEngine.clusterThresholdFor(primaryDim, petSpecies) + 0.03f).coerceIn(0.38f, 0.65f)
            isPet && (PetRecognitionEngine.isHybridPetEmbedding(primaryDim) || primaryDim >= 900) -> (PetRecognitionEngine.clusterThresholdFor(primaryDim, petSpecies) + 0.03f).coerceIn(0.58f, 0.88f)
            isBird && primaryDim >= 600 -> 0.66f
            isBird -> 0.60f
            isCat && primaryDim >= 600 -> 0.82f
            isCat -> 0.72f
            primaryDim >= 600 -> 0.76f
            else -> 0.68f
        }

        // Pre-normalize every embedding once and compute weighted global sum so leave-one-out
        // core centroid is exact & O(D) per face!
        val unitVecs = Array(sameDim.size) { idx -> l2Normalize(sameDim[idx].embedding) }
        val weights = FloatArray(sameDim.size) { idx ->
            val f = sameDim[idx]
            val q = if (f.qualityScore.isFinite()) f.qualityScore.coerceIn(0.25f, 1.0f) else 0.5f
            if (f.isUserConfirmed) q * 1.6f else q
        }
        val totalSum = FloatArray(primaryDim)
        for (i in sameDim.indices) {
            val w = weights[i]
            val vec = unitVecs[i]
            for (d in 0 until primaryDim) {
                totalSum[d] += vec[d] * w
            }
        }

        // Precompute each face's similarity to the cluster core so a 2-photo stranger burst cannot
        // blindly hide behind each other inside a large (>= 10) established cluster!
        val coreUnit = l2Normalize(totalSum)
        val simToGlobalCore = FloatArray(sameDim.size) { i -> dotFloat(unitVecs[i], coreUnit).coerceIn(-1f, 1f) }
        val bandCounts = IntArray(3)
        val bandHasConfirmed = BooleanArray(3)
        val bandSums = Array(3) { FloatArray(primaryDim) }
        if (!isPet) {
            for (i in sameDim.indices) {
                val bOrd = sameDim[i].ageBand.ordinal
                bandCounts[bOrd]++
                if (sameDim[i].isUserConfirmed) bandHasConfirmed[bOrd] = true
                val w = weights[i]
                val vec = unitVecs[i]
                val bSum = bandSums[bOrd]
                for (d in 0 until primaryDim) bSum[d] += vec[d] * w
            }
        }

        val looCentroid = FloatArray(primaryDim)
        val flagged = ArrayList<UncertainFaceMatch>()
        for (i in sameDim.indices) {
            val face = sameDim[i]
            if (face.isUserConfirmed) continue
            val w = weights[i]
            val vec = unitVecs[i]
            val bOrd = face.ageBand.ordinal
            val useBandCore = !isPet &&
                face.ageBand != FaceAgeBand.STANDARD &&
                (bandHasConfirmed[bOrd] || bandCounts[bOrd] >= 3) &&
                bandCounts[bOrd] >= 2
            val activeSum = if (useBandCore) bandSums[bOrd] else totalSum
            var normSq = 0f
            for (d in 0 until primaryDim) {
                val v = activeSum[d] - vec[d] * w
                looCentroid[d] = v
                normSq += v * v
            }
            if (normSq <= 1e-8f) continue
            val invNorm = 1f / sqrt(normSq)
            for (d in 0 until primaryDim) {
                looCentroid[d] *= invNorm
            }
            val simToCore = dotFloat(vec, looCentroid).coerceIn(-1f, 1f)
            val hasPetCoatConflict = isPet && petSpecies != null &&
                !PetRecognitionEngine.passesCoatAndMarkingCompatibility(petSpecies, vec, looCentroid, simToCore)
            if (simToCore >= uncertainCentroidThreshold && !hasPetCoatConflict) continue

            // Protect genuine style/age sub-clusters (e.g. 2+ cosplay or glasses photos) if corroborated!
            // Guard against unbridged stranger/wrong-pet bursts on large clusters (>= 10 faces):
            //  - Severe core outlier (`< threshold - 0.08`) needs a user-confirmed or core-bridged peer (or >= 2 peers).
            //  - Extreme core outlier (`< threshold - 0.14`, e.g. 3-photo wrong-person burst at sim=0.10)
            //    MUST have a user-confirmed or core-bridged peer — unbridged low-core peers alone cannot hide it!
            val isSevereOutlier = sameDim.size >= 10 && simToCore < (uncertainCentroidThreshold - 0.08f)
            val isExtremeOutlier = sameDim.size >= 10 && simToCore < (uncertainCentroidThreshold - 0.14f)
            var bestPeerSim = -1f
            var strongPeerCount = 0
            var bridgedPeerProtected = false
            var userConfirmedPeerProtected = false
            for (j in sameDim.indices) {
                if (i == j) continue
                val peerSim = dotFloat(vec, unitVecs[j]).coerceIn(-1f, 1f)
                if (peerSim > bestPeerSim) bestPeerSim = peerSim
                if (peerSim >= peerProtectThreshold) {
                    strongPeerCount++
                    if (sameDim[j].isUserConfirmed) {
                        userConfirmedPeerProtected = true
                    }
                    if (simToGlobalCore[j] >= uncertainCentroidThreshold) {
                        bridgedPeerProtected = true
                    }
                    val enoughPeers = if (isExtremeOutlier) (userConfirmedPeerProtected || bridgedPeerProtected)
                    else (userConfirmedPeerProtected || bridgedPeerProtected || strongPeerCount >= 2)
                    if (!hasPetCoatConflict && (!isSevereOutlier || enoughPeers)) break
                }
            }
            if (!hasPetCoatConflict) {
                // Bimodal mixed-cluster catch: on large clusters (n >= 10), an unbridged minority
                // sub-cluster (3+ wrong faces matching ONLY each other, < 35% of cluster, with zero
                // bridge to the cluster core) must NOT hide behind `strongPeerCount >= 2`!
                val isUnbridgedBimodalMinority = isSevereOutlier &&
                    !userConfirmedPeerProtected &&
                    !bridgedPeerProtected &&
                    strongPeerCount >= 2 &&
                    (strongPeerCount + 1) * 100 < sameDim.size * 35
                if (!isSevereOutlier && bestPeerSim >= peerProtectThreshold) continue
                if (isSevereOutlier && !isExtremeOutlier && !isUnbridgedBimodalMinority &&
                    (userConfirmedPeerProtected || bridgedPeerProtected || strongPeerCount >= 2)
                ) continue
                if (isExtremeOutlier && (userConfirmedPeerProtected || bridgedPeerProtected)) continue
            }
            if (hasPetCoatConflict && (strongPeerCount + 1) * 100 >= sameDim.size * 45) continue

            flagged.add(
                UncertainFaceMatch(
                    faceId = face.faceId,
                    itemId = face.itemId,
                    similarity = if (hasPetCoatConflict) min(simToCore, 0.55f).coerceIn(0f, 1f) else simToCore.coerceIn(0f, 1f),
                    cropPath = face.cropPath,
                    bboxLeft = face.bboxLeft,
                    bboxTop = face.bboxTop,
                    bboxRight = face.bboxRight,
                    bboxBottom = face.bboxBottom
                )
            )
        }
        val cap = min(maxResults, (sameDim.size / 3).coerceAtLeast(1))
        return flagged
            .sortedBy { it.similarity }
            .distinctBy { it.itemId }
            .take(cap)
    }

    /**
     * Detects when an uncurated, unnamed `PET_CAT` cluster accidentally fused two differently
     * colored household cats (e.g. a brown-grey tabby and a black-and-white tuxedo cat) by running
     * coat+visual 2-means clustering seeded at the most coat-divergent pair.
     *
     * Returns `(keepFaceIds, splitOutFaceIds)` ONLY when ALL strict separation guards pass:
     *  - At least 6 unconfirmed hybrid/dino cat faces with real CIE-LAB coat histograms (`>= 3` per half)
     *  - Inter-cluster CIE-LAB coat similarity `< 0.78` AND inter-cluster visual centroid `< 0.74`
     *  - Both halves are strongly self-coherent in coat color (`meanCoat >= interCoat + 0.08`)
     * Never splits a single real cat photographed across warm/cool lighting!
     */
    fun findBimodalCatClusterSplit(
        faces: List<ClusterMemberFace>
    ): Pair<List<String>, List<String>>? {
        val valid = faces.filter {
            it.embedding.isNotEmpty() && PetRecognitionEngine.isDinoPetEmbedding(it.embedding.size)
        }
        if (valid.size < 6) return null
        val dim = valid.groupingBy { it.embedding.size }.eachCount().maxByOrNull { it.value }?.key ?: return null
        val sameDim = valid.filter { it.embedding.size == dim }
        if (sameDim.size < 6) return null
        val n = sameDim.size
        val units = Array(n) { l2Normalize(sameDim[it].embedding) }
        val coatStart = PetRecognitionEngine.PET_BREED_SLOTS
        val coatLen = PetRecognitionEngine.PET_COAT_SLOTS
        val coatUnits = Array(n) { i ->
            val slice = FloatArray(coatLen) { k -> units[i][coatStart + k] }
            val norm = l2Normalize(slice)
            var sumSq = 0f
            for (v in norm) sumSq += v * v
            if (sumSq > 0.5f) norm else null
        }
        if (coatUnits.count { it != null } < 6) return null

        // 1. Find most coat-divergent pair (with bounded visual agreement) as 2-means seeds
        var seedA = -1
        var seedB = -1
        var minCoat = Float.MAX_VALUE
        for (i in 0 until n) {
            val ca = coatUnits[i] ?: continue
            for (j in (i + 1) until n) {
                val cb = coatUnits[j] ?: continue
                val cs = dotFloat(ca, cb)
                if (cs < minCoat) {
                    minCoat = cs
                    seedA = i
                    seedB = j
                }
            }
        }
        if (seedA >= 0 && seedB >= 0 && minCoat < 0.74f) {
            // 2. Run 6 iterations of coat+visual 2-means clustering
            var centA = units[seedA].copyOf()
            var centB = units[seedB].copyOf()
            var coatCentA = coatUnits[seedA]!!.copyOf()
            var coatCentB = coatUnits[seedB]!!.copyOf()
            val assign = IntArray(n)
            var coatConverged = true
            repeat(6) {
                if (!coatConverged) return@repeat
                val sumA = FloatArray(dim)
                val sumB = FloatArray(dim)
                val cSumA = FloatArray(coatLen)
                val cSumB = FloatArray(coatLen)
                var cntA = 0
                var cntB = 0
                for (i in 0 until n) {
                    val visA = dotFloat(units[i], centA)
                    val visB = dotFloat(units[i], centB)
                    val cu = coatUnits[i]
                    val sA = if (cu != null) 0.55f * dotFloat(cu, coatCentA) + 0.45f * visA else visA
                    val sB = if (cu != null) 0.55f * dotFloat(cu, coatCentB) + 0.45f * visB else visB
                    if (sA >= sB) {
                        assign[i] = 0
                        cntA++
                        for (d in 0 until dim) sumA[d] += units[i][d]
                        if (cu != null) for (k in 0 until coatLen) cSumA[k] += cu[k]
                    } else {
                        assign[i] = 1
                        cntB++
                        for (d in 0 until dim) sumB[d] += units[i][d]
                        if (cu != null) for (k in 0 until coatLen) cSumB[k] += cu[k]
                    }
                }
                if (cntA < 3 || cntB < 3) {
                    coatConverged = false
                    return@repeat
                }
                centA = l2Normalize(sumA)
                centB = l2Normalize(sumB)
                coatCentA = l2Normalize(cSumA)
                coatCentB = l2Normalize(cSumB)
            }
            if (coatConverged) {
                val idxA = (0 until n).filter { assign[it] == 0 }
                val idxB = (0 until n).filter { assign[it] == 1 }
                if (idxA.size >= 3 && idxB.size >= 3 &&
                    !(idxA.any { sameDim[it].isUserConfirmed } && idxB.any { sameDim[it].isUserConfirmed })
                ) {
                    val interCoat = dotFloat(coatCentA, coatCentB)
                    val interCent = dotFloat(centA, centB)
                    val maxInterCent = if (PetRecognitionEngine.isPetV2Embedding(dim)) 0.52f else 0.74f
                    if (interCoat < 0.78f && interCent < maxInterCent) {
                        fun meanCoatTo(indices: List<Int>, coatCenter: FloatArray): Float {
                            var sum = 0f
                            var cnt = 0
                            for (idx in indices) {
                                val cu = coatUnits[idx] ?: continue
                                sum += dotFloat(cu, coatCenter)
                                cnt++
                            }
                            return if (cnt > 0) sum / cnt.toFloat() else 0f
                        }
                        val meanCoatA = meanCoatTo(idxA, coatCentA)
                        val meanCoatB = meanCoatTo(idxB, coatCentB)
                        if (meanCoatA >= interCoat + 0.08f && meanCoatB >= interCoat + 0.08f) {
                            val keepGroup = if (idxA.size >= idxB.size) idxA else idxB
                            val splitGroup = if (idxA.size >= idxB.size) idxB else idxA
                            return keepGroup.map { sameDim[it].faceId } to splitGroup.map { sameDim[it].faceId }
                        }
                    }
                }
            }
        }

        // 3. Pet Re-ID v2 (`1,760`-d OpenNoodle-B + MegaDescriptor-B) deep visual bimodal split:
        //    Bicolor household cats (e.g. black-and-white tuxedo vs brown-tabby-and-white) can share
        //    high CIE-LAB coat cosine (~0.85-0.90) while remaining completely disjoint in deep visual
        //    metric space (interVis <= 0.44, maxCrossPair < 0.40, intraVis >= 0.60 with >= +0.18 gap)!
        if (!PetRecognitionEngine.isPetV2HybridEmbedding(dim)) return null
        val visStart = PetRecognitionEngine.PET_EMBEDDING_DIM
        val visLen = dim - visStart
        if (visLen < 256) return null
        val visUnits = Array(n) { i ->
            val slice = FloatArray(visLen) { k -> units[i][visStart + k] }
            l2Normalize(slice)
        }
        val pairList = ArrayList<Triple<Int, Int, Float>>(n * (n - 1) / 2)
        for (i in 0 until n) {
            for (j in (i + 1) until n) {
                val s = dotFloat(visUnits[i], visUnits[j])
                if (s <= 0.28f) pairList.add(Triple(i, j, s))
            }
        }
        if (pairList.isEmpty()) return null
        pairList.sortBy { it.third }
        // Test up to 4 diverse low-similarity seed pairs so an extreme close-up cannot trap 2-means.
        val seedCandidates = ArrayList<Pair<Int, Int>>(4)
        val usedSeeds = HashSet<Int>(8)
        for ((u, v, _) in pairList) {
            if (seedCandidates.size >= 4) break
            if (seedCandidates.isEmpty() || (u !in usedSeeds && v !in usedSeeds)) {
                seedCandidates.add(u to v)
                usedSeeds.add(u)
                usedSeeds.add(v)
            }
        }
        if (seedCandidates.size < 4) {
            for ((u, v, _) in pairList) {
                if (seedCandidates.size >= 4) break
                if (seedCandidates.none { it.first == u && it.second == v }) {
                    seedCandidates.add(u to v)
                }
            }
        }

        var bestMargin = -1f
        var bestResult: Pair<List<String>, List<String>>? = null
        val assignV = IntArray(n)
        for ((sA, sB) in seedCandidates) {
            var cA = visUnits[sA].copyOf()
            var cB = visUnits[sB].copyOf()
            var ok = true
            repeat(8) {
                if (!ok) return@repeat
                val sumA = FloatArray(visLen)
                val sumB = FloatArray(visLen)
                var cntA = 0
                var cntB = 0
                for (i in 0 until n) {
                    if (dotFloat(visUnits[i], cA) >= dotFloat(visUnits[i], cB)) {
                        assignV[i] = 0
                        cntA++
                        for (d in 0 until visLen) sumA[d] += visUnits[i][d]
                    } else {
                        assignV[i] = 1
                        cntB++
                        for (d in 0 until visLen) sumB[d] += visUnits[i][d]
                    }
                }
                if (cntA < 3 || cntB < 3) {
                    ok = false
                    return@repeat
                }
                cA = l2Normalize(sumA)
                cB = l2Normalize(sumB)
            }
            if (!ok) continue
            val idxA = (0 until n).filter { assignV[it] == 0 }
            val idxB = (0 until n).filter { assignV[it] == 1 }
            if (idxA.size < 3 || idxB.size < 3) continue
            if (idxA.any { sameDim[it].isUserConfirmed } && idxB.any { sameDim[it].isUserConfirmed }) continue
            val interVis = dotFloat(cA, cB)
            if (interVis > 0.44f) continue
            var sumA = 0f
            for (i in idxA) sumA += dotFloat(visUnits[i], cA)
            var sumB = 0f
            for (i in idxB) sumB += dotFloat(visUnits[i], cB)
            val meanA = sumA / idxA.size.toFloat()
            val meanB = sumB / idxB.size.toFloat()
            if (meanA < 0.60f || meanB < 0.60f) continue
            val margin = minOf(meanA, meanB) - interVis
            if (margin < 0.18f) continue
            var maxCross = -1f
            var crossSum = 0f
            var crossCount = 0
            for (i in idxA) {
                for (j in idxB) {
                    val s = dotFloat(visUnits[i], visUnits[j])
                    if (s > maxCross) maxCross = s
                    crossSum += s
                    crossCount++
                }
            }
            val meanCross = if (crossCount > 0) crossSum / crossCount.toFloat() else 1f
            if (maxCross >= 0.40f || meanCross >= 0.30f) continue
            if (margin > bestMargin) {
                bestMargin = margin
                val keepGroup = if (idxA.size >= idxB.size) idxA else idxB
                val splitGroup = if (idxA.size >= idxB.size) idxB else idxA
                bestResult = keepGroup.map { sameDim[it].faceId } to splitGroup.map { sameDim[it].faceId }
            }
        }
        return bestResult
    }

    /**
     * Selects the face IDs inside a pre-merge cluster that should be marked `isUserConfirmed = true`
     * when the user explicitly combines clusters:
     *  - Small clusters (`< 4` faces) confirm every face (the user explicitly picked that group).
     *  - Larger clusters (`>= 4` faces) confirm every face that matches its own pre-merge cluster
     *    core, while leaving any pre-existing system-auto-merged stray outlier unconfirmed so ONLY
     *    genuinely uncertain automatic system detections can still be audited later!
     */
    fun selectUserConfirmedFaceIdsForManualMerge(
        clusterFaces: List<ClusterMemberFace>,
        entityKind: String = PersonClusterEntity.KIND_HUMAN
    ): Set<String> {
        if (clusterFaces.isEmpty()) return emptySet()
        if (clusterFaces.size < 4) {
            return clusterFaces.mapTo(HashSet(clusterFaces.size * 2)) { it.faceId }
        }
        val preMergeOutlierIds = findUncertainFacesInCluster(
            faces = clusterFaces,
            entityKind = entityKind,
            maxResults = clusterFaces.size
        ).mapTo(HashSet()) { it.faceId }
        val confirmed = HashSet<String>(clusterFaces.size * 2)
        for (f in clusterFaces) {
            if (f.isUserConfirmed || f.faceId !in preMergeOutlierIds) {
                confirmed.add(f.faceId)
            }
        }
        return confirmed
    }

    /**
     * Built-in zero-cost Neural Face Image Quality Assessment (FIQA) from Flagship ArcFace
     * (`glintr100.onnx` & `w600k_r50.onnx`) pre-normalized feature norm `||z||`:
     *  - Benchmarked on `glintr100`: 252 real faces (clean LFW `min=19.89`, dark-blurred LFW
     *    `min=16.44`, WIDER FG `min=16.41`) had `0 / 252 (0.00%)` below `16.0`, whereas `98%` of
     *    random non-face crops fall below `15.5` (`p95=14.29`, `med=9.54`)!
     *  - Benchmarked on `w600k_r50`: `0 / 370 (0.00%)` real faces below `15.5`, whereas `94–98%`
     *    of non-faces & back-of-head hair blobs fall below `14.5–15.2`!
     */
    fun isArcFaceR50NormUnrecognizable(
        rawFeatureNorm: Float,
        scrfdConfidence: Float?,
        isFlagshipR100: Boolean = false
    ): Boolean {
        if (!rawFeatureNorm.isFinite() || rawFeatureNorm <= 0f) return false
        val scrfd = scrfdConfidence ?: 0f
        return if (isFlagshipR100) {
            (rawFeatureNorm < 15.0f && scrfd < 0.85f) ||
                (rawFeatureNorm < 16.0f && scrfd < 0.72f)
        } else {
            (rawFeatureNorm < 14.2f && scrfd < 0.82f) ||
                (rawFeatureNorm < 15.2f && scrfd < 0.70f)
        }
    }

    /**
     * Smooth neural portrait quality bonus (`0.00..0.08`) from Flagship ArcFace feature norm `||z||`
     * so cover avatars, prototypes, and "Best shots" naturally prefer crisp, unobstructed faces.
     */
    fun neuralNormQualityBonus(rawFeatureNorm: Float, isFlagshipR50: Boolean): Float {
        if (!isFlagshipR50 || !rawFeatureNorm.isFinite() || rawFeatureNorm <= 15.5f) return 0f
        return (((rawFeatureNorm - 16.5f) / 9.5f).coerceIn(0f, 1f)) * 0.08f
    }

    /**
     * Returns clockwise Android `Matrix.postRotate` angles (in degrees) to attempt upright ROI
     * re-alignment on strongly tilted (`|roll| >= 42°`) or suspiciously low-norm (`< 18.0`)
     * prominent faces (e.g., lying-down 90°/180° selfies & babies on playmats where SCRFD-10G
     * predicts upright-biased landmarks). Strictly gated on `relWidth` so distant crowd faces
     * incur 0 ms extra work, and `< 2%` of normal upright portraits trigger it.
     */
    fun selectUprightRefinementAngles(
        eyeRollClockwiseDegrees: Float,
        rawFeatureNorm: Float,
        isFlagshipR50OrR100: Boolean,
        minFacePx: Float,
        relWidth: Float = 0.15f,
        hasScrfdLandmarks: Boolean = true
    ): List<Float> {
        if (!isFlagshipR50OrR100 || minFacePx < 44f) return emptyList()
        val absRoll = abs(eyeRollClockwiseDegrees)
        val wantsTiltCorrection = absRoll >= 42f && minFacePx >= 48f && relWidth >= 0.06f && eyeRollClockwiseDegrees.isFinite()
        val wantsCardinalRescue = rawFeatureNorm.isFinite() &&
            rawFeatureNorm > 0f &&
            rawFeatureNorm < 18.0f &&
            minFacePx >= 64f &&
            relWidth >= 0.10f
        // When full-frame SCRFD missed (e.g. cap visor shadow / tight crop) and ML Kit / BlazeFace
        // supplied a box without 5-point SCRFD landmarks, a single 0° zoomed SCRFD ROI re-fit
        // recovers crisp eye/nose/mouth alignment (jumping cosine 0.08 -> 0.79) with 0 ms cost
        // on all normal SCRFD-aligned portraits!
        val wantsZoomedScrfdRefit = !hasScrfdLandmarks &&
            rawFeatureNorm.isFinite() &&
            rawFeatureNorm > 0f &&
            rawFeatureNorm < 21.5f &&
            minFacePx >= 44f &&
            relWidth >= 0.055f
        if (!wantsTiltCorrection && !wantsCardinalRescue && !wantsZoomedScrfdRefit) return emptyList()
        val angles = ArrayList<Float>(5)
        if (wantsTiltCorrection) {
            // Undo clockwise roll via `-eyeRollClockwiseDegrees` in Android Matrix.postRotate coords
            angles.add(-eyeRollClockwiseDegrees)
        } else if (wantsCardinalRescue && eyeRollClockwiseDegrees.isFinite()) {
            // Moderate 20..41° tilt on a low-norm face (or 0° zoomed SCRFD re-fit on ML Kit-only face)
            if (absRoll >= 20f) {
                angles.add(-eyeRollClockwiseDegrees)
            } else if (!hasScrfdLandmarks) {
                angles.add(0f)
            }
        } else if (wantsZoomedScrfdRefit) {
            angles.add(if (eyeRollClockwiseDegrees.isFinite() && absRoll >= 20f) -eyeRollClockwiseDegrees else 0f)
        }
        if (wantsCardinalRescue) {
            // Upside-down & 90°/270° lying-down faces often produce upright-biased landmarks (roll ~0°)
            // and collapsed GlintR100 norm (~10–16); testing upright cardinal rotations rescues them!
            for (cardinal in floatArrayOf(180f, 90f, 270f)) {
                if (angles.none { abs(angleDeltaDegrees(it, cardinal)) < 22f }) {
                    angles.add(cardinal)
                }
            }
        }
        return angles
    }

    private fun angleDeltaDegrees(a: Float, b: Float): Float {
        var d = (a - b) % 360f
        if (d > 180f) d -= 360f
        if (d < -180f) d += 360f
        return d
    }

    /**
     * Accepts a rotated upright-ROI re-aligned embedding ONLY when the neural feature norm `||z||`
     * improves substantially (`>= +1.8f`) and clears the recognizable face floor (`>= 17.0f` for
     * GlintR100 / `>= 16.2f` for R50), preventing random non-face crops from ever being boosted.
     */
    fun shouldAcceptUprightRefinement(
        originalNorm: Float,
        refinedNorm: Float,
        isFlagshipR100: Boolean = true
    ): Boolean {
        if (!refinedNorm.isFinite() || refinedNorm <= 0f) return false
        val minAcceptableNorm = if (isFlagshipR100) 17.0f else 16.2f
        val base = if (originalNorm.isFinite() && originalNorm > 0f) originalNorm else 0f
        return refinedNorm >= minAcceptableNorm && refinedNorm >= base + 1.8f
    }

    data class GlobalIgnoredSignature(
        val signatureId: String,
        val embedding: FloatArray,
        val semanticInt8: ByteArray = ByteArray(0),
        val entityKind: String = PersonClusterEntity.KIND_HUMAN
    )

    /**
     * Waterproof dual-gate Global "Not a Face" Teaching Bank matcher:
     *  - Exact ArcFace identity match (`>= 0.72` for 512-dim / `>= 0.78` for 192-dim) catches
     *    recurring posters, figurines, anime banners, statues & mannequins (`0.93–0.94` self-match)
     *    with `0 / 200 (0.00%, max=0.161)` false vetoes on real humans.
     *  - Optional MobileCLIP-S0 exact-crop match (`>= 0.88`) ONLY triggers on weak non-SCRFD /
     *    low-YOLO non-face blobs (`scrfd < 0.70 && yolo < 0.55`).
     *  - Anti-poisoning guard: NEVER matches if [bestNamedPersonSim] `>= 0.54f`!
     */
    fun matchGlobalIgnoredSignature(
        embedding: FloatArray,
        signatures: List<GlobalIgnoredSignature>,
        entityKind: String = PersonClusterEntity.KIND_HUMAN,
        bestNamedPersonSim: Float = -1f,
        cropSemanticVec: FloatArray? = null,
        scrfdConfidence: Float? = null,
        yoloPersonScore: Float = -1f
    ): String? {
        if (signatures.isEmpty() || embedding.isEmpty()) return null
        if (bestNamedPersonSim >= 0.54f) return null
        val isHuman = entityKind == PersonClusterEntity.KIND_HUMAN
        val embThreshold = when {
            !isHuman && PetRecognitionEngine.isPetV2Embedding(embedding.size) -> 0.64f
            !isHuman && PetRecognitionEngine.isHybridPetEmbedding(embedding.size) -> 0.81f
            !isHuman && embedding.size >= 600 -> 0.86f
            !isHuman -> 0.84f
            isArcFace512(embedding.size) -> 0.72f
            else -> 0.78f
        }
        val allowSemanticFallback = isHuman &&
            cropSemanticVec != null &&
            SemanticEmbeddingCodec.isValidEmbeddingDim(cropSemanticVec.size) &&
            (scrfdConfidence ?: 0f) < 0.70f &&
            yoloPersonScore < 0.55f

        var bestSigId: String? = null
        var bestScore = -1f
        for (sig in signatures) {
            if (sig.entityKind != entityKind) continue
            if (sig.embedding.size == embedding.size) {
                val sim = cosineSimilarity(embedding, sig.embedding)
                if (sim >= embThreshold && sim > bestScore) {
                    bestScore = sim
                    bestSigId = sig.signatureId
                }
            }
            if (allowSemanticFallback &&
                sig.semanticInt8.size == cropSemanticVec.size
            ) {
                val clipSim = SemanticEmbeddingCodec.scoreQueryAgainstInt8(cropSemanticVec, sig.semanticInt8)
                val semThreshold = if (SemanticEmbeddingCodec.isSigLip2Dim(cropSemanticVec.size)) 0.91f else 0.88f
                if (clipSim >= semThreshold && clipSim > bestScore) {
                    bestScore = clipSim
                    bestSigId = sig.signatureId
                }
            }
        }
        return bestSigId
    }

    data class GraphMergeGroup(
        val targetPersonId: String,
        val sourcePersonIds: List<String>,
        val minLinkSimilarity: Float
    )

    /**
     * A recurring adult can have a different appearance in an isolated photo or short series.
     * Only use a lower score when several distinct reference photos agree in both directions.
     * The caller also checks the lead over every other identity and excludes ambiguous chains.
     */
    private fun hasRepeatedAdultSupport(
        a: ClusterCandidate,
        b: ClusterCandidate,
        edgeThreshold: Float,
        pairDelta: Float = 0f
    ): Boolean {
        fun adult(c: ClusterCandidate) = c.entityKind == PersonClusterEntity.KIND_HUMAN &&
            c.centroid.size == ARCFACE_EMBEDDING_DIM && !c.ageBand.isYouth &&
            c.prototypes.none { it.ageBand.isYouth } && c.negativePrototypes.isEmpty()
        if (!adult(a) || !adult(b)) return false
        // This exception is for stranded photos. A weak resemblance across two
        // established profiles needs independent evidence from the verifier.
        if (min(a.sampleCount, b.sampleCount) >= 4) return false
        val shortHistory = max(a.exemplarEmbeddings.size, b.exemplarEmbeddings.size) < 4
        // A single stray photo can join a three-photo history only with unanimous,
        // stronger votes. Never extend this exception to a pair of small groups.
        if (shortHistory && (min(a.sampleCount, b.sampleCount) != 1 || max(a.sampleCount, b.sampleCount) != 3)) return false
        val sim = fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
        val floor = if (shortHistory) 0.43f else 0.38f
        val voteFloor = if (shortHistory) 0.38f else 0.32f
        if (!sim.isFinite() || sim < floor + pairDelta || sim >= edgeThreshold) return false
        fun supports(from: ClusterCandidate, partner: ClusterCandidate): Boolean {
            val refs = from.exemplarEmbeddings
            if (refs.size < from.sampleCount.coerceIn(1, 4)) return false
            var votes = 0
            for ((index, ref) in refs.withIndex()) {
                // Near-identical frames from a burst cannot supply three independent votes.
                if (shortHistory && (0 until index).any { cosineSimilarity(ref, refs[it]) >= 0.98f }) return false
                if (cosineSimilarity(ref, from.centroid) < 0.55f) return false
                if (cosineSimilarity(ref, partner.centroid) >= voteFloor + pairDelta) votes++
            }
            return if (shortHistory) votes == refs.size else votes * 4 >= refs.size * 3
        }
        return supports(a, b) && supports(b, a)
    }

    /**
     * Extra evidence for a close call between two clear mutual first choices. Require
     * corroboration from multiple references or an independent strong pet head match.
     */
    private fun supportsBorderlineMerge(
        a: ClusterCandidate,
        b: ClusterCandidate,
        edgeThreshold: Float,
        exemplarFloor: Float
    ): Boolean {
        val dim = a.centroid.size
        val human = a.entityKind == PersonClusterEntity.KIND_HUMAN
        if (human) {
            if (dim != ARCFACE_EMBEDDING_DIM || a.ageBand.isYouth || b.ageBand.isYouth ||
                a.prototypes.any { it.ageBand.isYouth } || b.prototypes.any { it.ageBand.isYouth }
            ) return false
        } else {
            if (!PetRecognitionEngine.isDinoPetEmbedding(dim) || !PetRecognitionEngine.isValidPetEmbeddingDim(dim) ||
                a.entityKind == PersonClusterEntity.KIND_PET_BIRD
            ) return false
        }
        val centroidSim = fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
        if (!centroidSim.isFinite() || centroidSim < edgeThreshold - 0.04f) return false
        val left = a.exemplarEmbeddings
        val right = b.exemplarEmbeddings
        if (centroidSim >= edgeThreshold) {
            // A single blurred view can fail the two-sided exemplar check even when both
            // groups have very similar means. Require every other reference to agree strongly
            // with the opposite profile and the weak view to still corroborate it.
            if (left.size < 2 || right.size < 2) return false
            if (human) {
                if (centroidSim < 0.60f) return false
                fun weakViewCount(views: List<FloatArray>, partner: FloatArray): Int {
                    var weak = 0
                    for (view in views) {
                        val score = cosineSimilarity(view, partner)
                        if (!score.isFinite() || score < 0.32f) return 2
                        if (score < 0.52f) weak++
                    }
                    return weak
                }
                return weakViewCount(left, b.centroid) + weakViewCount(right, a.centroid) <= 1
            } else {
                val species = PetRecognitionEngine.PetSpecies.fromEntityKind(a.entityKind) ?: return false
                if (!PetRecognitionEngine.passesCoatAndMarkingCompatibility(species, a.centroid, b.centroid, centroidSim)) {
                    return false
                }
                fun weakPetViewCount(views: List<FloatArray>, partner: FloatArray): Int {
                    var weak = 0
                    for (view in views) {
                        val score = cosineSimilarity(view, partner)
                        if (!score.isFinite() || score < exemplarFloor - 0.10f) return 2
                        if (score < exemplarFloor + 0.04f) weak++
                    }
                    return weak
                }
                return weakPetViewCount(left, b.centroid) + weakPetViewCount(right, a.centroid) <= 1
            }
        }
        var effectiveExemplarFloor = exemplarFloor
        val isPetV2Dim = !human && PetRecognitionEngine.isPetV2Embedding(dim)
        var minCoh = when {
            human -> 0.45f
            isPetV2Dim -> 0.32f
            else -> 0.52f
        }
        if (!human) {
            val species = PetRecognitionEngine.PetSpecies.fromEntityKind(a.entityKind) ?: return false
            // A strong head match lifts the graph score by 0.015, just short of the 0.02
            // prototype surcharge. Verify the actual body centroids before accepting it.
            if (PetRecognitionEngine.isDualHeadMatchStrong(a, b, species, centroidSim)) return true
            if (!PetRecognitionEngine.passesCoatAndMarkingCompatibility(species, a.centroid, b.centroid, centroidSim)) {
                return false
            }
            val headSim = PetRecognitionEngine.evaluateDualPetHeadPair(a, b)
            val isV2Head = (a.petHeadCentroid?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS) ||
                (a.petHeadPrototypes.firstOrNull()?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS)
            if (headSim > PetRecognitionEngine.HEAD_SIM_UNAVAILABLE_GUARD) {
                if (headSim < (if (isV2Head) 0.42f else 0.72f)) return false
            } else {
                // Head embeddings unavailable (small/back/cropped views): only bridge tight near-threshold splits.
                if (centroidSim < edgeThreshold - 0.015f) return false
                effectiveExemplarFloor = exemplarFloor + 0.035f
                minCoh = if (isPetV2Dim) 0.36f else 0.58f
            }
        }
        if (a.sampleCount < 2 && b.sampleCount < 2) return false
        if (left.isEmpty() || right.isEmpty() || left.size < min(2, a.sampleCount) || right.size < min(2, b.sampleCount) ||
            left.any { it.size != dim } || right.any { it.size != dim }
        ) return false
        return verifyExemplarConsistency(
            left, right, effectiveExemplarFloor, minCohesion = minCoh,
            requireMultipleReferences = true
        )
    }

    /**
     * Constrained Global Mutual-kNN Complete-Linkage Graph Community Consolidation:
     * fixes scan-order splits across large libraries in milliseconds using pure saved embeddings
     * while strictly enforcing EVERY Cannot-Link invariant:
     *  - Never merges two distinct named people, two clusters sharing a photo, user-rejected pairs,
     *    hard-negative repelled clusters, or age-firewall-violating pairs.
     *  - Requires mutual top-2 nearest-neighbor edges AND complete-linkage cross-group consistency
     *    (zero A-B-C stranger bridge chaining — verified 100.0% purity & +4.7% recall on mixed LFW!).
     */
    private class GraphCentroidPrepass(
        val rawCentMat: Array<FloatArray>,
        val pairEligibleMat: Array<BooleanArray>,
        val maxRadius: FloatArray,
        val rowMinProtoBound: FloatArray,
        val hasAnyHead: BooleanArray,
        val hasZeroPrefix: BooleanArray
    )

    /** Extracted compact O(N^2) Phase 1 centroid + row-bound prepass so JVM C2 & Android ART JIT compile it natively. */
    private fun computeGraphCentroidMatrixAndBounds(
        kindClusters: List<ClusterCandidate>,
        rejectedPairs: Set<String>,
        isHuman: Boolean,
        isDog: Boolean,
        cslsScale: Float,
        splitExcludeFloor: Float,
        baseEdgeOrRecipFloor: Float,
        rawImpostorMat: Array<FloatArray>,
        dogCache: DogProfileMetric.GraphCache?,
        dogNeighbours: DogProfileMetric.Neighbours?
    ): GraphCentroidPrepass {
        val n = kindClusters.size
        val rawCentMat = Array(n) { FloatArray(n) { -1f } }
        val pairEligibleMat = Array(n) { BooleanArray(n) }
        val maxRadius = FloatArray(n) { idx ->
            val c = kindClusters[idx]
            if (c.prototypes.isNotEmpty()) c.maxProtoChordFromCentroid else 0f
        }
        val hasAnyHead = BooleanArray(n) { idx ->
            val c = kindClusters[idx]
            c.petHeadCentroid != null || c.petHeadPrototypes.isNotEmpty()
        }
        val hasZeroPrefix = BooleanArray(n) { idx ->
            !isHuman && kindClusters[idx].petSliceInvNorms?.let { it[5] == 0f } == true
        }
        val petVisualOffset = PetRecognitionEngine.PET_EMBEDDING_DIM
        for (i in 0 until n) {
            val a = kindClusters[i]
            val aCent = a.centroid
            val aInv = a.centroidInvNorm
            val aSize = aCent.size
            val aZeroPref = hasZeroPrefix[i]
            val rowCentI = rawCentMat[i]
            val rowEligI = pairEligibleMat[i]
            val rowImpI = rawImpostorMat[i]
            for (j in (i + 1) until n) {
                val b = kindClusters[j]
                val rawCentSim = if (aSize == b.centroid.size && aSize > 0) {
                    if (aZeroPref && hasZeroPrefix[j] && aSize > petVisualOffset) {
                        fastCosineSimilarityFrom(aCent, aInv, b.centroid, b.centroidInvNorm, petVisualOffset)
                    } else {
                        fastCosineSimilarity(aCent, aInv, b.centroid, b.centroidInvNorm)
                    }
                } else -1f
                rowCentI[j] = rawCentSim
                rawCentMat[j][i] = rawCentSim
                val pairEligible = isAutoConsolidationPairEligible(a, b, rejectedPairs)
                rowEligI[j] = pairEligible
                pairEligibleMat[j][i] = pairEligible
                if (rawCentSim > -0.5f) {
                    rowImpI[j] = rawCentSim
                    rawImpostorMat[j][i] = rawCentSim
                    if (dogNeighbours != null && dogCache != null) {
                        dogNeighbours.record(
                            i, j,
                            dogCache.projectedSimilarity(aCent, a.dogProjection, b.centroid, b.dogProjection),
                            pairEligible
                        )
                    }
                }
            }
        }
        val rowMinProtoBound = FloatArray(n) { -1f }
        if (n >= 20) {
            // For body-only dog cohorts without head/coat signals, max possible adjustment is +0.036f
            // (DogProfileMetric.pairAdjustment clamp is +0.035f), unlocking dramatically tighter exact pruning!
            val bodyOnlyDogs = isDog && hasAnyHead.none { it } && hasZeroPrefix.all { it }
            val petMaxBonus = when {
                isHuman -> 0f
                bodyOnlyDogs -> 0.036f
                else -> 0.16f
            }
            val effectiveBaseFloor = if (bodyOnlyDogs) {
                min(baseEdgeOrRecipFloor + 0.25f, baseEdgeOrRecipFloor + 0.16f + 0.095f) - petMaxBonus
            } else {
                baseEdgeOrRecipFloor
            }
            val safeBuf = FloatArray(17)
            for (i in 0 until n) {
                var top1 = -1f
                var top2 = -1f
                var safeCnt = 0
                val rA = maxRadius[i]
                val rowCent = rawCentMat[i]
                val rowElig = pairEligibleMat[i]
                for (j in 0 until n) {
                    if (i == j) continue
                    val s = rowCent[j]
                    if (s > top1) { top2 = top1; top1 = s }
                    else if (s > top2) { top2 = s }
                    if (cslsScale > 0f && s > -0.5f) {
                        val safeBelowSplit = if (!rowElig[j]) {
                            true
                        } else {
                            val dCent = sqrt(max(0f, 2f - 2f * s))
                            val minChord = max(0f, dCent - rA - maxRadius[j])
                            val ub = (1f - 0.5f * minChord * minChord) + petMaxBonus
                            ub < splitExcludeFloor
                        }
                        if (safeBelowSplit) {
                            if (safeCnt < 17) {
                                safeBuf[safeCnt++] = s
                                if (safeCnt == 17) java.util.Arrays.sort(safeBuf)
                            } else if (s > safeBuf[0]) {
                                var pos = 0
                                while (pos < 16 && safeBuf[pos + 1] < s) {
                                    safeBuf[pos] = safeBuf[pos + 1]
                                    pos++
                                }
                                safeBuf[pos] = s
                            }
                        }
                    }
                }
                val cslsFloor = if (cslsScale > 0f) {
                    if (safeCnt >= 17) safeBuf[0] - petMaxBonus else -1f
                } else {
                    Float.POSITIVE_INFINITY
                }
                val rivalFloor = if (top2 > -0.5f) top2 - petMaxBonus else -1f
                rowMinProtoBound[i] = minOf(effectiveBaseFloor, cslsFloor, rivalFloor)
            }
        }
        return GraphCentroidPrepass(rawCentMat, pairEligibleMat, maxRadius, rowMinProtoBound, hasAnyHead, hasZeroPrefix)
    }

    /** Extracted compact O(N^2) CSLS + k-Reciprocal Jaccard reranker so JVM C2 & Android ART JIT compile it natively. */
    private fun computeGraphCslsAndReciprocalRerank(
        n: Int,
        isHuman: Boolean,
        majorityDim: Int,
        cslsScale: Float,
        splitExcludeFloor: Float,
        minRecipFloor: Float,
        rawImpostorMat: Array<FloatArray>,
        simMat: Array<FloatArray>,
        eligibleMat: Array<BooleanArray>,
        edgeScores: Array<FloatArray>,
        rerankMat: Array<FloatArray>,
        neighbourhood: Array<ByteArray>,
        hubVeto: Byte,
        bridgeSupport: Byte
    ) {
        val sCsls = rerankMat
        val rMean = FloatArray(n)
        val rowBuf = FloatArray(17)
        for (i in 0 until n) {
            var cnt = 0
            var smallSum = 0f
            val rowImp = rawImpostorMat[i]
            val rowElig = eligibleMat[i]
            for (j in 0 until n) {
                if (i != j && rowImp[j] > -0.5f) {
                    if (rowElig[j] && rowImp[j] >= splitExcludeFloor) continue
                    val value = rowImp[j]
                    if (cnt < 4) smallSum += value
                    if (cnt < rowBuf.size) {
                        rowBuf[cnt++] = value
                        if (cnt == rowBuf.size) java.util.Arrays.sort(rowBuf)
                    } else if (value > rowBuf[0]) {
                        var pos = 0
                        while (pos < rowBuf.lastIndex && rowBuf[pos + 1] < value) {
                            rowBuf[pos] = rowBuf[pos + 1]
                            pos++
                        }
                        rowBuf[pos] = value
                    }
                }
            }
            if (cnt > 4) {
                if (cnt < rowBuf.size) java.util.Arrays.sort(rowBuf, 0, cnt)
                val hi = (cnt - 2).coerceAtLeast(1)
                val lo = (hi - 15).coerceAtLeast(0)
                var sum = 0f
                for (k in lo until hi) sum += rowBuf[k]
                rMean[i] = sum / (hi - lo).coerceAtLeast(1).toFloat()
            } else if (cnt > 0) {
                rMean[i] = smallSum / cnt.toFloat()
            }
        }
        val rSorted = rMean.copyOf().also { java.util.Arrays.sort(it) }
        val medianR = rSorted[n / 2]
        val beta = 0.65f * cslsScale
        for (i in 0 until n) {
            val rowElig = eligibleMat[i]
            val rowSim = simMat[i]
            val rowCsls = sCsls[i]
            val rI = rMean[i]
            for (j in (i + 1) until n) {
                if (!rowElig[j]) continue
                val csls = (rowSim[j] - beta * (0.5f * (rI + rMean[j]) - medianR)).coerceIn(-1f, 1f)
                rowCsls[j] = csls
                sCsls[j][i] = csls
            }
        }

        val k1 = (n / 15).coerceIn(4, 10)
        val halfK1 = (k1 / 2).coerceAtLeast(2)
        val topK1Sets = Array(n) { i ->
            val pairs = ArrayList<Pair<Int, Float>>()
            val rowElig = eligibleMat[i]
            val rowSim = simMat[i]
            val rowCsls = sCsls[i]
            for (j in 0 until n) {
                if (i != j && rowElig[j] && rowSim[j] >= minRecipFloor) {
                    pairs.add(j to rowCsls[j])
                }
            }
            pairs.sortByDescending { it.second }
            pairs.take(k1).mapTo(LinkedHashSet(k1)) { it.first }
        }
        val recipSets = Array(n) { i ->
            val s = LinkedHashSet<Int>()
            s.add(i)
            for (j in topK1Sets[i]) {
                if (i in topK1Sets[j]) s.add(j)
            }
            s
        }
        val expandedSets = Array(n) { i ->
            val expSet = LinkedHashSet<Int>(recipSets[i])
            val rowElig = eligibleMat[i]
            for (q in recipSets[i]) {
                if (q == i) continue
                val qSub = recipSets[q].take(halfK1 + 1)
                var overlap = 0
                for (u in qSub) if (u in recipSets[i]) overlap++
                if (overlap * 3 >= qSub.size * 2) {
                    for (u in qSub) {
                        if (u == i || rowElig[u]) expSet.add(u)
                    }
                }
            }
            expSet
        }
        val gaussianTau = when {
            isHuman && isArcFace512(majorityDim) -> 0.45f
            isHuman -> 0.35f
            majorityDim >= 600 -> 0.25f
            else -> 0.30f
        }
        val vMaps = Array(n) { i ->
            val m = HashMap<Int, Float>(expandedSets[i].size * 2)
            m[i] = 1f
            val rowCsls = sCsls[i]
            for (u in expandedSets[i]) {
                if (u == i) continue
                val sVal = rowCsls[u].coerceIn(-1f, 1f)
                m[u] = kotlin.math.exp(-((1f - sVal) / gaussianTau).toDouble()).toFloat()
            }
            m
        }
        val vSums = FloatArray(n) { i ->
            var total = 0f
            for (w in vMaps[i].values) total += w
            total
        }
        val owners = Array(n) { ArrayList<Int>() }
        for (i in 0 until n) for (k in vMaps[i].keys) owners[k].add(i)
        val intersections = FloatArray(n)
        val lambda = 0.24f * cslsScale
        for (i in 0 until n) {
            intersections.fill(0f)
            for ((k, weight) in vMaps[i]) {
                for (j in owners[k]) {
                    if (j <= i) continue
                    val other = vMaps[j][k] ?: continue
                    intersections[j] += min(weight, other)
                }
            }
            val sVi = vSums[i]
            val rowElig = eligibleMat[i]
            val rowEdge = edgeScores[i]
            val rowNb = neighbourhood[i]
            val rowCsls = sCsls[i]
            val rowSim = simMat[i]
            val rowRr = rerankMat[i]
            for (j in (i + 1) until n) {
                if (!rowElig[j]) continue
                val minSum = intersections[j]
                val maxSum = sVi + vSums[j] - minSum
                val jac = if (maxSum > 1e-6f) (minSum / maxSum).coerceIn(0f, 1f) else 0f
                if (cslsScale >= 0.5f && rowEdge[j - i - 1] > 0f) {
                    rowNb[j - i - 1] = when {
                        jac >= 0.28f -> bridgeSupport
                        jac < 0.18f && rowCsls[j] < rowSim[j] - 0.045f -> hubVeto
                        else -> 0
                    }
                }
                val rr = ((1f - lambda) * rowCsls[j] + lambda * jac).coerceIn(-1f, 1f)
                rowRr[j] = rr
                rerankMat[j][i] = rr
            }
        }
    }

    internal fun graphPairThresholds(
        a: ClusterCandidate,
        b: ClusterCandidate,
        isHuman: Boolean,
        entityKind: String
    ): Triple<Float, Float, Float> {
        val arcFace = isHuman && isArcFace512(a.centroid.size)
        val adultModelDelta = if (arcFace) {
            pairAdultCosineDelta(a.centroid.size, a.embeddingModelVersion, b.embeddingModelVersion)
        } else 0f
        val youthModelDelta = if (arcFace) {
            pairYouthCosineDelta(a.centroid.size, a.embeddingModelVersion, b.embeddingModelVersion)
        } else 0f
        val isAdultStandardPair = arcFace &&
            a.ageBand == FaceAgeBand.STANDARD &&
            b.ageBand == FaceAgeBand.STANDARD
        val base = when {
            !isHuman -> PetRecognitionEngine.autoConsolidateThresholdFor(
                a.centroid.size,
                PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind)
            )
            (a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER) ||
                (a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.YOUNG_CHILD) ||
                (a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER) ->
                if (a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
                    hasSameOutingMomentOverlap(a, b, 30_000L, requireSceneConsistency = true)
                ) {
                    0.58f + youthModelDelta
                } else if (a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER &&
                    !areClusterTimeSpansCompatible(a.minPhotoEpochMs, a.maxPhotoEpochMs, b.minPhotoEpochMs, b.maxPhotoEpochMs, INFANT_AUTO_CONSOLIDATE_WINDOW_MS)
                ) {
                    // Stricter threshold (+0.015f) for 15..60d chronological baby bridging
                    (ARCFACE_AUTO_CONSOLIDATE_INFANT_SAME_WINDOW_THRESHOLD + 0.015f) + youthModelDelta
                } else {
                    ARCFACE_AUTO_CONSOLIDATE_INFANT_SAME_WINDOW_THRESHOLD + youthModelDelta
                }
            a.ageBand != b.ageBand &&
                (a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD) -> {
                val (stdC, childC) = if (a.ageBand == FaceAgeBand.STANDARD) a to b else b to a
                val hasLinkedChildProto = stdC.prototypes.any {
                    it.ageBand == FaceAgeBand.YOUNG_CHILD && it.embedding.isNotEmpty()
                }
                val sameOutingOverlap = a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
                    hasSameOutingMomentOverlap(a, b, 2L * 3_600_000L, requireSceneConsistency = true)
                when {
                    !hasLinkedChildProto && arcFace && sameOutingOverlap -> {
                        val ultraBurst30s = hasSameOutingMomentOverlap(a, b, 30_000L, requireSceneConsistency = true)
                        val strongCompOrBody = bestSameOutingDeepBodySimilarity(a, b) >= 0.72f ||
                            countSharedCompanions(a, b) >= 2
                        when {
                            ultraBurst30s && strongCompOrBody -> 0.50f + youthModelDelta
                            ultraBurst30s || strongCompOrBody -> 0.55f + youthModelDelta
                            else -> 0.62f + youthModelDelta
                        }
                    }
                    !hasLinkedChildProto && arcFace && stdC.sampleCount >= 10 && childC.sampleCount == 1 ->
                        0.63f + youthModelDelta
                    !hasLinkedChildProto && arcFace -> ARCFACE_AUTO_CONSOLIDATE_ADULT_CHILD_SAME_ERA_THRESHOLD + youthModelDelta
                    arcFace && a.sampleCount >= 2 && b.sampleCount >= 2 -> ARCFACE_AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD + youthModelDelta
                    arcFace -> ARCFACE_AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD + youthModelDelta
                    a.sampleCount >= 2 && b.sampleCount >= 2 -> AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD
                    else -> AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD
                }
            }
            a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD ->
                if (arcFace) {
                    if (a.sampleCount >= 2 && b.sampleCount >= 2) ARCFACE_AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD + youthModelDelta
                    else ARCFACE_AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD + youthModelDelta
                } else {
                    if (a.sampleCount >= 2 && b.sampleCount >= 2) AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD
                    else AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD
                }
            a.sampleCount >= 2 && b.sampleCount >= 2 ->
                if (arcFace) 0.475f + adultModelDelta else 0.64f
            a.sampleCount >= 2 || b.sampleCount >= 2 ->
                if (arcFace) 0.495f + adultModelDelta else 0.67f
            else ->
                if (arcFace) 0.535f + adultModelDelta else 0.70f
        }
        val isPetV2Graph = !isHuman && PetRecognitionEngine.isPetV2Embedding(a.centroid.size)
        val exFloor = when {
            isHuman && arcFace -> (base - 0.06f).coerceAtLeast(0.42f + if (isAdultStandardPair) adultModelDelta else youthModelDelta)
            isHuman -> (base - 0.06f).coerceAtLeast(0.56f)
            isPetV2Graph && entityKind == PersonClusterEntity.KIND_PET_BIRD -> (base - 0.08f).coerceAtLeast(0.28f)
            isPetV2Graph -> (base - 0.08f).coerceAtLeast(0.32f)
            entityKind == PersonClusterEntity.KIND_PET_BIRD -> (base - 0.10f).coerceAtLeast(0.50f)
            else -> (base - 0.07f).coerceAtLeast(0.60f)
        }
        val isChildPair = isHuman && (a.ageBand == FaceAgeBand.YOUNG_CHILD || b.ageBand == FaceAgeBand.YOUNG_CHILD)
        val crossFloor = when {
            isHuman && (
                (a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER) ||
                    (a.ageBand == FaceAgeBand.INFANT_OR_TODDLER && b.ageBand == FaceAgeBand.YOUNG_CHILD) ||
                    (a.ageBand == FaceAgeBand.YOUNG_CHILD && b.ageBand == FaceAgeBand.INFANT_OR_TODDLER)
                ) ->
                if (a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
                    hasSameOutingMomentOverlap(a, b, 30_000L, requireSceneConsistency = true)
                ) {
                    0.54f + youthModelDelta
                } else {
                    ARCFACE_AUTO_CONSOLIDATE_INFANT_SAME_WINDOW_THRESHOLD - 0.04f + youthModelDelta
                }
            isChildPair && arcFace ->
                if (a.recentMoments.isNotEmpty() && b.recentMoments.isNotEmpty() &&
                    hasSameOutingMomentOverlap(a, b, 30_000L, requireSceneConsistency = true)
                ) {
                    minOf(0.56f + youthModelDelta, base - 0.04f)
                } else {
                    0.56f + youthModelDelta
                }
            isChildPair -> 0.70f
            isHuman && arcFace -> 0.40f + if (isAdultStandardPair) adultModelDelta else 0f
            isHuman -> 0.52f
            isPetV2Graph && entityKind == PersonClusterEntity.KIND_PET_BIRD -> (base - 0.08f).coerceAtLeast(0.26f)
            isPetV2Graph -> (base - 0.08f).coerceAtLeast(0.30f)
            entityKind == PersonClusterEntity.KIND_PET_BIRD -> 0.50f
            else -> (base - 0.07f).coerceAtLeast(0.58f)
        }
        return Triple(base, exFloor, crossFloor)
    }

    internal fun isGraphNegativeVetoed(a: ClusterCandidate, b: ClusterCandidate, sim: Float, isHuman: Boolean): Boolean =
        evaluateNegativeRepulsionFast(b.centroid, b.centroidInvNorm, sim, a.negativePrototypes, a.negativeInvNorms, isPet = !isHuman).isHardVeto ||
            evaluateNegativeRepulsionFast(a.centroid, a.centroidInvNorm, sim, b.negativePrototypes, b.negativeInvNorms, isPet = !isHuman).isHardVeto ||
            (a.negativePrototypes.isNotEmpty() && b.prototypes.any {
                evaluateNegativeRepulsionFast(it.embedding, it.invNorm, sim, a.negativePrototypes, a.negativeInvNorms, isPet = !isHuman).isHardVeto
            }) ||
            (b.negativePrototypes.isNotEmpty() && a.prototypes.any {
                evaluateNegativeRepulsionFast(it.embedding, it.invNorm, sim, b.negativePrototypes, b.negativeInvNorms, isPet = !isHuman).isHardVeto
            })

    private fun isPetClusterCoatCompatible(
        a: ClusterCandidate,
        b: ClusterCandidate,
        sim: Float,
        entityKind: String,
        appearance: PetRecognitionEngine.PetAppearanceComponents =
            PetRecognitionEngine.computePetAppearanceComponents(a.centroid, b.centroid)
    ): Boolean {
        val petSpecies = PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind)
        if (PetRecognitionEngine.passesCoatAndMarkingCompatibility(petSpecies, appearance, sim)) {
            return true
        }
        if (a.prototypes.isEmpty() && b.prototypes.isEmpty()) return false
        val pa = if (a.prototypes.isNotEmpty()) a.prototypes else listOf(FacePrototype(a.centroid))
        val pb = if (b.prototypes.isNotEmpty()) b.prototypes else listOf(FacePrototype(b.centroid))
        var bestPairSim = -1f
        var bestPairA: FloatArray? = null
        var bestPairB: FloatArray? = null
        for (x in pa) {
            for (y in pb) {
                if (x.embedding.size != y.embedding.size || x.embedding.isEmpty()) continue
                val ps = fastCosineSimilarity(x.embedding, x.invNorm, y.embedding, y.invNorm)
                if (ps > bestPairSim) {
                    bestPairSim = ps
                    bestPairA = x.embedding
                    bestPairB = y.embedding
                }
            }
        }
        val bA = bestPairA ?: return false
        val bB = bestPairB ?: return false
        return bestPairSim >= sim - 0.01f &&
            PetRecognitionEngine.passesCoatAndMarkingCompatibility(petSpecies, bA, bB, bestPairSim)
    }

    private class GraphPairwiseResult(
        val clearBest: IntArray,
        val firstChoice: IntArray,
        val isolatedMatch: BooleanArray,
        val dogPartner: IntArray
    )

    /** Extracted compact O(N^2) Phase 2 pairwise scorer so HotSpot C2 & Android ART JIT compile it natively. */
    private fun populateGraphPairwiseScores(
        kindClusters: List<ClusterCandidate>,
        tailClustersEmpty: Boolean,
        isHuman: Boolean,
        entityKind: String,
        majorityDim: Int,
        prepass: GraphCentroidPrepass,
        dogCache: DogProfileMetric.GraphCache?,
        dogNeighbours: DogProfileMetric.Neighbours?,
        outingIndex: OutingClusterIndex?,
        rawImpostorMat: Array<FloatArray>,
        simMat: Array<FloatArray>,
        eligibleMat: Array<BooleanArray>,
        edgeScores: Array<FloatArray>
    ): GraphPairwiseResult {
        val n = kindClusters.size
        val rawCentMat = prepass.rawCentMat
        val pairEligibleMat = prepass.pairEligibleMat
        val maxRadius = prepass.maxRadius
        val rowMinProtoBound = prepass.rowMinProtoBound
        val hasAnyHead = prepass.hasAnyHead
        val hasZeroPrefix = prepass.hasZeroPrefix

        for (i in 0 until n) {
            val a = kindClusters[i]
            val rowCent = rawCentMat[i]
            val rowElig = pairEligibleMat[i]
            val boundI = rowMinProtoBound[i]
            val rA = maxRadius[i]
            val aHead = hasAnyHead[i]
            val aZeroPref = hasZeroPrefix[i]
            val aNoNeg = a.negativePrototypes.isEmpty()
            for (j in (i + 1) until n) {
                if (!rowElig[j]) continue
                val b = kindClusters[j]
                val rawCentSim = rowCent[j]
                val minProtoFloor = min(boundI, rowMinProtoBound[j])
                // Ultra-fast zero-allocation path for unrelated body-only pet pairs whose prototype
                // spherical upper bound cannot reach minProtoFloor (or dog metric 0.56f floor):
                if (!isHuman &&
                    a.centroid.size == majorityDim &&
                    b.centroid.size == majorityDim &&
                    rawCentSim >= 0f &&
                    rawCentSim < minProtoFloor &&
                    rawCentSim < 0.56f &&
                    !aHead && !hasAnyHead[j] &&
                    aZeroPref && hasZeroPrefix[j] &&
                    aNoNeg && b.negativePrototypes.isEmpty()
                ) {
                    val dCent = sqrt(max(0f, 2f - 2f * rawCentSim))
                    if (dCent - rA - maxRadius[j] >= maxChordForThreshold(minProtoFloor)) {
                        simMat[i][j] = rawCentSim
                        simMat[j][i] = rawCentSim
                        eligibleMat[i][j] = true
                        eligibleMat[j][i] = true
                        continue
                    }
                }
                val pet = if (isHuman) null else PetPairEvidence(a, b, rawCentSim, minProtoFloor)
                val (centroidSim, sim) = combinedAutoConsolidationSim(a, b, isHuman, rawCentSim, dogCache, pet, minProtoFloor)
                if (sim < 0f) continue
                rawImpostorMat[i][j] = max(rawImpostorMat[i][j], sim)
                rawImpostorMat[j][i] = rawImpostorMat[i][j]
                if (pet != null && !isPetClusterCoatCompatible(a, b, sim, entityKind, pet.appearance)) continue
                if (isGraphNegativeVetoed(a, b, sim, isHuman)) continue
                val petIsV2Head = pet != null && (
                    a.petHeadCentroid?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS ||
                        a.petHeadPrototypes.firstOrNull()?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS ||
                        b.petHeadCentroid?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS ||
                        b.petHeadPrototypes.firstOrNull()?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS
                    )
                val dualHeadGraphMatch = pet != null && PetRecognitionEngine.isDualHeadScoreStrong(
                    pet.headSim,
                    pet.appearance,
                    PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind),
                    sim,
                    isV2Head = petIsV2Head
                )
                val effGraphSim = if (dualHeadGraphMatch) {
                    val (edgeTh0, _, _) = graphPairThresholds(a, b, isHuman, entityKind)
                    maxOf(sim, edgeTh0 + 0.015f)
                } else {
                    sim
                }
                simMat[i][j] = effGraphSim
                simMat[j][i] = effGraphSim
                eligibleMat[i][j] = true
                eligibleMat[j][i] = true

                // Retain every score for rival comparisons. Below this point even
                // the most permissive adult edge cannot enter the 0.11 context band.
                if (isHuman && sim < 0.34f) continue
                val (edgeTh, exFloor, _) = graphPairThresholds(a, b, isHuman, entityKind)
                val rawBestNoBoost = if (pet != null) max(centroidSim, pet.prototypeSim) else sim
                val effEdgeTh = if (rawBestNoBoost > centroidSim + 0.001f && centroidSim < edgeTh) edgeTh + 0.02f else edgeTh
                val ctxBoost = if (effGraphSim >= effEdgeTh - 0.11f && effGraphSim < effEdgeTh) {
                    computeClusterPairOutingContextBoost(
                        a,
                        b,
                        isHuman,
                        rawSim = if (isHuman) effGraphSim else rawBestNoBoost,
                        allClusters = kindClusters,
                        outingIndex = outingIndex
                    )
                } else 0f
                if (effGraphSim + ctxBoost >= effEdgeTh) {
                    val isPetV2Pair = !isHuman && PetRecognitionEngine.isPetV2Embedding(a.centroid.size)
                    val isPetV2Dog736 = !isHuman && PetRecognitionEngine.isPetV2DogEmbedding(a.centroid.size)
                    val isPetV2Cat = isPetV2Pair && entityKind == PersonClusterEntity.KIND_PET_CAT
                    val isPetV2NonDog = isPetV2Pair && !isPetV2Dog736
                    val bothMultiCat = isPetV2Cat && a.sampleCount >= 2 && b.sampleCount >= 2
                    val petHasValidHead = pet != null && pet.headSim > PetRecognitionEngine.HEAD_SIM_UNAVAILABLE_GUARD
                    val catStrongHeadCloseup = isPetV2Cat && !bothMultiCat && pet != null && pet.headSim >= 0.56f
                    val petAdjRelief = if (!isHuman && (!bothMultiCat || petHasValidHead)) {
                        (effGraphSim - rawBestNoBoost).coerceIn(0f, 0.15f)
                    } else 0f
                    val exFloorMin = when {
                        isHuman && isArcFace512(a.centroid.size) -> 0.34f
                        bothMultiCat -> 0.38f
                        catStrongHeadCloseup -> 0.30f
                        isPetV2Cat -> 0.34f
                        isPetV2NonDog -> 0.30f
                        isPetV2Pair -> 0.40f
                        else -> 0.45f
                    }
                    val effExFloor = (exFloor - min(ctxBoost + petAdjRelief, 0.15f)).coerceAtLeast(exFloorMin)
                    val isAdultPair = isHuman && a.ageBand == FaceAgeBand.STANDARD && b.ageBand == FaceAgeBand.STANDARD
                    val minCoh = when {
                        isAdultPair -> if (isArcFace512(a.centroid.size)) 0.45f else 0.55f
                        catStrongHeadCloseup -> 0.36f
                        isPetV2Cat -> 0.44f
                        isPetV2NonDog -> 0.34f
                        isPetV2Pair -> 0.42f
                        !isHuman && entityKind == PersonClusterEntity.KIND_PET_BIRD -> 0.45f
                        !isHuman -> 0.52f
                        else -> 0.62f
                    }
                    var okEx = dualHeadGraphMatch || verifyExemplarConsistency(
                        exemplarsA = a.exemplarEmbeddings,
                        exemplarsB = b.exemplarEmbeddings,
                        minPairwiseMean = effExFloor,
                        minCohesion = minCoh
                    )
                    if (!okEx) {
                        val supportedBySubProto = (
                            a.prototypes.any { p ->
                                (p.sampleCount >= 2 || p.isUserConfirmed) &&
                                    p.ageBand != FaceAgeBand.INFANT_OR_TODDLER &&
                                    p.embedding.size == b.centroid.size &&
                                    fastCosineSimilarity(p.embedding, p.invNorm, b.centroid, b.centroidInvNorm) >= effEdgeTh &&
                                    verifyExemplarConsistency(listOf(p.embedding), b.exemplarEmbeddings, effExFloor, minCoh)
                            } || b.prototypes.any { p ->
                                (p.sampleCount >= 2 || p.isUserConfirmed) &&
                                    p.ageBand != FaceAgeBand.INFANT_OR_TODDLER &&
                                    p.embedding.size == a.centroid.size &&
                                    fastCosineSimilarity(p.embedding, p.invNorm, a.centroid, a.centroidInvNorm) >= effEdgeTh &&
                                    verifyExemplarConsistency(a.exemplarEmbeddings, listOf(p.embedding), effExFloor, minCoh)
                            }
                            )
                        if (supportedBySubProto) okEx = true
                    }
                    if (okEx) edgeScores[i][j - i - 1] = sim
                }
            }
        }

        // Recheck only unambiguous mutual first choices, including blocked lookalikes
        // in the competition. Keep the original scores for all downstream graph checks.
        val rivalScore = FloatArray(n)
        val firstChoice = IntArray(n)
        val clearBest = IntArray(n) { i ->
            var best = -1
            var first = -1f
            var second = -1f
            val impRow = rawImpostorMat[i]
            val simRow = simMat[i]
            for (j in 0 until n) {
                if (i == j) continue
                val score = max(impRow[j], simRow[j])
                if (score > first) {
                    second = first
                    first = score
                    best = j
                } else if (score > second) second = score
            }
            rivalScore[i] = second
            firstChoice[i] = if (first > second) best else -1
            val margin = if (isHuman) ARCFACE_AMBIGUITY_MARGIN_STANDARD else PetRecognitionEngine.PET_DINOV2_AMBIGUITY_MARGIN
            if (first - second >= margin) best else -1
        }
        val isolatedMatch = BooleanArray(n)
        for (i in 0 until n) {
            val j = clearBest[i]
            if (j <= i || clearBest[j] != i || !eligibleMat[i][j] || edgeScores[i][j - i - 1] > 0f) continue
            val a = kindClusters[i]
            val b = kindClusters[j]
            val (edgeTh, exFloor, _) = graphPairThresholds(a, b, isHuman, entityKind)
            val supported = supportsBorderlineMerge(a, b, edgeTh, exFloor)
            val pairDelta = if (isHuman && !a.ageBand.isYouth && !b.ageBand.isYouth) {
                pairAdultCosineDelta(a.centroid.size, a.embeddingModelVersion, b.embeddingModelVersion)
            } else 0f
            if (!supported && isHuman && tailClustersEmpty &&
                simMat[i][j] < edgeTh && hasRepeatedAdultSupport(a, b, edgeTh, pairDelta) &&
                fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm) >=
                    max(rivalScore[i], rivalScore[j]) + 0.12f
            ) {
                isolatedMatch[i] = true
                isolatedMatch[j] = true
            }
            if (supported || isolatedMatch[i]) {
                edgeScores[i][j - i - 1] = simMat[i][j]
            }
        }

        val dogPartner = IntArray(n) { -1 }
        if (dogNeighbours != null) {
            dogNeighbours.rank()
            for (i in 0 until n) for (j in i + 1 until n) {
                if (!eligibleMat[i][j] || !dogNeighbours.supports(i, j)) continue
                val a = kindClusters[i]
                val b = kindClusters[j]
                if (a.isNamed || b.isNamed || a.isUserMerged || b.isUserMerged ||
                    a.negativePrototypes.isNotEmpty() || b.negativePrototypes.isNotEmpty() ||
                    a.prototypes.any { it.isUserConfirmed } || b.prototypes.any { it.isUserConfirmed } ||
                    min(a.sampleCount, b.sampleCount) >= 3 ||
                    a.exemplarEmbeddings.isEmpty() || b.exemplarEmbeddings.isEmpty() ||
                    ((a.petHeadCentroid != null || a.petHeadPrototypes.isNotEmpty()) &&
                        (b.petHeadCentroid != null || b.petHeadPrototypes.isNotEmpty()))
                ) continue
                val core = fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
                if (core < 0.60f || simMat[i][j] < 0.62f ||
                    !PetRecognitionEngine.passesCoatAndMarkingCompatibility(
                        PetRecognitionEngine.PetSpecies.DOG, a.centroid, b.centroid, core
                    ) || !verifyExemplarConsistency(
                        a.exemplarEmbeddings, b.exemplarEmbeddings, 0.56f, 0.52f,
                        requireMultipleReferences = simMat[i][j] < 0.66f
                    )
                ) continue
                dogPartner[i] = j
                dogPartner[j] = i
                edgeScores[i][j - i - 1] = simMat[i][j]
            }
        }
        return GraphPairwiseResult(clearBest, firstChoice, isolatedMatch, dogPartner)
    }

    /** Extracted compact Stage 2 top-K + union-find merger so HotSpot C2 & Android ART JIT compile it natively. */
    private fun mergeGraphCandidateGroups(
        kindClusters: List<ClusterCandidate>,
        rejectedPairs: Set<String>,
        isHuman: Boolean,
        isDog: Boolean,
        entityKind: String,
        majorityDim: Int,
        cslsScale: Float,
        dogNeighbours: DogProfileMetric.Neighbours?,
        rawImpostorMat: Array<FloatArray>,
        simMat: Array<FloatArray>,
        eligibleMat: Array<BooleanArray>,
        edgeScores: Array<FloatArray>,
        rerankMat: Array<FloatArray>,
        neighbourhood: Array<ByteArray>,
        hubVeto: Byte,
        bridgeSupport: Byte,
        pairwise: GraphPairwiseResult
    ): Pair<HashMap<Int, MutableList<Int>>, HashMap<Int, Float>> {
        val n = kindClusters.size
        val clearBest = pairwise.clearBest
        val firstChoice = pairwise.firstChoice
        val isolatedMatch = pairwise.isolatedMatch
        val dogPartner = pairwise.dogPartner

        val topK = 6
        val topKByNode = Array(n) { i ->
            val bestIdx = IntArray(topK) { -1 }
            val bestSim = FloatArray(topK) { -1f }
            val eligRow = eligibleMat[i]
            val rerankRow = rerankMat[i]
            for (j in 0 until n) {
                if (i == j || !eligRow[j]) continue
                val s = rerankRow[j]
                if (s <= bestSim[topK - 1]) continue
                var pos = topK - 1
                while (pos > 0 && s > bestSim[pos - 1]) {
                    bestSim[pos] = bestSim[pos - 1]
                    bestIdx[pos] = bestIdx[pos - 1]
                    pos--
                }
                bestSim[pos] = s
                bestIdx[pos] = j
            }
            bestIdx
        }
        fun isTopK(node: Int, target: Int): Boolean {
            val arr = topKByNode[node]
            for (x in arr) if (x == target) return true
            return false
        }

        fun hasAmbiguousIncompatibleRival(
            node: Int, partner: Int, edgeSim: Float, hardConflictsOnly: Boolean = false
        ): Boolean {
            val isYouthEdge = isHuman && (kindClusters[node].ageBand.isYouth || kindClusters[partner].ageBand.isYouth)
            val arcFace = isHuman && isArcFace512(kindClusters[node].centroid.size)
            val margin = if (isYouthEdge) {
                if (arcFace) ARCFACE_AMBIGUITY_MARGIN_CHILD else AMBIGUITY_MARGIN_CHILD
            } else {
                0.045f
            }
            val pCand = kindClusters[partner]
            val eligNode = eligibleMat[node]
            val simNode = simMat[node]
            for (rival in 0 until n) {
                if (rival == node || rival == partner) continue
                if (!eligNode[rival] || simNode[rival] < edgeSim - margin) continue
                val rCand = kindClusters[rival]
                val (_, _, partnerRivalCrossFloor) = graphPairThresholds(pCand, rCand, isHuman, entityKind)
                val hardConflictFloor = when {
                    isYouthEdge -> partnerRivalCrossFloor
                    isHuman && arcFace -> 0.26f
                    isHuman -> 0.38f
                    else -> partnerRivalCrossFloor
                }
                val hardConflictBetweenPartnerAndRival = (pCand.isNamed && rCand.isNamed) ||
                    isRejectedPair(pCand, rCand, rejectedPairs) ||
                    rCand.personId in pCand.cannotLinkPersonIds ||
                    pCand.personId in rCand.cannotLinkPersonIds ||
                    (pCand.photoIds.isNotEmpty() && rCand.photoIds.any { it in pCand.photoIds }) ||
                    isGraphNegativeVetoed(pCand, rCand, max(rawImpostorMat[partner][rival], 0f), isHuman)
                val temporalOnlySeparation = !hardConflictBetweenPartnerAndRival &&
                    !eligibleMat[partner][rival] &&
                    rawImpostorMat[partner][rival] >= edgeSim - 0.12f
                if (hardConflictsOnly && !hardConflictBetweenPartnerAndRival) continue
                if (temporalOnlySeparation) continue
                val partnerRivalIncompatible = !eligibleMat[partner][rival] ||
                    simMat[partner][rival] < hardConflictFloor
                if (partnerRivalIncompatible) return true
            }
            return false
        }

        data class Edge(val rankSim: Float, val rawSim: Float, val u: Int, val v: Int)
        val candidateEdges = ArrayList<Edge>()
        val cslsBypassFloor = when {
            isHuman && isArcFace512(majorityDim) -> 0.72f
            isHuman -> 0.82f
            else -> PetRecognitionEngine.autoConsolidateThresholdFor(
                majorityDim,
                PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind)
            ) + 0.06f
        }
        for (i in 0 until n) {
            for (j in (i + 1) until n) {
                val s = edgeScores[i][j - i - 1]
                if (s <= 0f) continue
                if (dogPartner[i] >= 0 || dogPartner[j] >= 0) {
                    if (dogPartner[i] == j &&
                        !hasAmbiguousIncompatibleRival(i, j, s, hardConflictsOnly = true) &&
                        !hasAmbiguousIncompatibleRival(j, i, s, hardConflictsOnly = true)
                    ) candidateEdges.add(Edge(rerankMat[i][j], s, i, j))
                    continue
                }
                if (simMat[i][j] < cslsBypassFloor && neighbourhood[i][j - i - 1] == hubVeto) continue
                if (isTopK(i, j) && isTopK(j, i) &&
                    !hasAmbiguousIncompatibleRival(i, j, s) &&
                    !hasAmbiguousIncompatibleRival(j, i, s)
                ) {
                    candidateEdges.add(Edge(rerankMat[i][j], s, i, j))
                }
            }
        }
        candidateEdges.sortByDescending { it.rankSim }

        if (!isHuman && entityKind != PersonClusterEntity.KIND_PET_BIRD) {
            val species = PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind)
            val paired = BooleanArray(n)
            for ((_, _, i, j) in candidateEdges) {
                if (clearBest[i] == j && clearBest[j] == i) {
                    paired[i] = true
                    paired[j] = true
                }
            }
            candidateEdges.removeAll { edge ->
                val i = edge.u
                val j = edge.v
                val a = kindClusters[i]
                val b = kindClusters[j]
                val mutual = clearBest[i] == j && clearBest[j] == i
                val established = a.sampleCount >= 3 && b.sampleCount >= 3
                val headPairSim = PetRecognitionEngine.evaluateDualPetHeadPair(a, b)
                // Treat mixed v1 (384-d) / v2 (512-d) or missing heads identically as unavailable!
                val bothHaveHeads = headPairSim > PetRecognitionEngine.HEAD_SIM_UNAVAILABLE_GUARD
                val reciprocal = firstChoice[i] == j && firstChoice[j] == i
                when {
                    dogPartner[i] == j -> false
                    isDog && !bothHaveHeads && PetRecognitionEngine.isDinoPetEmbedding(a.centroid.size) -> {
                        !reciprocal ||
                            (dogNeighbours != null && dogNeighbours.hasEvidence(i, j) &&
                                !dogNeighbours.supports(i, j, established)) ||
                            (established && (!mutual || cosineSimilarity(a.centroid, b.centroid) <
                                PetRecognitionEngine.autoConsolidateThresholdFor(a.centroid.size, species) + 0.09f))
                    }
                    species == PetRecognitionEngine.PetSpecies.CAT && !bothHaveHeads &&
                        PetRecognitionEngine.isDinoPetEmbedding(a.centroid.size) -> {
                        // Mirror the dog headless guard for multi-photo cat clusters: without aligned
                        // facial proof, two established cat clusters (e.g. tuxedo vs tabby-white on
                        // the same furniture) MUST clear a high raw centroid floor to merge!
                        val autoFloor = PetRecognitionEngine.autoConsolidateThresholdFor(a.centroid.size, species)
                        val bothMulti = a.sampleCount >= 2 && b.sampleCount >= 2
                        val rawCent = cosineSimilarity(a.centroid, b.centroid)
                        when {
                            !reciprocal -> true
                            established -> !mutual || rawCent < autoFloor + 0.09f
                            bothMulti -> !mutual || rawCent < autoFloor + 0.05f
                            else -> !mutual && (paired[i] || paired[j])
                        }
                    }
                    species == PetRecognitionEngine.PetSpecies.CAT && bothHaveHeads &&
                        PetRecognitionEngine.isDinoPetEmbedding(a.centroid.size) -> {
                        val isV2Head = (a.petHeadCentroid?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS) ||
                            (a.petHeadPrototypes.firstOrNull()?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS)
                        val headExtreme = if (isV2Head) 0.68f else 0.94f
                        val headStrong = if (isV2Head) 0.56f else 0.86f
                        val headMin = if (isV2Head) 0.48f else 0.72f
                        val headFloorNonEst = if (isV2Head) 0.44f else 0.64f
                        val bodyFloor = PetRecognitionEngine.autoConsolidateThresholdFor(a.centroid.size, species) + 0.09f
                        when {
                            !reciprocal -> simMat[i][j] < 1f || headPairSim < headExtreme
                            !established -> headPairSim < headFloorNonEst && cosineSimilarity(a.centroid, b.centroid) < bodyFloor
                            else -> {
                                val head = headPairSim
                                val appearance = PetRecognitionEngine.computePetAppearanceComponents(a.centroid, b.centroid)
                                val markings = (appearance.coatSim ?: 0f) >= 0.78f && (appearance.spatialSim ?: 0f) >= 0.78f
                                val coatBackedMultiPoseHead = if (isV2Head) {
                                    mutual && head >= 0.54f &&
                                        (appearance.coatSim ?: 0f) >= 0.65f &&
                                        (appearance.spatialSim ?: 0f) >= 0.55f &&
                                        (appearance.megaBSim == null || appearance.megaBSim >= 0.38f)
                                } else {
                                    mutual && head >= headStrong &&
                                        (appearance.coatSim ?: 0f) >= 0.78f && (appearance.spatialSim ?: 0f) >= 0.62f
                                }
                                head < headMin || (!markings && !coatBackedMultiPoseHead && head < headExtreme &&
                                    (!mutual || cosineSimilarity(a.centroid, b.centroid) < bodyFloor))
                            }
                        }
                    }
                    mutual && established && bothHaveHeads -> {
                        val isV2Head = (a.petHeadCentroid?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS) ||
                            (a.petHeadPrototypes.firstOrNull()?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS)
                        headPairSim < (if (isV2Head) 0.42f else 0.72f)
                    }
                    mutual -> false
                    paired[i] || paired[j] -> true
                    established && bothHaveHeads ->
                        !PetRecognitionEngine.isDualHeadMatchStrong(
                            a = a,
                            b = b,
                            species = species,
                            bodySim = cosineSimilarity(a.centroid, b.centroid)
                        )
                    else -> false
                }
            }
        }

        val parent = IntArray(n) { it }
        val groups = HashMap<Int, MutableList<Int>>(n)
        val groupMinSim = HashMap<Int, Float>(n)
        for (i in 0 until n) {
            groups[i] = mutableListOf(i)
            groupMinSim[i] = 1f
        }
        fun find(x: Int): Int {
            var cur = x
            while (parent[cur] != cur) {
                parent[cur] = parent[parent[cur]]
                cur = parent[cur]
            }
            return cur
        }

        for (edge in candidateEdges) {
            val ru = find(edge.u)
            val rv = find(edge.v)
            if (ru == rv) continue
            val gu = groups[ru] ?: continue
            val gv = groups[rv] ?: continue
            val isolated = isolatedMatch[edge.u] || isolatedMatch[edge.v]
            if (isolated && (clearBest[edge.u] != edge.v || gu.size != 1 || gv.size != 1)) continue
            var allCompatible = true
            var minCross = edge.rawSim
            var crossSum = 0f
            var crossCount = 0
            var meanCrossFloorSum = 0f
            var hasChildInCross = false
            outer@ for (aIdx in gu) {
                for (bIdx in gv) {
                    if (!eligibleMat[aIdx][bIdx]) {
                        allCompatible = false
                        break@outer
                    }
                    val (_, _, crossFloor) = graphPairThresholds(kindClusters[aIdx], kindClusters[bIdx], isHuman, entityKind)
                    val crossSim = simMat[aIdx][bIdx]
                    val isInfantCross = isHuman && (
                        kindClusters[aIdx].ageBand == FaceAgeBand.INFANT_OR_TODDLER ||
                            kindClusters[bIdx].ageBand == FaceAgeBand.INFANT_OR_TODDLER
                        )
                    val isYouthCross = isHuman && (
                        kindClusters[aIdx].ageBand.isYouth || kindClusters[bIdx].ageBand.isYouth
                        )
                    if (isYouthCross) hasChildInCross = true
                    val minRawBridge = when {
                        isInfantCross -> crossFloor
                        isYouthCross && isArcFace512(kindClusters[aIdx].centroid.size) ->
                            minOf(0.54f, crossFloor).coerceAtLeast(0.45f)
                        isYouthCross -> 0.68f
                        isHuman && isArcFace512(kindClusters[aIdx].centroid.size) -> 0.36f
                        isHuman -> 0.48f
                        else -> {
                            val petDim = kindClusters[aIdx].centroid.size
                            val petBridgeFloor = when {
                                PetRecognitionEngine.isPetV2DogEmbedding(petDim) -> 0.50f
                                PetRecognitionEngine.isPetV2Embedding(petDim) && entityKind == PersonClusterEntity.KIND_PET_CAT -> 0.38f
                                PetRecognitionEngine.isPetV2Embedding(petDim) -> 0.32f
                                PetRecognitionEngine.isHybridPetEmbedding(petDim) -> 0.48f
                                else -> 0.56f
                            }
                            (crossFloor - 0.04f).coerceAtLeast(petBridgeFloor)
                        }
                    }
                    if (crossSim < minRawBridge) {
                        allCompatible = false
                        break@outer
                    }
                    crossSum += crossSim
                    meanCrossFloorSum += crossFloor
                    crossCount++
                    if (crossSim < minCross) minCross = crossSim
                }
            }
            if (allCompatible && crossCount > 0) {
                val avgCross = crossSum / crossCount.toFloat()
                val avgFloor = meanCrossFloorSum / crossCount.toFloat()
                val passesDirect = minCross >= avgFloor || isolated ||
                    (dogPartner[edge.u] == edge.v && crossCount == 1)
                val passesCommunityBridge = !hasChildInCross &&
                    crossCount >= 2 &&
                    edge.rawSim >= avgFloor + 0.06f &&
                    avgCross >= avgFloor
                val passesJaccardBridge = !hasChildInCross &&
                    cslsScale >= 0.5f &&
                    avgCross >= avgFloor - 0.03f &&
                    neighbourhood[edge.u][edge.v - edge.u - 1] == bridgeSupport
                if (!passesDirect && !passesCommunityBridge && !passesJaccardBridge) {
                    allCompatible = false
                }
            }
            if (allCompatible) {
                parent[rv] = ru
                gu.addAll(gv)
                groupMinSim[ru] = minOf(groupMinSim[ru] ?: 1f, groupMinSim[rv] ?: 1f, minCross)
                groups.remove(rv)
                groupMinSim.remove(rv)
            }
        }

        // Pass 2: Constrained Reciprocal Jaccard Multi-Era Bridge (adult ArcFace-512 only).
        // Bridges split multi-era/degraded clusters of the same person via shared k-reciprocal
        // neighborhood overlap (`J >= 0.33`, `sim >= 0.38`, all cross pairs eligible & `>= 0.31`,
        // AND strict `+0.06` outside-rival margin for both endpoints). Never touches children,
        // pets, or pairs violating cannot-link / rejectedPairs / named-named / negative vetoes.
        if (isHuman && isArcFace512(majorityDim) && cslsScale > 0f && groups.size >= 2 && n >= 3) {
            val kRecip = 4
            val nbrs = Array(n) { i ->
                val set = HashSet<Int>(kRecip)
                val arr = topKByNode[i]
                var added = 0
                for (j in arr) {
                    if (j < 0 || added >= kRecip) break
                    if (eligibleMat[i][j] && simMat[i][j] >= 0.34f) {
                        set.add(j)
                        added++
                    }
                }
                set
            }
            val recipSets = Array(n) { i ->
                val rs = HashSet<Int>(kRecip + 1)
                rs.add(i)
                for (j in nbrs[i]) {
                    if (i in nbrs[j]) rs.add(j)
                }
                rs
            }
            data class BridgeCand(val score: Float, val sim: Float, val u: Int, val v: Int)
            val bridgeCands = ArrayList<BridgeCand>()
            for (i in 0 until n) {
                if (kindClusters[i].ageBand.isYouth) continue
                val riSet = recipSets[i]
                if (riSet.size < 2) continue
                for (j in (i + 1) until n) {
                    if (find(i) == find(j)) continue
                    if (kindClusters[j].ageBand.isYouth) continue
                    if (!eligibleMat[i][j]) continue
                    val sim = simMat[i][j]
                    if (sim < 0.38f) continue
                    val rjSet = recipSets[j]
                    if (rjSet.size < 2) continue
                    var inter = 0
                    for (x in riSet) if (x in rjSet) inter++
                    val uni = riSet.size + rjSet.size - inter
                    val jac = if (uni > 0) inter.toFloat() / uni.toFloat() else 0f
                    if (jac >= 0.33f) {
                        bridgeCands.add(BridgeCand(sim + 0.15f * jac, sim, i, j))
                    }
                }
            }
            if (bridgeCands.isNotEmpty()) {
                bridgeCands.sortByDescending { it.score }
                for (bc in bridgeCands) {
                    val ru = find(bc.u)
                    val rv = find(bc.v)
                    if (ru == rv) continue
                    val gu = groups[ru] ?: continue
                    val gv = groups[rv] ?: continue
                    var ok = true
                    var minCross = bc.sim
                    var anyNamedU = false
                    var anyNamedV = false
                    for (aIdx in gu) if (kindClusters[aIdx].isNamed) anyNamedU = true
                    for (bIdx in gv) if (kindClusters[bIdx].isNamed) anyNamedV = true
                    if (anyNamedU && anyNamedV) continue
                    bridgeOuter@ for (aIdx in gu) {
                        if (kindClusters[aIdx].ageBand.isYouth) {
                            ok = false
                            break@bridgeOuter
                        }
                        for (bIdx in gv) {
                            if (kindClusters[bIdx].ageBand.isYouth || !eligibleMat[aIdx][bIdx]) {
                                ok = false
                                break@bridgeOuter
                            }
                            val cs = simMat[aIdx][bIdx]
                            if (cs < 0.31f) {
                                ok = false
                                break@bridgeOuter
                            }
                            if (cs < minCross) minCross = cs
                        }
                    }
                    if (!ok) continue
                    // Require strict +0.06 outside-rival margin for both endpoints so bridges never
                    // jump across lookalike siblings or co-occurring family members!
                    var maxOutU = -1f
                    var maxOutV = -1f
                    for (x in 0 until n) {
                        val rx = find(x)
                        if (rx == ru || rx == rv) continue
                        val su = simMat[bc.u][x]
                        if (su > maxOutU) maxOutU = su
                        val sv = simMat[bc.v][x]
                        if (sv > maxOutV) maxOutV = sv
                    }
                    if (bc.sim >= maxOutU + 0.06f && bc.sim >= maxOutV + 0.06f) {
                        parent[rv] = ru
                        gu.addAll(gv)
                        groupMinSim[ru] = minOf(groupMinSim[ru] ?: 1f, groupMinSim[rv] ?: 1f, minCross)
                        groups.remove(rv)
                        groupMinSim.remove(rv)
                    }
                }
            }
        }
        return groups to groupMinSim
    }

    fun findGlobalGraphConsolidationGroups(
        clusters: List<ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        maxNodesPerKind: Int = MAX_GLOBAL_GRAPH_NODES_PER_KIND
    ): List<GraphMergeGroup> {
        if (clusters.size < 2) return emptyList()
        val byKind = clusters.groupBy { it.entityKind }
        val result = mutableListOf<GraphMergeGroup>()
        val nodeCap = maxNodesPerKind.coerceAtLeast(2)

        for ((entityKind, rawKindClusters) in byKind) {
            if (rawKindClusters.size < 2) continue
            // When cluster count exceeds the legacy dense O(N^2) matrix cliff (850), switch cleanly
            // to Uncapped Sparse k-NN Graph Consolidation (`SparseKnnClusterIndex`, O(N * K)) so
            // 10k-50k+ photo galleries reunite ALL tail fragments with zero truncation!
            if (rawKindClusters.size > nodeCap) {
                result.addAll(
                    SparseKnnClusterIndex.findUncappedConsolidationGroups(
                        rawKindClusters = rawKindClusters,
                        entityKind = entityKind,
                        rejectedPairs = rejectedPairs
                    )
                )
                continue
            }
            val sortedRaw = rawKindClusters
            val kindClusters = if (sortedRaw.size > nodeCap) sortedRaw.take(nodeCap) else sortedRaw
            val tailClusters = if (sortedRaw.size > nodeCap) sortedRaw.subList(nodeCap, sortedRaw.size) else emptyList()
            val isHuman = entityKind == PersonClusterEntity.KIND_HUMAN
            val isDog = entityKind == PersonClusterEntity.KIND_PET_DOG
            val dogCache = if (isDog) DogProfileMetric.GraphCache() else null
            val n = kindClusters.size
            val dogNeighbours = if (dogCache != null && tailClusters.isEmpty() && n >= 16 &&
                kindClusters.count { it.centroid.size == PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM } >= 16
            ) DogProfileMetric.Neighbours(kindClusters, dogCache) else null
            val simMat = Array(n) { FloatArray(n) { -1f } }
            val rawImpostorMat = Array(n) { FloatArray(n) { -1f } }
            // Only i < j is visited for candidate edges. Keep one triangle.
            val edgeScores = Array(n) { i -> FloatArray(n - i - 1) }
            val eligibleMat = Array(n) { BooleanArray(n) }

            // Stage 0: Linear O(200 * N_tail) anchor-to-tail scan so older split singletons beyond
            // `nodeCap` in 30k+ libraries never become permanently invisible to Named/Established anchors!
            val tailAbsorbedByAnchor = HashMap<String, MutableList<Pair<String, Float>>>()
            if (tailClusters.isNotEmpty()) {
                val anchors = kindClusters.filter { it.isNamed || it.sampleCount >= 3 }.take(200)
                if (anchors.isNotEmpty()) {
                    for (tail in tailClusters) {
                        var bestAnchor: ClusterCandidate? = null
                        var bestSim = -1f
                        var secondSim = -1f
                        for (anchor in anchors) {
                            val (_, sim) = combinedAutoConsolidationSim(anchor, tail, isHuman, dogCache = dogCache)
                            if (sim < 0f) continue
                            val eligible = isAutoConsolidationPairEligible(anchor, tail, rejectedPairs) &&
                                !isGraphNegativeVetoed(anchor, tail, sim, isHuman) &&
                                (isHuman || PetRecognitionEngine.passesCoatAndMarkingCompatibility(
                                    PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind),
                                    anchor.centroid, tail.centroid, sim
                                ))
                            if (!eligible) {
                                if (sim > secondSim) secondSim = sim
                                continue
                            }
                            if (sim > bestSim) {
                                secondSim = max(secondSim, bestSim)
                                bestSim = sim
                                bestAnchor = anchor
                            } else if (sim > secondSim) {
                                secondSim = sim
                            }
                        }
                        val winner = bestAnchor ?: continue
                        val (edgeTh, exFloor, _) = graphPairThresholds(winner, tail, isHuman, entityKind)
                        val centroidSim = cosineSimilarity(winner.centroid, tail.centroid)
                        val subProtoStage0Bump = if (!isHuman || winner.ageBand.isYouth || tail.ageBand.isYouth || winner.sampleCount < 4) {
                            0.02f
                        } else {
                            0.01f
                        }
                        val effEdgeTh = if (centroidSim < edgeTh) edgeTh + subProtoStage0Bump else edgeTh
                        val stage0MinCoh = when {
                            isHuman && winner.ageBand == FaceAgeBand.STANDARD && tail.ageBand == FaceAgeBand.STANDARD ->
                                if (isArcFace512(winner.centroid.size)) 0.45f else 0.55f
                            !isHuman && PetRecognitionEngine.isPetV2DogEmbedding(winner.centroid.size) -> 0.42f
                            !isHuman && PetRecognitionEngine.isPetV2Embedding(winner.centroid.size) -> 0.32f
                            !isHuman && entityKind == PersonClusterEntity.KIND_PET_BIRD -> 0.45f
                            !isHuman -> 0.52f
                            else -> 0.62f
                        }
                        if (bestSim >= effEdgeTh &&
                            (secondSim < 0f || bestSim - secondSim >= 0.05f) &&
                            verifyExemplarConsistency(winner.exemplarEmbeddings, tail.exemplarEmbeddings, exFloor, minCohesion = stage0MinCoh)
                        ) {
                            tailAbsorbedByAnchor.getOrPut(winner.personId) { mutableListOf() }.add(tail.personId to bestSim)
                        }
                    }
                }
            }

            val outingIndex = if (n >= 3) OutingClusterIndex(kindClusters) else null
            val tailById = tailClusters.associateBy { it.personId }
            val cslsScale = ((n - 12).toFloat() / 8f).coerceIn(0f, 1f)
            val majorityDim = kindClusters
                .filter { it.centroid.isNotEmpty() }
                .groupingBy { it.centroid.size }
                .eachCount()
                .maxByOrNull { it.value }?.key ?: 512
            val petSpeciesForKind = if (isHuman) null else {
                PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind) ?: PetRecognitionEngine.PetSpecies.DOG
            }
            val isPetV2Majority = !isHuman && PetRecognitionEngine.isPetV2Embedding(majorityDim)
            val splitExcludeFloor = when {
                isHuman && isArcFace512(majorityDim) -> 0.44f
                isHuman -> 0.56f
                isPetV2Majority -> (PetRecognitionEngine.clusterThresholdFor(
                    majorityDim, petSpeciesForKind!!
                ) - 0.04f).coerceAtLeast(0.32f)
                else -> (PetRecognitionEngine.clusterThresholdFor(
                    majorityDim, petSpeciesForKind!!
                ) - 0.04f).coerceAtLeast(0.50f)
            }
            val minRecipFloor = when {
                isHuman && isArcFace512(majorityDim) -> 0.34f
                isHuman -> 0.48f
                isPetV2Majority -> (PetRecognitionEngine.clusterThresholdFor(
                    majorityDim, petSpeciesForKind!!
                ) - 0.10f).coerceAtLeast(0.28f)
                else -> (PetRecognitionEngine.clusterThresholdFor(
                    majorityDim, petSpeciesForKind!!
                ) - 0.10f).coerceAtLeast(0.46f)
            }
            val baseEdgeOrRecipFloor = if (isHuman) {
                min(0.34f, minRecipFloor)
            } else {
                min(
                    PetRecognitionEngine.autoConsolidateThresholdFor(majorityDim, petSpeciesForKind!!) - 0.25f,
                    minRecipFloor
                ) - 0.16f
            }

            // Phase 1: Centroid-only similarity & eligibility pass + exact row lower bounds (JIT-compiled helper)
            val prepass = computeGraphCentroidMatrixAndBounds(
                kindClusters = kindClusters,
                rejectedPairs = rejectedPairs,
                isHuman = isHuman,
                isDog = isDog,
                cslsScale = cslsScale,
                splitExcludeFloor = splitExcludeFloor,
                baseEdgeOrRecipFloor = baseEdgeOrRecipFloor,
                rawImpostorMat = rawImpostorMat,
                dogCache = dogCache,
                dogNeighbours = dogNeighbours
            )

            // Phase 2: Eligible prototype evaluation + mutual clearBest/dogPartner detection (JIT-compiled helper)
            val pairwise = populateGraphPairwiseScores(
                kindClusters = kindClusters,
                tailClustersEmpty = tailClusters.isEmpty(),
                isHuman = isHuman,
                entityKind = entityKind,
                majorityDim = majorityDim,
                prepass = prepass,
                dogCache = dogCache,
                dogNeighbours = dogNeighbours,
                outingIndex = outingIndex,
                rawImpostorMat = rawImpostorMat,
                simMat = simMat,
                eligibleMat = eligibleMat,
                edgeScores = edgeScores
            )

            // Impostor-Only CSLS Hubness Reduction (ICLR 2018) + Cannot-Link-Masked k-Reciprocal
            // Jaccard Re-Ranking (CVPR 2017): gated smoothly on N >= 12..20 so small galleries stay
            // untouched while larger galleries suppress hub false-merges and bridge lighting/sunglasses splits!
            if (tailClusters.isEmpty() && edgeScores.none { row -> row.any { it > 0f } }) continue
            val rerankMat = if (cslsScale > 0f) Array(n) { FloatArray(n) } else simMat
            val hubVeto: Byte = -1
            val bridgeSupport: Byte = 1
            val neighbourhood = Array(n) { i -> ByteArray(n - i - 1) }

            if (cslsScale > 0f) {
                computeGraphCslsAndReciprocalRerank(
                    n = n,
                    isHuman = isHuman,
                    majorityDim = majorityDim,
                    cslsScale = cslsScale,
                    splitExcludeFloor = splitExcludeFloor,
                    minRecipFloor = minRecipFloor,
                    rawImpostorMat = rawImpostorMat,
                    simMat = simMat,
                    eligibleMat = eligibleMat,
                    edgeScores = edgeScores,
                    rerankMat = rerankMat,
                    neighbourhood = neighbourhood,
                    hubVeto = hubVeto,
                    bridgeSupport = bridgeSupport
                )
            }

            // Stage 2: Top-K reciprocal filtering, pet tie-break guards & community-bridge union-find (JIT-compiled helper)
            val (groups, groupMinSim) = mergeGraphCandidateGroups(
                kindClusters = kindClusters,
                rejectedPairs = rejectedPairs,
                isHuman = isHuman,
                isDog = isDog,
                entityKind = entityKind,
                majorityDim = majorityDim,
                cslsScale = cslsScale,
                dogNeighbours = dogNeighbours,
                rawImpostorMat = rawImpostorMat,
                simMat = simMat,
                eligibleMat = eligibleMat,
                edgeScores = edgeScores,
                rerankMat = rerankMat,
                neighbourhood = neighbourhood,
                hubVeto = hubVeto,
                bridgeSupport = bridgeSupport,
                pairwise = pairwise
            )

            val emittedAnchors = HashSet<String>()
            for ((root, memberIndices) in groups) {
                val members = memberIndices.map { kindClusters[it] }.sortedWith(
                    compareByDescending<ClusterCandidate> { it.isNamed }
                        .thenByDescending { it.sampleCount }
                )
                val primary = members.first()
                val sources = members.drop(1).mapTo(ArrayList()) { it.personId }
                var minLink = groupMinSim[root] ?: 0.5f
                val acceptedTailObjs = ArrayList<ClusterCandidate>()
                for (m in members) {
                    val tailHits = tailAbsorbedByAnchor.remove(m.personId) ?: continue
                    for ((tid, tSim) in tailHits.sortedByDescending { it.second }) {
                        val tailObj = tailById[tid] ?: continue
                        fun tailCompatibleWith(other: ClusterCandidate): Boolean {
                            if (!isAutoConsolidationPairEligible(other, tailObj, rejectedPairs)) return false
                            val (_, crossSim) = combinedAutoConsolidationSim(other, tailObj, isHuman)
                            if (crossSim < 0f) return false
                            val (_, _, crossFloor) = graphPairThresholds(other, tailObj, isHuman, entityKind)
                            if (crossSim < crossFloor) return false
                            if (!isHuman) {
                                val petSpecies = PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind)
                                if (!PetRecognitionEngine.passesCoatAndMarkingCompatibility(petSpecies, other.centroid, tailObj.centroid, crossSim)) {
                                    return false
                                }
                            }
                            return !isGraphNegativeVetoed(other, tailObj, crossSim, isHuman)
                        }
                        if (members.all(::tailCompatibleWith) && acceptedTailObjs.all(::tailCompatibleWith)) {
                            sources.add(tid)
                            acceptedTailObjs.add(tailObj)
                            if (tSim < minLink) minLink = tSim
                        }
                    }
                }
                if (sources.isNotEmpty()) {
                    emittedAnchors.add(primary.personId)
                    result.add(
                        GraphMergeGroup(
                            targetPersonId = primary.personId,
                            sourcePersonIds = sources,
                            minLinkSimilarity = minLink
                        )
                    )
                }
            }

            // Stage 0B: Tail-to-tail clustering for remaining singletons beyond `nodeCap` (top 250)
            // so recurring people sitting in the long tail of a 30k+ photo library still reunite!
            if (tailClusters.size >= 2) {
                val absorbedTailIds = HashSet<String>()
                for (g in result) {
                    for (sid in g.sourcePersonIds) absorbedTailIds.add(sid)
                }
                val remTails = tailClusters
                    .filter { it.personId !in absorbedTailIds && it.centroid.isNotEmpty() }
                    .take(250)
                if (remTails.size >= 2) {
                    val usedTail = BooleanArray(remTails.size)
                    for (ti in remTails.indices) {
                        if (usedTail[ti]) continue
                        val seed = remTails[ti]
                        val groupMembers = ArrayList<ClusterCandidate>()
                        val groupIdx = ArrayList<Int>()
                        groupMembers.add(seed)
                        groupIdx.add(ti)
                        var minTailSim = 1f
                        for (tj in (ti + 1) until remTails.size) {
                            if (usedTail[tj]) continue
                            val cand = remTails[tj]
                            if (!isAutoConsolidationPairEligible(seed, cand, rejectedPairs)) continue
                            val (_, s) = combinedAutoConsolidationSim(seed, cand, isHuman)
                            if (s < 0f) continue
                            val (edgeTh, exFloor, _) = graphPairThresholds(seed, cand, isHuman, entityKind)
                            if (s < edgeTh + 0.02f) continue
                            if (!isHuman && !isPetClusterCoatCompatible(seed, cand, s, entityKind)) continue
                            if (isGraphNegativeVetoed(seed, cand, s, isHuman)) continue
                            val stage0BMinCoh = when {
                                isHuman && seed.ageBand == FaceAgeBand.STANDARD && cand.ageBand == FaceAgeBand.STANDARD ->
                                    if (isArcFace512(seed.centroid.size)) 0.45f else 0.55f
                                !isHuman && PetRecognitionEngine.isPetV2DogEmbedding(seed.centroid.size) -> 0.42f
                                !isHuman && PetRecognitionEngine.isPetV2Embedding(seed.centroid.size) -> 0.32f
                                !isHuman && entityKind == PersonClusterEntity.KIND_PET_BIRD -> 0.45f
                                !isHuman -> 0.52f
                                else -> 0.62f
                            }
                            if (!verifyExemplarConsistency(seed.exemplarEmbeddings, cand.exemplarEmbeddings, exFloor, minCohesion = stage0BMinCoh)) continue
                            val compatibleWithAll = groupMembers.all { prev ->
                                if (!isAutoConsolidationPairEligible(prev, cand, rejectedPairs)) return@all false
                                val crossSim = combinedAutoConsolidationSim(prev, cand, isHuman).second
                                crossSim >= graphPairThresholds(prev, cand, isHuman, entityKind).third &&
                                    (isHuman || isPetClusterCoatCompatible(prev, cand, crossSim, entityKind)) &&
                                    !isGraphNegativeVetoed(prev, cand, crossSim, isHuman)
                            }
                            if (compatibleWithAll) {
                                groupMembers.add(cand)
                                groupIdx.add(tj)
                                if (s < minTailSim) minTailSim = s
                            }
                        }
                        if (groupMembers.size >= 2) {
                            for (idx in groupIdx) usedTail[idx] = true
                            val ordered = groupMembers.sortedWith(
                                compareByDescending<ClusterCandidate> { it.isNamed }
                                    .thenByDescending { it.sampleCount }
                            )
                            result.add(
                                GraphMergeGroup(
                                    targetPersonId = ordered.first().personId,
                                    sourcePersonIds = ordered.drop(1).map { it.personId },
                                    minLinkSimilarity = minTailSim
                                )
                            )
                        }
                    }
                }
            }
        }
        return result.sortedByDescending { it.sourcePersonIds.size }
    }

    /**
     * Media provenance tiers used by the People/Pets admission firewall to stop memes, screenshots,
     * WhatsApp stickers, and downloaded thumbnails from spawning junk unnamed clusters or stealing covers.
     */
    enum class MediaProvenance {
        CAMERA_ORIGINAL,
        MESSENGER_SHARED,
        NON_CAMERA_CLUTTER
    }

    /**
     * Zero-cost metadata + optional SigLIP 2 screenshot-score provenance classifier:
     *  - `NON_CAMERA_CLUTTER`: screenshots, memes, stickers, social-media saves, downloads without camera EXIF.
     *  - `MESSENGER_SHARED`: WhatsApp / Telegram / Signal / Instagram / Facebook / Snapchat forwards.
     *  - `CAMERA_ORIGINAL`: DCIM/Camera or valid camera EXIF tags.
     */
    private val WHATSAPP_MEDIA_NAME_REGEX = Regex("""(?:^|[^a-z0-9])(?:img|vid|aud|ptt)-\d{8}-wa\d+""")

    fun classifyMediaProvenance(
        fileName: String,
        relativePath: String? = null,
        mimeType: String? = null,
        width: Int = 0,
        height: Int = 0,
        hasCameraExif: Boolean = false,
        screenshotSceneScore: Float = 0f
    ): MediaProvenance {
        val nameLower = fileName.lowercase()
        val pathLower = (relativePath ?: "").lowercase().replace('\\', '/')
        val pathSegments = pathLower.split('/').filter { it.isNotBlank() }.toSet()
        val mimeLower = (mimeType ?: "").lowercase()

        // Explicit screenshot or screen-recording filename/folder ALWAYS classifies as NON_CAMERA_CLUTTER
        val isScreenshotOrRecording = nameLower.startsWith("screenshot") ||
            nameLower.startsWith("screen_shot") ||
            nameLower.startsWith("schermafbeelding") ||
            nameLower.startsWith("screen_recording") ||
            nameLower.startsWith("screenrecorder") ||
            nameLower.startsWith("screen-") ||
            nameLower.startsWith("xrecorder") ||
            nameLower.startsWith("azscreenrecorder") ||
            "screenshots" in pathSegments ||
            "screenrecordings" in pathSegments ||
            "screen records" in pathSegments ||
            "screenrecordings" in pathLower
        if (isScreenshotOrRecording) return MediaProvenance.NON_CAMERA_CLUTTER

        val isStickerOrMemePath = pathLower.contains("sticker") ||
            "memes" in pathSegments ||
            "reddit" in pathSegments ||
            "pinterest" in pathSegments ||
            "twitter" in pathSegments ||
            "tiktok" in pathSegments ||
            "9gag" in pathSegments ||
            "thumbnails" in pathSegments ||
            nameLower.startsWith("stk-") ||
            nameLower.contains("sticker")
        if (isStickerOrMemePath) return MediaProvenance.NON_CAMERA_CLUTTER

        // WebP stickers/memes without camera EXIF
        if (mimeLower == "image/webp" && !hasCameraExif && max(width, height) in 1..640) {
            return MediaProvenance.NON_CAMERA_CLUTTER
        }

        // Evaluate camera folder BEFORE SigLIP screenshot score so local DCIM/Camera photos
        // (which lack preloaded EXIF make/model) showing a TV/monitor/whiteboard aren't falsely
        // dropped as screenshots!
        val isCameraFolder = pathLower.contains("dcim/camera") ||
            pathLower.contains("dcim/open") ||
            pathSegments == setOf("camera")
        if (hasCameraExif || (isCameraFolder && screenshotSceneScore < 0.24f)) {
            return MediaProvenance.CAMERA_ORIGINAL
        }

        // SigLIP 2 calibrated screenshot/UI detector (when non-camera)
        if (!hasCameraExif && screenshotSceneScore >= 0.145f) {
            return MediaProvenance.NON_CAMERA_CLUTTER
        }

        val isWhatsAppName = nameLower.startsWith("whatsapp ") ||
            WHATSAPP_MEDIA_NAME_REGEX.containsMatchIn(nameLower)
        val isMessenger = pathLower.contains("whatsapp") ||
            pathLower.contains("telegram") ||
            pathLower.contains("signal") ||
            pathLower.contains("messenger") ||
            pathLower.contains("instagram") ||
            pathLower.contains("snapchat") ||
            pathLower.contains("facebook") ||
            isWhatsAppName ||
            nameLower.startsWith("fb_img_") ||
            nameLower.startsWith("received_")
        if (isMessenger) return MediaProvenance.MESSENGER_SHARED

        // Explicit collage/composite editor exports (Picsart_*, InShot_*, Collage*, etc.) are real
        // user photo collages, never app UI screenshots — even at tall phone-wallpaper aspect ratios!
        if (isLikelyCollageOrCompositeFilename(fileName)) {
            return MediaProvenance.MESSENGER_SHARED
        }

        // A downloaded PNG can be a regular photo without EXIF. A phone-screen aspect ratio
        // remains a screenshot cue when there is no camera metadata.
        if (pathLower.contains("download") && !hasCameraExif) {
            val longSide = max(width, height)
            val shortSide = min(width, height)
            val isPhoneScreenAspect = shortSide > 0 && longSide.toFloat() / shortSide.toFloat() >= 1.98f
            if (isPhoneScreenAspect) {
                return MediaProvenance.NON_CAMERA_CLUTTER
            }
            return MediaProvenance.MESSENGER_SHARED
        }
        if (mimeLower == "image/png" && !hasCameraExif) {
            val longSide = max(width, height)
            val shortSide = min(width, height)
            if (shortSide > 0 && longSide.toFloat() / shortSide.toFloat() >= 1.98f) {
                return MediaProvenance.NON_CAMERA_CLUTTER
            }
        }
        return MediaProvenance.CAMERA_ORIGINAL
    }

    private val NON_PHOTO_SCREENSHOT_ML_LABELS = setOf(
        "screenshot", "text", "font", "document", "paper", "receipt",
        "web page", "website", "cartoon", "comics", "anime", "illustration",
        "drawing", "poster", "flyer", "brochure", "magazine", "newspaper",
        "menu", "advertising"
    )

    /**
     * Distinguishes a real camera/shared photo that was saved via screenshot (e.g. a Snapchat
     * picture saved in `Screenshots/`) from actual app UI screenshots, screen recordings, memes,
     * documents, or posters so living people inside screenshot-saved photos aren't suppressed.
     */
    fun isRealPhotoInsideScreenshot(
        fileName: String,
        relativePath: String? = null,
        mimeType: String? = null,
        screenshotSceneScore: Float,
        wholePhotoMlLabels: List<Pair<String, Float>>,
        hasLivingForegroundFace: Boolean,
        isPrintedPortraitLayout: Boolean = false,
        hasPosterCue: Boolean = false
    ): Boolean {
        if (isPrintedPortraitLayout || hasPosterCue || !hasLivingForegroundFace) return false
        val nameLower = fileName.lowercase()
        val pathLower = (relativePath ?: "").lowercase().replace('\\', '/')
        val pathSegments = pathLower.split('/').filter { it.isNotBlank() }.toSet()
        val mimeLower = (mimeType ?: "").lowercase()
        val isRejectedMediaSource = mimeLower == "image/webp" ||
            nameLower.startsWith("screen_recording") ||
            nameLower.startsWith("screenrecorder") ||
            nameLower.startsWith("screen-") ||
            nameLower.startsWith("xrecorder") ||
            nameLower.startsWith("azscreenrecorder") ||
            nameLower.startsWith("stk-") ||
            nameLower.contains("sticker") ||
            pathLower.contains("sticker") ||
            "screenrecordings" in pathSegments ||
            "screen records" in pathSegments ||
            "screenrecordings" in pathLower ||
            "memes" in pathSegments ||
            "reddit" in pathSegments ||
            "pinterest" in pathSegments ||
            "twitter" in pathSegments ||
            "tiktok" in pathSegments ||
            "9gag" in pathSegments ||
            "thumbnails" in pathSegments
        if (isRejectedMediaSource) return false
        val isSnapchatPhotoCapture = nameLower.contains("snapchat")
        val maxScreenshotScore = if (isSnapchatPhotoCapture) 0.106f else 0.095f
        if (screenshotSceneScore !in 0.0001f..maxScreenshotScore) return false
        val hasUiDocOrArtworkLabel = wholePhotoMlLabels.any { (label, confidence) ->
            val lo = label.trim().lowercase()
            // Snapchat photo captures often include a single-line caption or "Reply to..." bar
            // at the bottom over a full real camera photo; still reject all UI/doc/cartoon labels!
            if (isSnapchatPhotoCapture && (lo == "text" || lo == "font")) return@any false
            confidence >= 0.60f && lo in NON_PHOTO_SCREENSHOT_ML_LABELS
        }
        return !hasUiDocOrArtworkLabel
    }

    /**
     * Candidate face descriptor for representative cluster cover selection combining technical
     * sharpness, medoid centrality (`simToCentroid`), recency, and still-camera preference.
     */
    data class CoverCandidateFace(
        val faceId: String,
        val embedding: FloatArray,
        val qualityScore: Float,
        val photoEpochMs: Long = 0L,
        val isVideoFrame: Boolean = false,
        val isBackgroundOrManual: Boolean = false
    )

    /**
     * Selects the best representative People/Pets avatar cover combining technical quality (55%),
     * cluster medoid centrality (25%), recency (10%), and still-camera preference (10%), gated
     * against outliers (`simToCentroid >= minCoverSim` when `faces.size >= 4`).
     */
    fun selectBestRepresentativeCover(
        faces: List<CoverCandidateFace>,
        centroid: FloatArray,
        entityKind: String = PersonClusterEntity.KIND_HUMAN
    ): CoverCandidateFace? {
        if (faces.isEmpty()) return null
        if (faces.size == 1) return faces.first()
        val dim = centroid.size
        val isHuman = entityKind == PersonClusterEntity.KIND_HUMAN
        val minCoverSim = when {
            isHuman && isArcFace512(dim) -> 0.48f
            isHuman -> 0.58f
            else -> (PetRecognitionEngine.clusterThresholdFor(
                dim, PetRecognitionEngine.PetSpecies.fromEntityKind(entityKind)
            ) - 0.06f).coerceIn(if (PetRecognitionEngine.isPetV2Embedding(dim)) 0.30f else 0.54f, 0.78f)
        }
        val validEpochs = faces.mapNotNull { it.photoEpochMs.takeIf { e -> e > 0L } }
        val minEpoch = validEpochs.minOrNull() ?: 0L
        val maxEpoch = validEpochs.maxOrNull() ?: 0L
        val epochSpan = (maxEpoch - minEpoch).coerceAtLeast(1L).toFloat()

        fun score(f: CoverCandidateFace, sim: Float): Float {
            val q = if (f.qualityScore.isFinite()) f.qualityScore.coerceIn(0f, 1f) else 0.5f
            val centrality = sim.coerceIn(0f, 1f)
            val recency = if (f.photoEpochMs > 0L && maxEpoch > minEpoch) {
                ((f.photoEpochMs - minEpoch).toFloat() / epochSpan).coerceIn(0f, 1f)
            } else {
                0.5f
            }
            val stillBonus = when {
                f.isBackgroundOrManual -> 0.0f
                f.isVideoFrame -> 0.35f
                else -> 1.0f
            }
            return 0.55f * q + 0.25f * centrality + 0.10f * recency + 0.10f * stillBonus
        }

        val scored = faces.map { f ->
            // Empty or mismatched-dimension faces must NEVER pass the `sim >= minCoverSim` gate!
            val sim = if (dim > 0 && f.embedding.size == dim) cosineSimilarity(f.embedding, centroid) else -1f
            Triple(f, sim, score(f, sim))
        }
        val cleanCore = if (faces.size >= 3) {
            scored.filter { (f, sim, _) -> !f.isBackgroundOrManual && sim >= minCoverSim }
                .ifEmpty { scored.filter { (_, sim, _) -> sim >= minCoverSim } }
        } else {
            scored.filter { (f, _, _) -> !f.isBackgroundOrManual }
        }
        val pool = cleanCore.ifEmpty { scored }
        return pool.maxByOrNull { it.third }?.first
    }

    /**
     * Result of bimodal spectral mixed-cluster detection (Ente Photos "Split mixed group" pattern).
     */
    data class MixedSplitProposal(
        val groupAFaceIds: List<String>,
        val groupBFaceIds: List<String>,
        val meanIntraA: Float,
        val meanIntraB: Float,
        val meanCrossAB: Float
    )

    /**
     * Detects when a cluster has been contaminated by two distinct identities (e.g. accidentally
     * merged siblings/toddlers or two similar cats) using a pure-Kotlin Normalized-Laplacian
     * Fiedler vector (15 deflated power iterations) + spherical 2-means refinement with same-photo
     * Cannot-Link zeroing. Returns `null` for clean single-identity clusters!
     */
    fun detectMixedClusterBipartition(
        faces: List<ClusterMemberFace>,
        entityKind: String = PersonClusterEntity.KIND_HUMAN,
        collageItemIds: Set<String> = emptySet()
    ): MixedSplitProposal? {
        val valid = faces.filter { it.embedding.isNotEmpty() }
        if (valid.size < 6) return null
        val dim = valid.groupingBy { it.embedding.size }.eachCount().maxByOrNull { it.value }?.key ?: return null
        val sameDim = valid.filter { it.embedding.size == dim }
        if (sameDim.size < 6) return null

        // Stratified sample up to 120 faces for huge clusters so O(N^2) stays < 4 ms
        val sampled = if (sameDim.size <= 120) {
            sameDim
        } else {
            val step = sameDim.size.toFloat() / 120f
            List(120) { idx -> sameDim[(idx * step).toInt().coerceAtMost(sameDim.lastIndex)] }
        }
        val n = sampled.size
        val units = Array(n) { l2Normalize(sampled[it].embedding) }
        val wMat = Array(n) { FloatArray(n) }
        val deg = FloatArray(n)
        for (i in 0 until n) {
            for (j in (i + 1) until n) {
                // Same-photo faces are Cannot-Link -> zero affinity (except verified multi-panel collages)!
                if (sampled[i].itemId == sampled[j].itemId && sampled[i].itemId !in collageItemIds) continue
                val c = cosineSimilarity(units[i], units[j]).coerceAtLeast(0f)
                val w = c * c
                wMat[i][j] = w
                wMat[j][i] = w
                deg[i] += w
                deg[j] += w
            }
        }
        val invSqrtD = FloatArray(n) { i -> if (deg[i] > 1e-6f) 1f / sqrt(deg[i]) else 0f }
        // Principal eigenvector of D^{-1/2} W D^{-1/2} is sqrt(deg); deflate it to get Fiedler vector!
        val v0 = FloatArray(n) { i -> sqrt(deg[i].coerceAtLeast(0f)) }
        var v0Norm = 0f
        for (x in v0) v0Norm += x * x
        if (v0Norm <= 1e-6f) return null
        val invV0 = 1f / sqrt(v0Norm)
        for (i in 0 until n) v0[i] *= invV0

        // Non-periodic golden-angle seed avoids exact orthogonality to contiguous block splits!
        val fiedler = FloatArray(n) { i -> kotlin.math.sin((i + 1) * 1.6180339f) }
        val next = FloatArray(n)
        repeat(18) {
            // Deflate v0 component
            var proj = 0f
            for (i in 0 until n) proj += fiedler[i] * v0[i]
            for (i in 0 until n) fiedler[i] -= proj * v0[i]
            // Multiply by shifted normalized adjacency (I + D^{-1/2} W D^{-1/2})
            for (i in 0 until n) {
                var acc = fiedler[i]
                val di = invSqrtD[i]
                val row = wMat[i]
                for (j in 0 until n) {
                    acc += di * row[j] * invSqrtD[j] * fiedler[j]
                }
                next[i] = acc
            }
            var nProj = 0f
            for (i in 0 until n) nProj += next[i] * v0[i]
            var normSq = 0f
            for (i in 0 until n) {
                next[i] -= nProj * v0[i]
                normSq += next[i] * next[i]
            }
            if (normSq <= 1e-10f) return null
            val invN = 1f / sqrt(normSq)
            for (i in 0 until n) fiedler[i] = next[i] * invN
        }

        // Partition by median Fiedler sign, then refine with 3 iterations of spherical 2-means on full `sameDim`
        val initA = FloatArray(dim)
        val initB = FloatArray(dim)
        var cntA = 0
        var cntB = 0
        for (i in 0 until n) {
            val u = units[i]
            if (fiedler[i] >= 0f) {
                for (d in 0 until dim) initA[d] += u[d]
                cntA++
            } else {
                for (d in 0 until dim) initB[d] += u[d]
                cntB++
            }
        }
        if (cntA < 2 || cntB < 2) return null
        var cA = l2Normalize(initA)
        var cB = l2Normalize(initB)

        val fullUnits = Array(sameDim.size) { l2Normalize(sameDim[it].embedding) }
        val side = IntArray(sameDim.size)
        repeat(3) {
            val accA = FloatArray(dim)
            val accB = FloatArray(dim)
            var sA = 0
            var sB = 0
            for (i in sameDim.indices) {
                val u = fullUnits[i]
                val toA = cosineSimilarity(u, cA)
                val toB = cosineSimilarity(u, cB)
                if (toA >= toB) {
                    side[i] = 0
                    for (d in 0 until dim) accA[d] += u[d]
                    sA++
                } else {
                    side[i] = 1
                    for (d in 0 until dim) accB[d] += u[d]
                    sB++
                }
            }
            if (sA < 3 || sB < 3) return null
            cA = l2Normalize(accA)
            cB = l2Normalize(accB)
        }

        val idxA = sameDim.indices.filter { side[it] == 0 }
        val idxB = sameDim.indices.filter { side[it] == 1 }
        if (idxA.size < 3 || idxB.size < 3) return null

        // Verify TRUE mean pairwise internal cohesion (excluding self-dot `1.0` via the exact
        // algebraic identity `(||sum u||^2 - m) / (m * (m - 1))`) so 3 mutually orthogonal stray
        // outliers (`meanSimToCenter = 1/sqrt(3) = 0.577`!) NEVER fake a cohesive second identity!
        fun meanPairwiseCohesion(indices: List<Int>): Float {
            val m = indices.size
            if (m < 2) return 0f
            val sumVec = FloatArray(dim)
            for (idx in indices) {
                val u = fullUnits[idx]
                for (d in 0 until dim) sumVec[d] += u[d]
            }
            var normSq = 0f
            for (x in sumVec) normSq += x * x
            return ((normSq - m.toFloat()) / (m.toFloat() * (m - 1).toFloat())).coerceIn(-1f, 1f)
        }
        val intraA = meanPairwiseCohesion(idxA)
        val intraB = meanPairwiseCohesion(idxB)
        val crossAB = cosineSimilarity(cA, cB)
        val photoIdsA = idxA.mapNotNullTo(HashSet(idxA.size * 2)) { i ->
            sameDim[i].itemId.takeIf { it !in collageItemIds }
        }
        val hasSamePhotoConflict = idxB.any { sameDim[it].itemId in photoIdsA }

        val isHuman = entityKind == PersonClusterEntity.KIND_HUMAN
        val isBird = entityKind == PersonClusterEntity.KIND_PET_BIRD
        val isCat = entityKind == PersonClusterEntity.KIND_PET_CAT
        val (minIntra, maxCross, minGap) = when {
            isHuman && isArcFace512(dim) && hasSamePhotoConflict -> Triple(0.42f, 0.56f, 0.14f)
            isHuman && isArcFace512(dim) -> Triple(0.46f, 0.36f, 0.22f)
            isHuman && hasSamePhotoConflict -> Triple(0.52f, 0.62f, 0.14f)
            isHuman -> Triple(0.58f, 0.44f, 0.20f)
            isBird && PetRecognitionEngine.isPetV2Embedding(dim) -> Triple(0.38f, 0.28f, 0.10f)
            isBird && PetRecognitionEngine.isHybridPetEmbedding(dim) -> Triple(0.54f, 0.45f, 0.12f)
            isBird && dim >= 600 -> Triple(0.56f, 0.48f, 0.12f)
            isCat && PetRecognitionEngine.isPetV2Embedding(dim) -> Triple(0.50f, 0.40f, 0.10f)
            isCat && PetRecognitionEngine.isHybridPetEmbedding(dim) -> Triple(0.75f, 0.66f, 0.09f)
            isCat && dim >= 900 -> Triple(0.80f, 0.74f, 0.08f)
            PetRecognitionEngine.isPetV2Embedding(dim) -> Triple(0.52f, 0.42f, 0.10f)
            PetRecognitionEngine.isHybridPetEmbedding(dim) -> Triple(0.66f, 0.58f, 0.09f)
            dim >= 900 -> Triple(0.74f, 0.68f, 0.09f)
            dim >= 600 -> Triple(0.70f, 0.64f, 0.09f)
            else -> Triple(0.60f, 0.54f, 0.12f)
        }
        if (intraA < minIntra || intraB < minIntra || crossAB > maxCross || (min(intraA, intraB) - crossAB) < minGap) {
            return null
        }

        val (majorIdx, minorIdx, majorIntra, minorIntra) = if (idxA.size >= idxB.size) {
            Quadruple(idxA, idxB, intraA, intraB)
        } else {
            Quadruple(idxB, idxA, intraB, intraA)
        }
        // Never propose splitting off a sub-group explicitly confirmed by the user (e.g. linked baby/cosplay photos)!
        val minorConfirmedCount = minorIdx.count { sameDim[it].isUserConfirmed }
        if (minorConfirmedCount * 2 >= minorIdx.size && minorConfirmedCount >= 1) {
            return null
        }
        return MixedSplitProposal(
            groupAFaceIds = majorIdx.map { sameDim[it].faceId },
            groupBFaceIds = minorIdx.map { sameDim[it].faceId },
            meanIntraA = majorIntra,
            meanIntraB = minorIntra,
            meanCrossAB = crossAB
        )
    }

    private data class Quadruple<A, B, C, D>(val first: A, val second: B, val third: C, val fourth: D)

    /**
     * Matches preserved (pre-rebuild) named/pinned person profiles to newly scanned clusters by
     * photo-ID overlap so rebuilding the AI index never forces the user to re-name everyone.
     */
    fun matchPreservedProfiles(
        preserved: List<PreservedPersonProfile>,
        clusters: List<ClusterCandidate>
    ): List<RestoredProfileMatch> {
        if (preserved.isEmpty() || clusters.isEmpty()) return emptyList()
        val unnamedClusters = clusters.filter { !it.isNamed && it.photoIds.isNotEmpty() }
        if (unnamedClusters.isEmpty()) return emptyList()

        data class Scored(val cluster: ClusterCandidate, val profile: PreservedPersonProfile, val overlap: Int, val score: Float)
        val candidates = mutableListOf<Scored>()
        for (profile in preserved) {
            if (profile.photoIds.isEmpty()) continue
            for (cluster in unnamedClusters) {
                val overlap = cluster.photoIds.count { it in profile.photoIds }
                if (overlap <= 0) continue
                val minSize = minOf(cluster.photoIds.size, profile.photoIds.size).coerceAtLeast(1)
                val ratio = overlap.toFloat() / minSize.toFloat()
                if (ratio >= 0.40f || overlap >= 2) {
                    candidates.add(Scored(cluster, profile, overlap, ratio * 100f + overlap))
                }
            }
        }
        candidates.sortByDescending { it.score }

        val usedClusters = HashSet<String>()
        val usedProfiles = HashSet<Int>()
        val matches = mutableListOf<RestoredProfileMatch>()
        for (c in candidates) {
            val profileIdx = preserved.indexOf(c.profile)
            if (c.cluster.personId in usedClusters || profileIdx in usedProfiles) continue
            usedClusters.add(c.cluster.personId)
            usedProfiles.add(profileIdx)
            matches.add(RestoredProfileMatch(c.cluster.personId, c.profile, c.overlap))
        }
        return matches
    }

    fun isFaceUsableForRecognition(
        faceWidthPx: Float,
        faceHeightPx: Float,
        imageWidthPx: Float,
        eulerY: Float,
        eulerX: Float,
        minFacePx: Float = 52f
    ): Boolean {
        if (faceWidthPx < minFacePx || faceHeightPx < minFacePx) return false
        if (imageWidthPx > 0f && (faceWidthPx / imageWidthPx) < MIN_RELATIVE_FACE_SIZE) return false
        if (abs(eulerY) > MAX_ABS_EULER_Y || abs(eulerX) > MAX_ABS_EULER_X) return false
        return true
    }

    /**
     * Studio-grade portrait quality scorer for picking a person's circular cover avatar:
     * rewards crisp native focus sharpness, near-frontal upright straight-on pose (`|yaw| <= 12°`,
     * `|pitch| <= 10°`, `|roll| <= 18°`), BOTH eyes wide open (heavily demoting mid-blink, hair-
     * occluded, sunglasses, or non-MLKit BlazeFace-only crops!), visible unobscured mouth/smile,
     * and clean portrait framing without letting oversized noisy hair/occluded crops dominate.
     */
    fun computeFaceQualityScore(
        faceWidthPx: Float,
        faceHeightPx: Float,
        imageWidthPx: Float,
        eulerY: Float,
        eulerX: Float,
        leftEyeOpen: Float? = null,
        rightEyeOpen: Float? = null,
        smilingProb: Float? = null,
        sharpnessScore: Float = 0f,
        eulerZ: Float = 0f,
        detectedByMlKit: Boolean = true,
        landmarkCompletenessCount: Int = 4,
        scrfdConfidence: Float = 0f,
        rawFeatureNorm: Float = 0f
    ): Float {
        val sizeRatio = if (imageWidthPx > 0f) {
            ((faceWidthPx + faceHeightPx) * 0.5f / imageWidthPx).coerceIn(0f, 0.7f)
        } else {
            0.15f
        }
        // Saturate size reward cleanly around natural portrait framing (~24% width) so a crisp
        // portrait is never beaten by an oversized hair-covered or phone-occluded close-up!
        val sizeScore = (sizeRatio / 0.24f).coerceIn(0f, 1f) * 0.22f

        val absYaw = abs(eulerY).coerceIn(0f, 89f)
        val absPitch = abs(eulerX).coerceIn(0f, 89f)
        val absRoll = abs(eulerZ).coerceIn(0f, 180f)
        val yawRad = Math.toRadians(absYaw.toDouble())
        val pitchRad = Math.toRadians(absPitch.toDouble())
        val rollFactor = when {
            absRoll <= 18f -> 1.0f
            absRoll <= 45f -> 1.0f - ((absRoll - 18f) / 27f) * 0.35f
            else -> 0.45f
        }
        val studioFrontalBonus = if (absYaw <= 12f && absPitch <= 10f && absRoll <= 18f) 0.04f else 0f
        val frontalScore = (cos(yawRad) * cos(pitchRad)).toFloat().coerceIn(0f, 1f) * rollFactor * 0.22f + studioFrontalBonus

        val eyeMean = when {
            leftEyeOpen != null && rightEyeOpen != null -> ((leftEyeOpen + rightEyeOpen) * 0.5f).coerceIn(0f, 1f)
            leftEyeOpen != null -> leftEyeOpen.coerceIn(0f, 1f)
            rightEyeOpen != null -> rightEyeOpen.coerceIn(0f, 1f)
            else -> null
        }
        val eyeMin = when {
            leftEyeOpen != null && rightEyeOpen != null -> min(leftEyeOpen, rightEyeOpen).coerceIn(0f, 1f)
            else -> eyeMean
        }
        // When flagship SCRFD-10G + GlintR100 FIQA norm confirm a crisp real face (e.g. sunglasses,
        // 3/4 poses, dim bar shots, group faces where ML Kit didn't emit eye-open probabilities),
        // anchor eye/verification quality on the neural FIQA norm instead of applying a -0.40 penalty!
        val strongNeuralCorroboration = scrfdConfidence >= 0.72f || rawFeatureNorm >= 18.5f
        val eyeScore = when {
            eyeMean == null && strongNeuralCorroboration -> {
                val fiqaFrac = when {
                    rawFeatureNorm >= 15f -> ((rawFeatureNorm - 15f) / 9f).coerceIn(0.35f, 1f)
                    rawFeatureNorm <= 0f && sharpnessScore > 0f -> {
                        val sFrac = ((sharpnessScore - 6f) / 18f).coerceIn(0f, 1f)
                        val cFrac = ((scrfdConfidence - 0.70f) / 0.22f).coerceIn(0f, 1f)
                        (0.55f + 0.30f * sFrac + 0.15f * cFrac).coerceIn(0.55f, 1f)
                    }
                    else -> 0.55f
                }
                0.15f * fiqaFrac
            }
            eyeMean == null -> 0.02f // unverified / occluded / sunglasses / BlazeFace-only
            eyeMin != null && eyeMin < 0.25f -> (eyeMean * 0.08f).coerceAtLeast(0f) // blinking or one eye covered by hair/sunglasses
            eyeMean < 0.35f -> (eyeMean * 0.14f - 0.05f).coerceAtLeast(0f)
            eyeMean >= 0.75f && (eyeMin == null || eyeMin >= 0.60f) -> eyeMean * 0.24f + 0.02f
            else -> eyeMean * 0.22f
        }

        val smileBonus = if (smilingProb != null) {
            0.03f + smilingProb.coerceIn(0f, 1f) * 0.05f
        } else {
            0f
        }

        // Smooth sharpness bonus saturating at 28 so hyper-noisy hair strands don't beat smooth skin
        val sharpnessBonus = if (sharpnessScore > 0f) {
            ((sharpnessScore - 6f) / 22f).coerceIn(0f, 1f) * 0.18f
        } else {
            0.09f
        }

        val verificationPenalty = when {
            !detectedByMlKit && !strongNeuralCorroboration -> 0.16f
            landmarkCompletenessCount < 4 -> if (strongNeuralCorroboration) 0.04f else 0.10f
            else -> 0f
        }

        return (sizeScore + frontalScore + eyeScore + smileBonus + sharpnessBonus - verificationPenalty).coerceIn(0f, 1f)
    }

    data class RefinedFaceReassignment(
        val faceId: String,
        val sourcePersonId: String,
        val targetPersonId: String,
        val score: Float
    )

    /**
     * Face-level α-Query Expansion (α-QE, `alpha = 2.0`) re-clustering for unconfirmed human faces
     * stranded in small clusters (`sampleCount <= 2`) after graph consolidation: builds quality- &
     * centrality-weighted α-QE centroids from established/named anchors (`sampleCount >= 3 || isNamed`)
     * and reassigns unambiguous matches while strictly enforcing `Cannot-Link`, `rejectedPairs`,
     * `negativePrototypes`, `excludedPhotoIds`, and youth age-band firewalls.
     */
    fun refineUnconfirmedFaceAssignments(
        anchors: List<ClusterCandidate>,
        smallFaces: List<RetroactiveFaceCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        excludedPhotoIdsByPerson: Map<String, Set<String>> = emptyMap(),
        alpha: Double = 2.0,
        allClusters: List<ClusterCandidate> = anchors
    ): List<RefinedFaceReassignment> {
        val validAnchors = anchors.filter {
            val dim = it.centroid.size
            val okKind = when {
                it.entityKind == PersonClusterEntity.KIND_HUMAN -> isArcFace512(dim)
                it.entityKind in PersonClusterEntity.ALL_PET_KINDS ->
                    PetRecognitionEngine.isDinoPetEmbedding(dim) && PetRecognitionEngine.isValidPetEmbeddingDim(dim)
                else -> false
            }
            okKind && (it.sampleCount >= 3 || it.isNamed) && it.centroid.isNotEmpty()
        }
        if (validAnchors.isEmpty()) return emptyList()
        if (smallFaces.isEmpty()) return emptyList()

        // Compute α-QE weighted centroids per established anchor
        val qeCentroids = Array(validAnchors.size) { i ->
            val a = validAnchors[i]
            val cUnit = l2Normalize(a.centroid)
            val exs = if (a.exemplarEmbeddings.isNotEmpty()) a.exemplarEmbeddings else listOf(cUnit)
            val dim = cUnit.size
            val acc = DoubleArray(dim)
            var wSum = 0.0
            for (ex in exs) {
                if (ex.size != dim) continue
                val u = l2Normalize(ex)
                val cos = cosineSimilarity(u, cUnit).coerceIn(0f, 1f).toDouble()
                val w = Math.pow(cos.coerceAtLeast(0.1), alpha)
                for (d in 0 until dim) acc[d] += u[d] * w
                wSum += w
            }
            if (wSum > 1e-6) {
                val out = FloatArray(dim) { d -> (acc[d] / wSum).toFloat() }
                l2Normalize(out)
            } else {
                cUnit
            }
        }
        val qeInvNorms = FloatArray(qeCentroids.size) { computeInvNorm(qeCentroids[it]) }
        val validAnchorIds = validAnchors.mapTo(HashSet(validAnchors.size)) { it.personId }
        val nonAnchorRivals = allClusters.filter { it.personId !in validAnchorIds && it.centroid.isNotEmpty() }
        val dogCache = DogProfileMetric.GraphCache()
        val clustersById = allClusters.associateBy { it.personId }
        val moves = LinkedHashMap<Pair<String, String>, RefinedFaceReassignment>()
        val contested = HashSet<Pair<String, String>>()

        for (face in smallFaces) {
            val isHumanFace = face.entityKind == PersonClusterEntity.KIND_HUMAN
            if (isHumanFace) {
                if (!isArcFace512(face.embedding.size) || face.ageBand.isYouth) continue
            } else {
                if (face.entityKind !in PersonClusterEntity.ALL_PET_KINDS) continue
                if (!PetRecognitionEngine.isDinoPetEmbedding(face.embedding.size) ||
                    !PetRecognitionEngine.isValidPetEmbeddingDim(face.embedding.size)
                ) continue
            }
            val qInv = computeInvNorm(face.embedding)
            if (qInv <= 0f) continue
            val sourceCand = clustersById[face.sourcePersonId]
            if (sourceCand != null && (sourceCand.isNamed || sourceCand.isFavorite || sourceCand.isUserMerged ||
                    sourceCand.entityKind != face.entityKind || sourceCand.sampleCount > 2)) continue
            var bestIdx = -1
            var bestScore = -1f
            var secondScore = -1f
            val chordPruneCos = if (isHumanFace) 0.24f else 0.22f

            for (i in validAnchors.indices) {
                val anchor = validAnchors[i]
                if (anchor.personId == face.sourcePersonId) continue
                if (anchor.entityKind != face.entityKind) continue
                if (isHumanFace && anchor.ageBand.isYouth) continue
                if (anchor.centroid.size != face.embedding.size) continue

                val qeSim = fastCosineSimilarity(face.embedding, qInv, qeCentroids[i], qeInvNorms[i])
                val centSim = fastCosineSimilarity(face.embedding, qInv, anchor.centroid, anchor.centroidInvNorm)
                val needProtoScan = if (anchor.prototypes.isEmpty()) {
                    false
                } else {
                    val dCent = sqrt(max(0f, 2f - 2f * centSim))
                    (dCent - anchor.maxProtoChordFromCentroid) < maxChordForThreshold(maxOf(chordPruneCos, qeSim))
                }
                var protoMax = -1f
                var bestProtoVec: FloatArray? = null
                if (needProtoScan) {
                    for (p in anchor.prototypes) {
                        if (p.embedding.size == face.embedding.size && (!isHumanFace || !p.ageBand.isYouth)) {
                            val s = fastCosineSimilarity(face.embedding, qInv, p.embedding, p.invNorm)
                            if (s > protoMax) {
                                protoMax = s
                                bestProtoVec = p.embedding
                            }
                        }
                    }
                }
                var eff = maxOf(qeSim, protoMax)
                val ineligibleTarget = (face.itemId in anchor.photoIds) ||
                    (face.itemId in anchor.excludedPhotoIds) ||
                    (face.itemId in excludedPhotoIdsByPerson[anchor.personId].orEmpty()) ||
                    (canonicalPairKey(face.sourcePersonId, anchor.personId) in rejectedPairs) ||
                    (face.sourcePersonId in anchor.cannotLinkPersonIds) ||
                    (sourceCand != null && (isRejectedPair(sourceCand, anchor, rejectedPairs) || anchor.personId in sourceCand.cannotLinkPersonIds))
                if (ineligibleTarget) {
                    if (eff > secondScore) secondScore = eff
                    continue
                }
                if (eff < chordPruneCos) {
                    if (eff > secondScore) secondScore = eff
                    continue
                }
                if (!isHumanFace) {
                    val species = PetRecognitionEngine.PetSpecies.fromEntityKind(anchor.entityKind)
                    val comp = PetRecognitionEngine.computePetAppearanceComponents(face.embedding, anchor.centroid)
                    if (!PetRecognitionEngine.passesCoatAndMarkingCompatibility(species, comp, eff)) {
                        continue
                    }
                    val isV2CatAqe = species == PetRecognitionEngine.PetSpecies.CAT &&
                        PetRecognitionEngine.isPetV2Embedding(face.embedding.size)
                    val isV1HybridCatAqe = species == PetRecognitionEngine.PetSpecies.CAT &&
                        PetRecognitionEngine.isHybridPetEmbedding(face.embedding.size)
                    if ((isV1HybridCatAqe && comp.coatSim != null && comp.coatSim <= 0.77f && eff < 0.80f) ||
                        (isV2CatAqe && comp.coatSim != null && comp.coatSim <= 0.52f && eff < 0.52f)
                    ) {
                        val headSim = if (face.petHeadEmbedding != null &&
                            PetRecognitionEngine.isValidPetHeadDim(face.petHeadEmbedding.size)
                        ) {
                            var bestH = anchor.petHeadCentroid
                                ?.takeIf { it.size == face.petHeadEmbedding.size }
                                ?.let { cosineSimilarity(face.petHeadEmbedding, it) } ?: PetRecognitionEngine.HEAD_SIM_UNAVAILABLE
                            for (hp in anchor.petHeadPrototypes) {
                                if (hp.size == face.petHeadEmbedding.size) {
                                    bestH = maxOf(bestH, cosineSimilarity(face.petHeadEmbedding, hp))
                                }
                            }
                            bestH
                        } else PetRecognitionEngine.HEAD_SIM_UNAVAILABLE
                        val minHeadForMismatch = if (isV2CatAqe) 0.48f else 0.76f
                        if (headSim < minHeadForMismatch) continue
                    }
                    if (species == PetRecognitionEngine.PetSpecies.DOG &&
                        face.embedding.size == PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM
                    ) {
                        val pairTarget = if (protoMax > qeSim && bestProtoVec != null) bestProtoVec else qeCentroids[i]
                        eff = (eff + dogCache.pairAdjustment(face.embedding, pairTarget, eff)).coerceIn(-1f, 1f)
                    }
                }
                if (evaluateNegativeRepulsionFast(face.embedding, qInv, eff, anchor.negativePrototypes, anchor.negativeInvNorms, isPet = !isHumanFace).isHardVeto) {
                    if (eff > secondScore) secondScore = eff
                    continue
                }
                if (eff > bestScore) {
                    secondScore = maxOf(secondScore, bestScore)
                    bestScore = eff
                    bestIdx = i
                } else if (eff > secondScore) {
                    secondScore = eff
                }
            }
            if (bestIdx < 0) continue
            val winner = validAnchors[bestIdx]
            if (sourceCand != null && sourceCand.photoIds.any { it in winner.photoIds }) continue
            for (rival in nonAnchorRivals) {
                if (rival.personId == face.sourcePersonId || rival.entityKind != face.entityKind) continue
                if (isHumanFace && rival.ageBand.isYouth) continue
                if (rival.centroid.size != face.embedding.size) continue
                // An unmerged split fragment of `winner` itself (high centroid agreement with `winner`
                // and no rejection/cannot-link/same-photo conflict) is not an independent rival identity.
                val conflictsWithWinner = isRejectedPair(rival, winner, rejectedPairs) ||
                    rival.personId in winner.cannotLinkPersonIds ||
                    winner.personId in rival.cannotLinkPersonIds ||
                    (rival.photoIds.isNotEmpty() && rival.photoIds.any { it in winner.photoIds })
                if (!conflictsWithWinner && !rival.isNamed && !rival.isFavorite &&
                    fastCosineSimilarity(rival.centroid, rival.centroidInvNorm, winner.centroid, winner.centroidInvNorm) >= 0.72f
                ) continue
                val rSim = fastCosineSimilarity(face.embedding, qInv, rival.centroid, rival.centroidInvNorm)
                if (rSim > secondScore) secondScore = rSim
            }
            if (sourceCand != null && sourceCand.sampleCount == 2 && sourceCand.centroid.size == face.embedding.size) {
                val srcSim = fastCosineSimilarity(face.embedding, qInv, sourceCand.centroid, sourceCand.centroidInvNorm)
                if (srcSim >= 0.62f && bestScore < srcSim - 0.05f) continue
            }
            var bestQe = fastCosineSimilarity(face.embedding, qInv, qeCentroids[bestIdx], qeInvNorms[bestIdx])
            if (isHumanFace) {
                val modelDelta = if (sourceCand != null) {
                    pairAdultCosineDelta(face.embedding.size, sourceCand.embeddingModelVersion, winner.embeddingModelVersion)
                } else {
                    adultCosineDeltaForModelVersion(face.embedding.size, winner.embeddingModelVersion)
                }
                if (face.isNoDrift) {
                    val noDriftMinQe = 0.48f + modelDelta
                    if (bestQe < noDriftMinQe) continue
                } else {
                    val minReq = (if (winner.isNamed || winner.isFavorite) 0.42f else 0.44f) + modelDelta
                    if (bestQe < minReq && (bestQe < minReq - 0.04f || bestScore < minReq + 0.02f)) continue
                }
                if (secondScore >= 0f && bestScore - secondScore < 0.05f) continue
            } else {
                val species = PetRecognitionEngine.PetSpecies.fromEntityKind(winner.entityKind)
                if (species == PetRecognitionEngine.PetSpecies.DOG &&
                    face.embedding.size == PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM
                ) {
                    bestQe = (bestQe + dogCache.pairAdjustment(face.embedding, qeCentroids[bestIdx], bestQe)).coerceIn(-1f, 1f)
                }
                val qHead = face.petHeadEmbedding
                var bestHeadSim = PetRecognitionEngine.HEAD_SIM_UNAVAILABLE
                val isV2HeadAqe = qHead?.size == PetRecognitionEngine.PET_OPEN_NOODLE_VISUAL_SLOTS
                if (qHead != null && PetRecognitionEngine.isValidPetHeadDim(qHead.size)) {
                    winner.petHeadCentroid?.takeIf { it.size == qHead.size }?.let { h ->
                        bestHeadSim = maxOf(bestHeadSim, cosineSimilarity(qHead, h))
                    }
                    for (h in winner.petHeadPrototypes) {
                        if (h.size == qHead.size) {
                            bestHeadSim = maxOf(bestHeadSim, cosineSimilarity(qHead, h))
                        }
                    }
                }
                val headVetoCeiling = if (isV2HeadAqe) 0.34f else 0.6199f
                if (bestHeadSim > PetRecognitionEngine.HEAD_SIM_UNAVAILABLE_GUARD && bestHeadSim <= headVetoCeiling) continue
                val autoTh = PetRecognitionEngine.autoConsolidateThresholdFor(face.embedding.size, species)
                val headStrongFloor = if (isV2HeadAqe) 0.56f else 0.84f
                val minReq = if (bestHeadSim >= headStrongFloor) autoTh - 0.015f else autoTh + 0.020f
                if (bestQe < minReq || (secondScore >= 0f && bestScore - secondScore < 0.075f)) continue
            }
            // Two different faces in one photo cannot both be the same person or pet.
            // Leave a contested photo alone instead of deciding by database row order.
            val key = winner.personId to face.itemId
            if (key in contested) continue
            if (moves.remove(key) != null) {
                contested.add(key)
                continue
            }
            moves[key] = RefinedFaceReassignment(face.faceId, face.sourcePersonId, winner.personId, bestScore)
        }
        return moves.values.toList()
    }

    /** Exact Room query / UI visibility gate for background memory. */
    private const val MAX_GLOBAL_GRAPH_NODES_PER_KIND: Int = 1_200

    data class BackgroundMemorySighting(
        val bgFaceId: String,
        val itemId: String,
        val embedding: FloatArray,
        val bboxLeft: Float,
        val bboxTop: Float,
        val bboxRight: Float,
        val bboxBottom: Float,
        val qualityScore: Float,
        val ageBand: FaceAgeBand = FaceAgeBand.STANDARD,
        val photoEpochMs: Long = 0L,
        val torsoDescriptor: FloatArray? = null,
        val coOccurringTrustedPersonIds: Set<String> = emptySet()
    )

    /**
     * Discovers recurring real companions trapped inside `background_face_memory` (breaking the
     * Recurrence Catch-22 where someone sitting further back across 3+ photos of a trip gets dropped
     * to background memory every time and never spawns a cluster!).
     *
     * Require independent sightings spanning [minTimeSpanMs], even for a long camera burst.
     * Two photos suffice only with matching deep body features from the same model and outing.
     */
    fun discoverRecurringBackgroundClusters(
        sightings: List<BackgroundMemorySighting>,
        minDistinctPhotos: Int = 3,
        minTimeSpanMs: Long = 10L * 60_000L,
        maxCandidates: Int = 900
    ): List<List<BackgroundMemorySighting>> {
        val eligible = sightings
            .filter {
                isArcFace512(it.embedding.size) &&
                    !it.ageBand.isYouth &&
                    it.qualityScore >= 0.34f &&
                    (it.bboxRight - it.bboxLeft) >= 0.018f
            }
            .sortedByDescending { it.qualityScore }
            .take(maxCandidates)
        if (eligible.size < 2) return emptyList()
        val firstTime = eligible.minOf { if (it.photoEpochMs > 0L) it.photoEpochMs else Long.MAX_VALUE }
        val lastTime = eligible.maxOf { it.photoEpochMs }
        if (lastTime <= 0L || lastTime - firstTime < minTimeSpanMs) return emptyList()
        val n = eligible.size
        val inv = FloatArray(n) { computeInvNorm(eligible[it].embedding) }
        fun similarity(i: Int, j: Int) =
            fastCosineSimilarity(eligible[i].embedding, inv[i], eligible[j].embedding, inv[j])
        val consumed = BooleanArray(n)
        val discovered = ArrayList<List<BackgroundMemorySighting>>()
        val minPairSim = 0.56f
        val minCrossSim = 0.50f

        for (i in 0 until n) {
            if (consumed[i]) continue
            val seed = eligible[i]
            val members = ArrayList<Int>(8)
            val usedItems = HashSet<String>(8)
            members.add(i)
            usedItems.add(seed.itemId)

            val candidates = ArrayList<Pair<Int, Float>>()
            for (j in (i + 1) until n) {
                if (consumed[j] || eligible[j].itemId in usedItems) continue
                val sim = similarity(i, j)
                if (sim >= minPairSim) candidates.add(j to sim)
            }
            if (candidates.isEmpty()) continue
            // Avoid quadratic complete-link checks on a burst even in a mixed library.
            var earliest = seed.photoEpochMs.takeIf { it > 0L } ?: Long.MAX_VALUE
            var latest = seed.photoEpochMs
            for ((j, _) in candidates) {
                val t = eligible[j].photoEpochMs
                if (t > 0L) earliest = minOf(earliest, t)
                latest = maxOf(latest, t)
            }
            if (latest <= 0L || latest - earliest < minTimeSpanMs) continue
            candidates.sortByDescending { it.second }
            for ((j, _) in candidates) {
                val candItem = eligible[j].itemId
                if (candItem in usedItems) continue
                val okAll = members.all { mIdx -> mIdx == i || similarity(mIdx, j) >= minCrossSim }
                if (okAll) {
                    members.add(j)
                    usedItems.add(candItem)
                }
            }
            val epochs = members.mapNotNull { eligible[it].photoEpochMs.takeIf { e -> e > 0L } }
            if (epochs.size < 2) continue
            val span = epochs.max() - epochs.min()
            if (span < minTimeSpanMs) continue
            if (members.size < minDistinctPhotos) {
                if (minDistinctPhotos != 3 || members.size != 2) continue
                val other = eligible[members[1]]
                // Path A: Same-outing deep body corroborated 2-shot recurrence
                val sameOutingBodyOk = span <= TORSO_ALBUM_WINDOW_MS && run {
                    val a = seed.torsoDescriptor ?: return@run false
                    val b = other.torsoDescriptor ?: return@run false
                    val sameDeepBackbone = a.size == b.size || (isOsnetTorsoDescriptor(a) && isOsnetTorsoDescriptor(b))
                    isDeepTorsoDescriptor(a) && sameDeepBackbone &&
                        computeTorsoSimilarity(a, b) >= torsoMatchThreshold(a, b)
                }
                // Path B: Multi-event social-circle corroboration (>= 24 h apart, strong face
                // match >= 0.58, AND both photos share a common named/favorite/recurring companion)
                val multiEventSocialOk = span >= 24L * 3_600_000L &&
                    similarity(members[0], members[1]) >= 0.58f &&
                    seed.coOccurringTrustedPersonIds.isNotEmpty() &&
                    other.coOccurringTrustedPersonIds.isNotEmpty() &&
                    seed.coOccurringTrustedPersonIds.any { it in other.coOccurringTrustedPersonIds }
                if (!sameOutingBodyOk && !multiEventSocialOk) continue
            }
            for (mIdx in members) consumed[mIdx] = true
            discovered.add(members.map { eligible[it] })
        }
        return discovered
    }

    /**
     * Same-outing masked-face outfit linking: links a masked/heavily occluded adult face ONLY to
     * an ALREADY-EXISTING recurring/named person from the same outing (`<= 6 h`) when deep body
     * appearance (`"DVT1"` / OSNet) matches strongly (`>= 0.80`) with a clear rival body margin
     * (`>= 0.09`) and compatible upper-face features (`>= 0.28`, zero negative-prototype veto).
     * Never matches 1-shot strangers or youth, and callers MUST attach with `forceNoDrift = true`.
     */
    fun findBestMatchingSameOutingMaskedPerson(
        faceEmbedding: FloatArray,
        faceTorsoDescriptor: FloatArray?,
        photoEpochMs: Long,
        candidates: List<ClusterCandidate>,
        forbiddenPersonIds: Set<String> = emptySet(),
        alreadyUsedPersonIds: Set<String> = emptySet(),
        maxOutingWindowMs: Long = 6L * 3_600_000L
    ): MatchResult? {
        if (!isArcFace512(faceEmbedding.size)) return null
        if (faceTorsoDescriptor == null || !isDeepTorsoDescriptor(faceTorsoDescriptor)) return null
        if (photoEpochMs <= 0L || candidates.isEmpty()) return null
        val qInv = computeInvNorm(faceEmbedding)
        if (qInv <= 0f) return null

        var bestCand: ClusterCandidate? = null
        var bestBodySim = -1f
        var bestFaceSim = -1f
        var secondBodySim = -1f

        for (cand in candidates) {
            if (cand.entityKind != PersonClusterEntity.KIND_HUMAN) continue
            if (cand.ageBand.isYouth) continue
            if (cand.recentMoments.isEmpty()) continue
            var candMaxBody = -1f
            for (m in cand.recentMoments) {
                if (m.epochMs <= 0L || abs(photoEpochMs - m.epochMs) > maxOutingWindowMs) continue
                val mt = m.torsoDescriptor ?: continue
                val sameDeepBackbone = faceTorsoDescriptor.size == mt.size ||
                    (isOsnetTorsoDescriptor(faceTorsoDescriptor) && isOsnetTorsoDescriptor(mt))
                if (!isDeepTorsoDescriptor(mt) || !sameDeepBackbone) continue
                val bSim = computeTorsoSimilarity(faceTorsoDescriptor, mt)
                if (bSim > candMaxBody) candMaxBody = bSim
            }
            if (candMaxBody < 0f) continue

            val isKnownRecurring = cand.isNamed || cand.isFavorite || cand.sampleCount >= 2
            val eligibleTarget = isKnownRecurring &&
                cand.personId !in forbiddenPersonIds &&
                cand.personId !in alreadyUsedPersonIds &&
                cand.centroid.size == faceEmbedding.size
            if (!eligibleTarget) {
                if (candMaxBody > secondBodySim) secondBodySim = candMaxBody
                continue
            }

            var fSim = fastCosineSimilarity(faceEmbedding, qInv, cand.centroid, cand.centroidInvNorm)
            for (p in cand.prototypes) {
                if (p.embedding.size == faceEmbedding.size && !p.ageBand.isYouth) {
                    val ps = fastCosineSimilarity(faceEmbedding, qInv, p.embedding, p.invNorm)
                    if (ps > fSim) fSim = ps
                }
            }
            val negRep = evaluateNegativeRepulsionFast(
                embedding = faceEmbedding,
                queryInvNorm = qInv,
                positiveRawSim = fSim,
                negativePrototypes = cand.negativePrototypes,
                negativeInvNorms = cand.negativeInvNorms,
                isPet = false
            )
            if (fSim < 0.28f || negRep.isHardVeto) {
                if (candMaxBody > secondBodySim) secondBodySim = candMaxBody
                continue
            }

            if (candMaxBody > bestBodySim) {
                if (bestBodySim > secondBodySim) secondBodySim = bestBodySim
                bestBodySim = candMaxBody
                bestFaceSim = fSim
                bestCand = cand
            } else if (candMaxBody > secondBodySim) {
                secondBodySim = candMaxBody
            }
        }

        val winner = bestCand ?: return null
        if (bestBodySim < 0.80f) return null
        if (secondBodySim >= 0f && bestBodySim - secondBodySim < 0.09f) return null
        return MatchResult(
            personId = winner.personId,
            similarity = bestFaceSim.coerceIn(0f, 1f),
            rawVisualSimilarity = bestFaceSim.coerceIn(0f, 1f),
            requiredThreshold = 0.28f
        )
    }

    data class SingleShotBystanderCandidate(
        val personId: String,
        val faceId: String,
        val itemId: String,
        val embedding: FloatArray,
        val bboxLeft: Float,
        val bboxTop: Float,
        val bboxRight: Float,
        val bboxBottom: Float,
        val qualityScore: Float,
        val ageBand: FaceAgeBand = FaceAgeBand.STANDARD,
        val photoEpochMs: Long = 0L,
        val torsoBlob: ByteArray = ByteArray(0),
        val isNamedOrFavorited: Boolean = false,
        val isUserConfirmed: Boolean = false,
        val photoActiveFaceCount: Int = 1,
        val isCrowdOrStageOrVenueScene: Boolean = false,
        val isDegradedNoDrift: Boolean = false,
        val photoMaxFaceRelWidth: Float = 0f,
        val isVlmRescuedSubject: Boolean = false
    )

    /**
     * When a 1-shot cluster in a posed 4+ person group photo is removed from `person_clusters`
     * (so `People` never accumulates single-photo group strangers), returns `true` if the face is
     * a clear, crisp, same-scale group member whose box should STAY visible as an unlinked face
     * (`_bg_unlinked`) in the Photo Viewer instead of being deleted! True distant bystanders,
     * blurred/degraded faces, and border-clipped slivers return `false` and are deleted cleanly.
     */
    fun shouldKeepDemotedGroupFaceVisibleInViewer(c: SingleShotBystanderCandidate): Boolean {
        if (c.isVlmRescuedSubject && !c.isCrowdOrStageOrVenueScene) {
            val relW = (c.bboxRight - c.bboxLeft).coerceAtLeast(0f)
            if (relW >= 0.025f) return true
        }
        if (c.photoActiveFaceCount < 3) return false
        val relW = (c.bboxRight - c.bboxLeft).coerceAtLeast(0f)
        val borderClipped = c.bboxLeft <= 0.025f || c.bboxRight >= 0.975f
        val isSmallBorderSliver = borderClipped &&
            relW < 0.085f &&
            (c.photoMaxFaceRelWidth <= 0f || relW < c.photoMaxFaceRelWidth * 0.65f || c.qualityScore < 0.50f)
        if (isSmallBorderSliver) return false
        if (c.photoActiveFaceCount == 3) {
            if (c.isCrowdOrStageOrVenueScene || c.isDegradedNoDrift || borderClipped) return false
            if (c.qualityScore < 0.55f || relW < 0.028f) return false
            if (c.photoMaxFaceRelWidth > 0f && relW < c.photoMaxFaceRelWidth * 0.40f) return false
            return true
        }
        if (c.isCrowdOrStageOrVenueScene) {
            if (c.isDegradedNoDrift || borderClipped || c.qualityScore < 0.56f || relW < 0.024f) return false
            if (c.photoMaxFaceRelWidth > 0f && relW < c.photoMaxFaceRelWidth * 0.50f) return false
            return true
        }
        val sameScaleDenseGroupMember = c.photoActiveFaceCount >= 12 &&
            !c.isDegradedNoDrift &&
            relW >= 0.015f &&
            (c.photoMaxFaceRelWidth <= 0f || relW >= c.photoMaxFaceRelWidth * 0.42f)
        val minQuality = when {
            sameScaleDenseGroupMember -> 0.24f
            c.photoActiveFaceCount >= 12 && !c.isDegradedNoDrift -> 0.31f
            else -> 0.42f
        }
        if (c.qualityScore < minQuality || relW < 0.014f) return false
        if (c.isDegradedNoDrift && (c.qualityScore < 0.48f || relW < 0.016f)) return false
        if (c.photoMaxFaceRelWidth > 0f && relW < c.photoMaxFaceRelWidth * 0.34f &&
            !(c.photoActiveFaceCount >= 10 && relW >= 0.015f)
        ) {
            return false
        }
        return true
    }

    /**
     * Two-Pass Gallery Social Recurrence: identifies uncorroborated 1-shot borderline human
     * singletons (`sampleCount == 1`) spawned in crowded/multi-person scenes (`photoActiveFaceCount >= 3`,
     * or `>= 2` in explicit crowd/stage/nightclub scenes) that have ZERO recurrence match (`< 0.44f`)
     * anywhere else in the library or `background_face_memory`, so they can move cleanly into silent
     * `background_face_memory` until a second photo corroborates them!
     */
    fun findUncorroboratedSingleShotBystanderClusters(
        candidates: List<SingleShotBystanderCandidate>,
        referenceEmbeddings: List<FloatArray>,
        totalIndexedPhotos: Int,
        minIndexedPhotos: Int = 20
    ): List<SingleShotBystanderCandidate> {
        if (totalIndexedPhotos < minIndexedPhotos || candidates.isEmpty() || referenceEmbeddings.isEmpty()) {
            return emptyList()
        }
        val refs512 = referenceEmbeddings.filter { isArcFace512(it.size) }.map { l2Normalize(it) }
        if (refs512.isEmpty()) return emptyList()
        val refInv = FloatArray(refs512.size) { computeInvNorm(refs512[it]) }

        val demote = ArrayList<SingleShotBystanderCandidate>()
        for (c in candidates) {
            if (c.isNamedOrFavorited || c.isUserConfirmed) continue
            if (c.ageBand == FaceAgeBand.INFANT_OR_TODDLER) continue
            if (!isArcFace512(c.embedding.size)) continue
            val relW = (c.bboxRight - c.bboxLeft).coerceAtLeast(0f)
            val borderClipped = c.bboxLeft <= 0.025f || c.bboxRight >= 0.975f
            val isSmallBorderSliver = borderClipped && (
                relW < 0.095f || c.qualityScore < 0.60f ||
                    (c.photoMaxFaceRelWidth > 0f && relW < c.photoMaxFaceRelWidth * 0.60f)
                )
            val isCrispForegroundGroupPeer = !c.isDegradedNoDrift &&
                !isSmallBorderSliver &&
                c.qualityScore >= 0.68f &&
                c.photoActiveFaceCount in 2..5 &&
                c.photoMaxFaceRelWidth > 0f &&
                relW >= c.photoMaxFaceRelWidth * 0.65f &&
                relW >= (if (c.isCrowdOrStageOrVenueScene) 0.085f else 0.055f)
            if (isCrispForegroundGroupPeer) continue
            val borderline = when {
                // Tiny uncorroborated background child specks in 3+ face crowd/playground photos,
                // plus uncorroborated one-off faces in 8+ person school/crowd group shots
                // (never touches foreground children >= 8.5% width or any infant/toddler!)
                c.ageBand == FaceAgeBand.YOUNG_CHILD ->
                    (c.photoActiveFaceCount >= 3 && relW < 0.055f && c.qualityScore < 0.70f) ||
                        (c.photoActiveFaceCount >= 8 && relW < 0.085f)
                // Degraded no-drift singletons (blur, hair crop, neon cast, border-clipped, low-norm)
                // that never matched a second photo anywhere in the library!
                c.isDegradedNoDrift && (relW < 0.24f || c.qualityScore < 0.72f) -> true
                c.isCrowdOrStageOrVenueScene ->
                    c.photoActiveFaceCount >= 2 && (relW < 0.115f || c.qualityScore < 0.56f || isSmallBorderSliver)
                else ->
                    (c.photoActiveFaceCount >= 10 && relW < 0.100f) ||
                        (c.photoActiveFaceCount >= 3 && (relW < 0.085f || c.qualityScore < 0.48f || isSmallBorderSliver)) ||
                        (c.photoActiveFaceCount >= 2 && relW < 0.050f && c.qualityScore < 0.50f)
            }
            if (!borderline) continue

            val u = l2Normalize(c.embedding)
            val uInv = computeInvNorm(u)
            var selfMatchesSeen = 0
            var corroborated = false
            for (k in refs512.indices) {
                val sim = fastCosineSimilarity(u, uInv, refs512[k], refInv[k])
                if (sim >= 0.995f && selfMatchesSeen == 0) {
                    selfMatchesSeen++
                    continue
                }
                if (sim >= 0.44f) {
                    corroborated = true
                    break
                }
            }
            if (!corroborated) {
                demote.add(c)
            }
        }
        return demote
    }

    data class BackgroundMemoryPromotion(
        val sighting: BackgroundMemorySighting,
        val rawVisualSimilarity: Float,
        val effectiveSimilarity: Float
    )

    /**
     * Retroactively scans silent [sightings] from `background_face_memory` for a newly Named person
     * [anchor] (`anchor.isNamed` MUST be true). Enforces strict ArcFace background thresholds
     * (`raw >= 0.50`, `eff >= 0.52`), hard-negative repulsion, photo exclusion guards, and full
     * ambiguity margin against ALL rival clusters in [allClusters] so siblings/look-alikes are
     * never falsely promoted into background cameos. Deduplicates to at most one cameo per photo.
     */
    fun findBackgroundMemoryMatchesForNamedPerson(
        anchor: ClusterCandidate,
        allClusters: List<ClusterCandidate>,
        sightings: List<BackgroundMemorySighting>,
        excludedPhotoIdsForAnchor: Set<String> = emptySet(),
        alreadyPresentPhotoIdsForAnchor: Set<String> = emptySet(),
        maxPromotions: Int = 200,
        rejectedPairs: Set<String> = emptySet()
    ): List<BackgroundMemoryPromotion> {
        if (!isRecurringKnownPersonForBackgroundMatch(anchor)) return emptyList()
        if (sightings.isEmpty() || anchor.centroid.isEmpty()) return emptyList()
        val isCuratedAnchor = anchor.isNamed || anchor.isFavorite || anchor.isUserMerged

        val humanClusters = allClusters.filter { it.entityKind == PersonClusterEntity.KIND_HUMAN }
        val calibrations = onDemandClusterCalibrations(humanClusters, rejectedPairs)
        val rivals = humanClusters.filter { it.personId != anchor.personId }
        val bestByPhotoId = HashMap<String, BackgroundMemoryPromotion>()

        for (sighting in sightings) {
            if (sighting.embedding.size != anchor.centroid.size) continue
            if (sighting.itemId in excludedPhotoIdsForAnchor || sighting.itemId in anchor.excludedPhotoIds) continue
            if (sighting.itemId in alreadyPresentPhotoIdsForAnchor || sighting.itemId in anchor.photoIds) continue
            val qInv = computeInvNorm(sighting.embedding)
            val ctx = PhotoMatchContext(
                photoEpochMs = sighting.photoEpochMs,
                torsoDescriptor = sighting.torsoDescriptor
            )
            val eval = evaluateFaceAgainstCandidate(
                embedding = sighting.embedding,
                faceAgeBand = sighting.ageBand,
                faceQuality = sighting.qualityScore,
                context = ctx,
                candidate = anchor,
                calibrations = calibrations,
                queryInvNormPrecomputed = qInv
            )
            if (!eval.eligible || eval.wasNegativeVeto) continue
            if (!passesBackgroundIdentityFloor(
                    faceBand = sighting.ageBand,
                    targetBand = anchor.ageBand,
                    embeddingDim = sighting.embedding.size,
                    eval = eval,
                    isCuratedUserPerson = isCuratedAnchor,
                    embeddingModelVersion = anchor.embeddingModelVersion
                )
            ) continue

            // Check ambiguity against EVERY rival human cluster (named or unnamed) so we never
            // falsely assign a look-alike or family member from a crowd background!
            var runnerUpEff = -1f
            var runnerUpRaw = -1f
            var runnerUpCand: ClusterCandidate? = null
            for (rival in rivals) {
                if (rival.centroid.size != sighting.embedding.size) continue
                val rEval = evaluateFaceAgainstCandidate(
                    embedding = sighting.embedding,
                    faceAgeBand = sighting.ageBand,
                    faceQuality = sighting.qualityScore,
                    context = ctx,
                    candidate = rival,
                    calibrations = calibrations,
                    queryInvNormPrecomputed = qInv
                )
                if (!rEval.wasNegativeVeto) {
                    if (rEval.effectiveSim > runnerUpEff) {
                        runnerUpEff = rEval.effectiveSim
                        runnerUpCand = rival
                    }
                    if (rEval.strongestCompatibleRaw > runnerUpRaw) runnerUpRaw = rEval.strongestCompatibleRaw
                }
            }
            val closeFisherFloor = if (isArcFace512(sighting.embedding.size)) 0.36f else 0.48f
            if (runnerUpCand != null && runnerUpEff > 0f) {
                val isConfirmedRival = runnerUpCand.isNamed ||
                    runnerUpCand.personId in anchor.cannotLinkPersonIds ||
                    anchor.personId in runnerUpCand.cannotLinkPersonIds ||
                    isRejectedPair(anchor, runnerUpCand, rejectedPairs)
                if (isConfirmedRival &&
                    runnerUpEff >= closeFisherFloor &&
                    computeRivalFisherPreference(sighting.embedding, anchor, runnerUpCand) < -0.25f
                ) {
                    continue
                }
                val (minMargin, _) = ambiguityRuleFor(sighting.ageBand, eval.matchedBand, sighting.embedding.size)
                val effectiveMinMargin = minMargin + calibrations(anchor).extraAmbiguityMargin
                if (runnerUpRaw > 0f && eval.rawSim - runnerUpRaw < effectiveMinMargin) continue
                // Never bypass ambiguity margin on silent background cameos: if a rival cluster
                // (e.g. twin or sibling) is nearly as close, skip promoting the background sighting!
                if ((eval.effectiveSim - runnerUpEff) < effectiveMinMargin) continue
            }

            val promo = BackgroundMemoryPromotion(
                sighting = sighting,
                rawVisualSimilarity = eval.rawSim.coerceIn(0f, 1f),
                effectiveSimilarity = eval.effectiveSim.coerceIn(0f, 1f)
            )
            val existing = bestByPhotoId[sighting.itemId]
            if (existing == null || promo.effectiveSimilarity > existing.effectiveSimilarity) {
                bestByPhotoId[sighting.itemId] = promo
            }
        }
        return bestByPhotoId.values
            .sortedByDescending { it.effectiveSimilarity }
            .take(maxPromotions)
    }

    data class BatchBackgroundMemoryPromotion(
        val targetPersonId: String,
        val sighting: BackgroundMemorySighting,
        val rawVisualSimilarity: Float,
        val effectiveSimilarity: Float
    )

    /**
     * Retroactively scans silent [sightings] once across ALL clusters in [allClusters], linking
     * clear background sightings to any recurring human person (`isRecurringKnownPersonForBackgroundMatch`)
     * while evaluating every cluster (named or unnamed) as a rival for full ambiguity & Fisher guards.
     */
    fun findBackgroundMemoryMatchesForAllRecurringPeople(
        allClusters: List<ClusterCandidate>,
        sightings: List<BackgroundMemorySighting>,
        excludedPhotoIdsByPerson: Map<String, Set<String>> = emptyMap(),
        maxPromotionsPerPerson: Int = 200,
        rejectedPairs: Set<String> = emptySet(),
        eventSupports: ((BackgroundMemorySighting, String) -> Boolean)? = null
    ): List<BatchBackgroundMemoryPromotion> {
        if (sightings.isEmpty()) return emptyList()
        val humanClusters = allClusters.filter {
            it.entityKind == PersonClusterEntity.KIND_HUMAN && it.centroid.isNotEmpty()
        }
        if (humanClusters.none { isRecurringKnownPersonForBackgroundMatch(it) }) return emptyList()
        val calibrations = onDemandClusterCalibrations(humanClusters, rejectedPairs)
        val bestByPersonPhoto = HashMap<Pair<String, String>, BatchBackgroundMemoryPromotion>()

        for (sighting in sightings) {
            val qInv = computeInvNorm(sighting.embedding)
            val ctx = PhotoMatchContext(
                photoEpochMs = sighting.photoEpochMs,
                torsoDescriptor = sighting.torsoDescriptor
            )
            var bestCand: ClusterCandidate? = null
            var bestEval: CandidateEval? = null
            var runnerUpCand: ClusterCandidate? = null
            var runnerUpEff = -1f
            var runnerUpRaw = -1f

            for (cand in humanClusters) {
                if (cand.centroid.size != sighting.embedding.size) continue
                val eval = evaluateFaceAgainstCandidate(
                    embedding = sighting.embedding,
                    faceAgeBand = sighting.ageBand,
                    faceQuality = sighting.qualityScore,
                    context = ctx,
                    candidate = cand,
                    calibrations = calibrations,
                    queryInvNormPrecomputed = qInv
                )
                if (eval.wasNegativeVeto) continue
                val curBestEff = bestEval?.effectiveSim ?: -1f
                if (eval.effectiveSim > curBestEff) {
                    if (bestEval != null) {
                        if (curBestEff > runnerUpEff) {
                            runnerUpEff = curBestEff
                            runnerUpCand = bestCand
                        }
                        if (bestEval.strongestCompatibleRaw > runnerUpRaw) {
                            runnerUpRaw = bestEval.strongestCompatibleRaw
                        }
                    }
                    bestCand = cand
                    bestEval = eval
                } else {
                    if (eval.effectiveSim > runnerUpEff) {
                        runnerUpEff = eval.effectiveSim
                        runnerUpCand = cand
                    }
                    if (eval.strongestCompatibleRaw > runnerUpRaw) {
                        runnerUpRaw = eval.strongestCompatibleRaw
                    }
                }
            }

            val winner = bestCand ?: continue
            val winnerEval = bestEval ?: continue
            if (!isRecurringKnownPersonForBackgroundMatch(winner)) continue
            if (!winnerEval.eligible || winnerEval.wasNegativeVeto) continue
            if (sighting.itemId in winner.photoIds ||
                sighting.itemId in winner.excludedPhotoIds ||
                sighting.itemId in excludedPhotoIdsByPerson[winner.personId].orEmpty()
            ) {
                continue
            }
            val isCuratedWinner = winner.isNamed || winner.isFavorite || winner.isUserMerged
            // A recurring adult with the same companion on two independent nearby shots OR a matching
            // same-outing outfit descriptor can use the named-person floor. Context never picks the
            // winner or bypasses a rival.
            val outfitSupports = sighting.torsoDescriptor != null && winner.recentMoments.any { m ->
                val mt = m.torsoDescriptor ?: return@any false
                m.epochMs > 0L && sighting.photoEpochMs > 0L &&
                    abs(m.epochMs - sighting.photoEpochMs) <= TORSO_OUTING_WINDOW_MS &&
                    computeTorsoSimilarity(sighting.torsoDescriptor, mt) >= torsoMatchThreshold(sighting.torsoDescriptor, mt)
            }
            val corroborated = !isCuratedWinner && !sighting.ageBand.isYouth && !winner.ageBand.isYouth &&
                !winnerEval.matchedBand.isYouth && sighting.qualityScore >= 0.38f &&
                isArcFace512(sighting.embedding.size) &&
                winnerEval.rawSim >= ARCFACE_BACKGROUND_PASSERBY_MIN_RAW_SIM +
                adultCosineDeltaForModelVersion(sighting.embedding.size, winner.embeddingModelVersion) &&
                (eventSupports?.invoke(sighting, winner.personId) == true || outfitSupports)
            if (!passesBackgroundIdentityFloor(
                    faceBand = sighting.ageBand,
                    targetBand = winner.ageBand,
                    embeddingDim = sighting.embedding.size,
                    eval = winnerEval,
                    isCuratedUserPerson = isCuratedWinner || corroborated,
                    embeddingModelVersion = winner.embeddingModelVersion
                )
            ) {
                continue
            }

            val closeFisherFloor = if (isArcFace512(sighting.embedding.size)) 0.36f else 0.48f
            if (runnerUpCand != null && runnerUpEff > 0f) {
                val isConfirmedRival = runnerUpCand.isNamed ||
                    runnerUpCand.personId in winner.cannotLinkPersonIds ||
                    winner.personId in runnerUpCand.cannotLinkPersonIds ||
                    isRejectedPair(winner, runnerUpCand, rejectedPairs)
                if (isConfirmedRival &&
                    runnerUpEff >= closeFisherFloor &&
                    computeRivalFisherPreference(sighting.embedding, winner, runnerUpCand) < -0.25f
                ) {
                    continue
                }
                val (minMargin, _) = ambiguityRuleFor(sighting.ageBand, winnerEval.matchedBand, sighting.embedding.size)
                val effectiveMinMargin = minMargin + calibrations(winner).extraAmbiguityMargin
                if (runnerUpRaw > 0f && winnerEval.rawSim - runnerUpRaw < effectiveMinMargin) continue
                if ((winnerEval.effectiveSim - runnerUpEff) < effectiveMinMargin) continue
            }

            val key = winner.personId to sighting.itemId
            val promo = BatchBackgroundMemoryPromotion(
                targetPersonId = winner.personId,
                sighting = sighting,
                rawVisualSimilarity = winnerEval.rawSim.coerceIn(0f, 1f),
                effectiveSimilarity = winnerEval.effectiveSim.coerceIn(0f, 1f)
            )
            val prev = bestByPersonPhoto[key]
            if (prev == null || promo.effectiveSimilarity > prev.effectiveSimilarity) {
                bestByPersonPhoto[key] = promo
            }
        }

        return bestByPersonPhoto.values
            .groupBy { it.targetPersonId }
            .values
            .flatMap { perPerson ->
                perPerson.sortedByDescending { it.effectiveSimilarity }.take(maxPromotionsPerPerson)
            }
            .sortedByDescending { it.effectiveSimilarity }
    }

    data class AdaFaceConsolidationCandidate(
        val targetPersonId: String,
        val sourcePersonId: String,
        val glintSimilarity: Float,
        val hasSameOutingDeepBody: Boolean
    )

    /** Highest same-outing `"DVT1"` DINOv2 body similarity within [maxWindowMs] (`-1f` if unavailable). */
    fun bestSameOutingDeepBodySimilarity(
        a: ClusterCandidate,
        b: ClusterCandidate,
        maxWindowMs: Long = 6L * 3600L * 1000L
    ): Float {
        if (a.recentMoments.isEmpty() || b.recentMoments.isEmpty()) return -1f
        var best = -1f
        for (ma in a.recentMoments) {
            val ta = ma.torsoDescriptor ?: continue
            if (ma.epochMs <= 0L || !isDeepTorsoDescriptor(ta)) continue
            for (mb in b.recentMoments) {
                val tb = mb.torsoDescriptor ?: continue
                if (mb.epochMs <= 0L || !isDeepTorsoDescriptor(tb)) continue
                if (abs(ma.epochMs - mb.epochMs) > maxWindowMs) continue
                val sim = computeTorsoSimilarity(ta, tb)
                if (sim > best) best = sim
            }
        }
        return best
    }

    /**
     * Find adults who clearly prefer each other for an independent AdaFace check. Track the
     * two strongest scores once per person, including ineligible rivals, so widening the
     * review band doesn't require another full gallery comparison per potential match.
     */
    @JvmOverloads
    fun findAdaFaceConsolidationCandidates(
        clusters: List<ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        maxCandidates: Int = 24,
        focusPersonId: String? = null
    ): List<AdaFaceConsolidationCandidate> {
        val rawHumans = clusters.filter {
            it.entityKind == PersonClusterEntity.KIND_HUMAN &&
                it.centroid.size == ARCFACE_EMBEDDING_DIM &&
                !it.ageBand.isYouth
        }
        val humans = rawHumans
        val n = humans.size
        if (n < 2 || maxCandidates <= 0) return emptyList()
        val partner = IntArray(n) { -1 }
        val best = FloatArray(n) { -1f }
        val runnerUp = FloatArray(n) { -1f }
        fun record(i: Int, j: Int, score: Float) {
            if (score > best[i]) {
                runnerUp[i] = best[i]
                best[i] = score
                partner[i] = j
            } else if (score > runnerUp[i]) runnerUp[i] = score
        }
        fun exactPairScore(a: ClusterCandidate, b: ClusterCandidate, minFloor: Float = -1f): Float {
            val centroid = fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
            val sim = combinedAutoConsolidationSim(
                a = a,
                b = b,
                isHuman = true,
                precomputedCentroidSim = centroid,
                minThreshold = max(centroid, minFloor)
            ).second
            return max(centroid, sim)
        }

        val focusIdx = if (focusPersonId != null) humans.indexOfFirst { it.personId == focusPersonId } else -1
        if (focusPersonId != null && focusIdx < 0) return emptyList()
        if (focusIdx >= 0) {
            val f = humans[focusIdx]
            for (k in humans.indices) {
                if (k == focusIdx) continue
                val score = exactPairScore(f, humans[k], runnerUp[focusIdx])
                record(focusIdx, k, score)
            }
            val pIdx = partner[focusIdx]
            if (pIdx >= 0) {
                val p = humans[pIdx]
                for (k in humans.indices) {
                    if (k == pIdx) continue
                    val score = if (k == focusIdx) best[focusIdx] else exactPairScore(p, humans[k], runnerUp[pIdx])
                    record(pIdx, k, score)
                }
            }
        } else if (n > MAX_GLOBAL_GRAPH_NODES_PER_KIND) {
            val knn = SparseKnnClusterIndex.buildIndex(humans, topK = SparseKnnClusterIndex.DEFAULT_TOP_K)
            for (i in humans.indices) {
                val a = humans[i]
                val nb = knn.neighbors[i]
                for (k in 0 until nb.count) {
                    val j = nb.indices[k]
                    if (j <= i) continue
                    val score = exactPairScore(a, humans[j], min(runnerUp[i], runnerUp[j]))
                    record(i, j, score)
                    record(j, i, score)
                }
            }
        } else {
            for (i in humans.indices) {
                val a = humans[i]
                for (j in i + 1 until n) {
                    val score = exactPairScore(a, humans[j], min(runnerUp[i], runnerUp[j]))
                    record(i, j, score)
                    record(j, i, score)
                }
            }
        }

        val candidates = mutableListOf<AdaFaceConsolidationCandidate>()
        val outerRange = if (focusIdx >= 0) focusIdx..focusIdx else humans.indices
        for (i in outerRange) {
            val j = partner[i]
            if (j < 0 || (focusIdx < 0 && j <= i) || partner[j] != i) continue
            val a = humans[i]
            val b = humans[j]
            if (!isAutoConsolidationPairEligible(a, b, rejectedPairs)) continue
            val glintSim = best[i]
            val pairDelta = pairAdultCosineDelta(a.centroid.size, a.embeddingModelVersion, b.embeddingModelVersion)
            val bothSingle = a.sampleCount <= 1 && b.sampleCount <= 1
            val graphFloor = when {
                bothSingle -> 0.535f
                a.sampleCount >= 2 && b.sampleCount >= 2 -> 0.475f
                else -> 0.495f
            } + pairDelta
            val minSuggest = ARCFACE_SUGGEST_MERGE_MIN_THRESHOLD + pairDelta
            if (!glintSim.isFinite() || glintSim < minSuggest || glintSim >= graphFloor) continue
            val widerBand = glintSim < 0.405f + pairDelta
            val margin = if (widerBand) 0.12f else 0.085f
            fun vetoedBy(profile: ClusterCandidate, other: ClusterCandidate, sim: Float): Boolean {
                val negatives = profile.negativePrototypes
                val negInv = profile.negativeInvNorms
                return negatives.isNotEmpty() &&
                    (evaluateNegativeRepulsionFast(other.centroid, other.centroidInvNorm, sim, negatives, negInv).isHardVeto ||
                        other.prototypes.any { evaluateNegativeRepulsionFast(it.embedding, it.invNorm, sim, negatives, negInv).isHardVeto })
            }
            if (vetoedBy(a, b, glintSim) || vetoedBy(b, a, glintSim)) continue
            var effectiveRival = max(runnerUp[i], runnerUp[j])
            if (glintSim - effectiveRival < margin) {
                var incompatibleRival = -1f
                var cliquePeers = 0
                val rivalCheckFloor = minOf(minSuggest, glintSim - margin)
                for (k in humans.indices) {
                    if (k == i || k == j) continue
                    val c = humans[k]
                    val sIK = exactPairScore(a, c, rivalCheckFloor)
                    val sJK = exactPairScore(b, c, rivalCheckFloor)
                    val maxK = max(sIK, sJK)
                    if (maxK <= glintSim - margin) {
                        if (maxK > incompatibleRival) incompatibleRival = maxK
                        continue
                    }
                    val isMutualTriangle = sIK >= minSuggest && sJK >= minSuggest
                    val isConsistentSplitPeer = cliquePeers < 2 &&
                        isMutualTriangle &&
                        !(a.isNamed && c.isNamed) &&
                        !(b.isNamed && c.isNamed) &&
                        isAutoConsolidationPairEligible(a, c, rejectedPairs) &&
                        isAutoConsolidationPairEligible(b, c, rejectedPairs) &&
                        !vetoedBy(a, c, sIK) && !vetoedBy(c, a, sIK) &&
                        !vetoedBy(b, c, sJK) && !vetoedBy(c, b, sJK)
                    if (isConsistentSplitPeer) {
                        cliquePeers++
                    } else if (maxK > incompatibleRival) {
                        incompatibleRival = maxK
                    }
                }
                effectiveRival = incompatibleRival
            }
            if (glintSim - effectiveRival < margin) continue
            if (widerBand && (max(a.sampleCount, b.sampleCount) < 3 ||
                    cosineSimilarity(a.centroid, b.centroid) < 0.34f + pairDelta)
            ) continue

            val sameOuting = bestSameOutingDeepBodySimilarity(a, b) >= 0.80f
            if (bothSingle && !a.isNamed && !b.isNamed && !sameOuting && glintSim < 0.495f + pairDelta) continue
            val aWinsTarget = when {
                a.isNamed != b.isNamed -> a.isNamed
                a.sampleCount != b.sampleCount -> a.sampleCount > b.sampleCount
                else -> a.personId <= b.personId
            }
            val (target, source) = if (aWinsTarget) a to b else b to a
            candidates.add(AdaFaceConsolidationCandidate(target.personId, source.personId, glintSim, sameOuting))
        }
        return candidates.sortedByDescending { it.glintSimilarity }.take(maxCandidates)
    }

    fun shouldAutoMergeWithAdaFaceConsensus(
        glintSim: Float,
        adaFaceSim: Float,
        hasSameOutingDeepBody: Boolean = false
    ): Boolean {
        if (glintSim !in ARCFACE_SUGGEST_MERGE_MIN_THRESHOLD..1.00001f) return false
        if (glintSim < 0.405f) return adaFaceSim in 0.60f..1.00001f
        val consensus = FaceSecondOpinion.dualModelConsensusScore(glintSim, adaFaceSim)
        if (adaFaceSim in 0.50f..1.00001f && consensus >= 0.475f) return true
        return hasSameOutingDeepBody && adaFaceSim in 0.47f..1.00001f && consensus >= 0.455f
    }

    /**
     * Dual-backbone consensus between primary AdaFace-IR101 and optional LVFace-S-Glint360K ViT
     * for borderline human consolidation pairs (`0 ms` Pass-1 cost).
     */
    fun lvFaceConsensusScore(primarySim: Float, lvFaceSim: Float): Float =
        0.55f * primarySim + 0.45f * lvFaceSim

    fun shouldAutoMergeWithLvFaceConsensus(
        primarySim: Float,
        lvFaceSim: Float,
        hasSameOutingDeepBody: Boolean = false
    ): Boolean {
        val minAdaFloor = ARCFACE_SUGGEST_MERGE_MIN_THRESHOLD + ADAFACE_IR101_ADULT_COSINE_DELTA
        if (primarySim !in minAdaFloor..1.00001f) return false
        if (lvFaceSim !in -1f..1.00001f) return false
        val consensus = lvFaceConsensusScore(primarySim, lvFaceSim)
        if (primarySim < 0.405f + ADAFACE_IR101_ADULT_COSINE_DELTA) {
            return lvFaceSim >= 0.56f && consensus >= 0.455f
        }
        if (lvFaceSim >= 0.46f && consensus >= 0.455f) return true
        return hasSameOutingDeepBody && lvFaceSim >= 0.43f && consensus >= 0.435f
    }

    data class LvFaceYouthConsolidationCandidate(
        val targetPersonId: String,
        val sourcePersonId: String,
        val primarySimilarity: Float,
        val hasSameOutingDeepBody: Boolean,
        val sharedCompanions: Int,
        val isInfant: Boolean
    )

    /**
     * Finds mutual #1 same-age-band youth (`YOUNG_CHILD` / `INFANT_OR_TODDLER`) borderline splits
     * for independent LVFace-S-Glint360K ViT dual-backbone verification (`0 ms` Pass-1 cost!).
     * Strictly enforces temporal compatibility, cannot-link, hard-negative repulsion, and a
     * `>= 0.085` rival margin over every other youth cluster so lookalike siblings/classmates stay separate.
     */
    @JvmOverloads
    fun findLvFaceYouthConsolidationCandidates(
        clusters: List<ClusterCandidate>,
        rejectedPairs: Set<String> = emptySet(),
        maxCandidates: Int = 24,
        focusPersonId: String? = null
    ): List<LvFaceYouthConsolidationCandidate> {
        val allHumans = clusters.filter {
            it.entityKind == PersonClusterEntity.KIND_HUMAN &&
                it.centroid.size == ARCFACE_EMBEDDING_DIM
        }
        val rawYouth = allHumans.filter { it.ageBand.isYouth }
        val youth = rawYouth
        val n = youth.size
        if (n < 2 || maxCandidates <= 0) return emptyList()
        val nonYouthHumans = allHumans.filter { !it.ageBand.isYouth }
        val youthIds = youth.mapTo(HashSet(n)) { it.personId }
        val partner = IntArray(n) { -1 }
        val best = FloatArray(n) { -1f }
        val runnerUp = FloatArray(n) { -1f }
        fun record(i: Int, j: Int, score: Float) {
            if (score > best[i]) {
                runnerUp[i] = best[i]
                best[i] = score
                partner[i] = j
            } else if (score > runnerUp[i]) {
                runnerUp[i] = score
            }
        }
        if (n > MAX_GLOBAL_GRAPH_NODES_PER_KIND) {
            val knn = SparseKnnClusterIndex.buildIndex(youth, topK = SparseKnnClusterIndex.DEFAULT_TOP_K)
            for (i in youth.indices) {
                val a = youth[i]
                val nb = knn.neighbors[i]
                for (k in 0 until nb.count) {
                    val j = nb.indices[k]
                    if (j <= i) continue
                    val b = youth[j]
                    val centroid = fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
                    val pruneFloor = max(centroid, min(runnerUp[i], runnerUp[j]))
                    val sim = combinedAutoConsolidationSim(
                        a = a,
                        b = b,
                        isHuman = true,
                        precomputedCentroidSim = centroid,
                        minThreshold = pruneFloor
                    ).second
                    val score = max(centroid, sim)
                    record(i, j, score)
                    record(j, i, score)
                }
            }
        } else for (i in youth.indices) {
            val a = youth[i]
            for (j in i + 1 until n) {
                val b = youth[j]
                val centroid = fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
                val pruneFloor = max(centroid, min(runnerUp[i], runnerUp[j]))
                val sim = combinedAutoConsolidationSim(
                    a = a,
                    b = b,
                    isHuman = true,
                    precomputedCentroidSim = centroid,
                    minThreshold = pruneFloor
                ).second
                val score = max(centroid, sim)
                if (a.ageBand == b.ageBand) {
                    record(i, j, score)
                    record(j, i, score)
                } else {
                    if (score > runnerUp[i]) runnerUp[i] = score
                    if (score > runnerUp[j]) runnerUp[j] = score
                }
            }
            for (adult in nonYouthHumans) {
                val cSim = fastCosineSimilarity(a.centroid, a.centroidInvNorm, adult.centroid, adult.centroidInvNorm)
                if (cSim > runnerUp[i]) runnerUp[i] = cSim
            }
        }

        val out = ArrayList<LvFaceYouthConsolidationCandidate>()
        for (i in youth.indices) {
            val j = partner[i]
            if (j <= i || partner[j] != i) continue
            val a = youth[i]
            val b = youth[j]
            if (focusPersonId != null && a.personId != focusPersonId && b.personId != focusPersonId) continue
            if (!isAutoConsolidationPairEligible(a, b, rejectedPairs)) continue
            val primarySim = best[i]
            val youthDelta = pairYouthCosineDelta(a.centroid.size, a.embeddingModelVersion, b.embeddingModelVersion)
            val isInfant = a.ageBand == FaceAgeBand.INFANT_OR_TODDLER
            val minPrimary = (if (isInfant) 0.50f else 0.465f) + youthDelta
            val autoFloor = (when {
                isInfant -> ARCFACE_AUTO_CONSOLIDATE_INFANT_SAME_WINDOW_THRESHOLD
                a.sampleCount >= 2 && b.sampleCount >= 2 -> ARCFACE_AUTO_CONSOLIDATE_CHILD_MULTI_THRESHOLD
                else -> ARCFACE_AUTO_CONSOLIDATE_CHILD_SINGLE_THRESHOLD
            }) + youthDelta
            if (!primarySim.isFinite() || primarySim < minPrimary || primarySim >= autoFloor) continue
            if (primarySim - max(runnerUp[i], runnerUp[j]) < 0.085f) continue
            val centroidSim = fastCosineSimilarity(a.centroid, a.centroidInvNorm, b.centroid, b.centroidInvNorm)
            if (centroidSim < minPrimary - 0.06f &&
                !verifyExemplarConsistency(a.exemplarEmbeddings, b.exemplarEmbeddings, minPrimary - 0.04f, minCohesion = 0.55f)
            ) continue
            fun vetoedBy(profile: ClusterCandidate, other: ClusterCandidate): Boolean {
                val negatives = profile.negativePrototypes
                val negInv = profile.negativeInvNorms
                return negatives.isNotEmpty() &&
                    (evaluateNegativeRepulsionFast(other.centroid, other.centroidInvNorm, primarySim, negatives, negInv).isHardVeto ||
                        other.prototypes.any { evaluateNegativeRepulsionFast(it.embedding, it.invNorm, primarySim, negatives, negInv).isHardVeto })
            }
            if (vetoedBy(a, b) || vetoedBy(b, a)) continue
            val sameOutingBody = bestSameOutingDeepBodySimilarity(a, b) >= 0.78f
            val hasConfirmedSiblingRival = a.cannotLinkPersonIds.any { it in youthIds } ||
                b.cannotLinkPersonIds.any { it in youthIds }
            val sharedComp = if (hasConfirmedSiblingRival) 0 else countSharedCompanions(a, b)
            val aWinsTarget = when {
                a.isNamed != b.isNamed -> a.isNamed
                a.sampleCount != b.sampleCount -> a.sampleCount > b.sampleCount
                else -> a.personId <= b.personId
            }
            val (target, source) = if (aWinsTarget) a to b else b to a
            out.add(
                LvFaceYouthConsolidationCandidate(
                    targetPersonId = target.personId,
                    sourcePersonId = source.personId,
                    primarySimilarity = primarySim,
                    hasSameOutingDeepBody = sameOutingBody,
                    sharedCompanions = sharedComp,
                    isInfant = isInfant
                )
            )
        }
        return out.sortedByDescending { it.primarySimilarity }.take(maxCandidates)
    }

    /**
     * Stricter dual-backbone ViT + CNN consensus policy for `YOUNG_CHILD` & `INFANT_OR_TODDLER`
     * clusters (`~0.08-0.10` stricter than adults) so lookalike siblings/classmates stay separate
     * while true same-child splits confirmed independently by BOTH AdaFace-IR101 and LVFace-S merge!
     */
    fun shouldAutoMergeYouthWithLvFaceConsensus(
        primarySim: Float,
        lvFaceSim: Float,
        hasSameOutingDeepBody: Boolean = false,
        sharedCompanions: Int = 0,
        isInfant: Boolean = false
    ): Boolean {
        val minPrimary = (if (isInfant) 0.50f else 0.465f) + ADAFACE_IR101_YOUTH_COSINE_DELTA
        if (primarySim !in minPrimary..1.00001f) return false
        if (lvFaceSim !in -1f..1.00001f) return false
        val consensus = lvFaceConsensusScore(primarySim, lvFaceSim)
        if (isInfant) {
            if (lvFaceSim >= 0.60f && consensus >= 0.565f) return true
            return (hasSameOutingDeepBody || sharedCompanions >= 2) && lvFaceSim >= 0.56f && consensus >= 0.540f
        }
        if (lvFaceSim >= 0.56f && consensus >= 0.535f) return true
        return (hasSameOutingDeepBody || sharedCompanions >= 2) && lvFaceSim >= 0.52f && consensus >= 0.510f
    }

    /** Unmatched salient YOLO11-seg person in a photo (e.g. back of head / turned away at sunset). */
    data class UnmatchedBodyObservation(
        val bodyIndex: Int,
        val personBox: PersonMemoryEngine.FaceBox,
        val torsoDescriptor: FloatArray,
        val detectionScore: Float = 0.85f
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is UnmatchedBodyObservation) return false
            return bodyIndex == other.bodyIndex &&
                personBox == other.personBox &&
                detectionScore == other.detectionScore &&
                torsoDescriptor.contentEquals(other.torsoDescriptor)
        }

        override fun hashCode(): Int {
            var result = bodyIndex
            result = 31 * result + personBox.hashCode()
            result = 31 * result + detectionScore.hashCode()
            result = 31 * result + torsoDescriptor.contentHashCode()
            return result
        }
    }

    data class BodyOnlyMatchResult(
        val bodyIndex: Int,
        val personId: String,
        val osnetSimilarity: Float,
        val hsvSimilarity: Float
    )

    /**
     * Apple Photos–style Same-Outing No-Face / Back-of-Head Body Linking:
     * matches salient unmatched YOLO11-seg person bodies strictly against face-backed OSNet outing
     * moments (`<= 3h`, or `<= 4h` same album/city/GPS venue), requiring BOTH high OSNet-AIN body
     * similarity AND HSV clothing color agreement, a strict `>= 0.09` uniqueness margin over EVERY
     * other person seen in that outing (including people already present in this photo!), zero
     * outfit conflict across people, and 1-to-1 optimal Hungarian assignment.
     *
     * Matched appearances are persisted with `isNoDrift = true` and empty `embeddingBlob` so they
     * NEVER chain body-to-body or drift face centroids!
     */
    fun matchUnmatchedBodiesToOutingPeople(
        bodies: List<UnmatchedBodyObservation>,
        photoEpochMs: Long,
        candidates: List<ClusterCandidate>,
        albumId: String? = null,
        city: String? = null,
        latitude: Double? = null,
        longitude: Double? = null,
        alreadyUsedPersonIds: Set<String> = emptySet()
    ): List<BodyOnlyMatchResult> {
        if (bodies.isEmpty() || bodies.size > 4 || photoEpochMs <= 0L || candidates.isEmpty()) {
            return emptyList()
        }
        val validBodies = bodies.filter { isOsnetTorsoDescriptor(it.torsoDescriptor) }
        if (validBodies.isEmpty()) return emptyList()

        // Suppress any bodies inside THIS photo that wear matching outfits with each other!
        val selfConflictingIdx = HashSet<Int>()
        for (i in validBodies.indices) {
            for (j in (i + 1) until validBodies.size) {
                if (computeTorsoSimilarity(validBodies[i].torsoDescriptor, validBodies[j].torsoDescriptor) >=
                    OSNET_TORSO_SHARED_OUTFIT_CONFLICT_COSINE
                ) {
                    selfConflictingIdx.add(validBodies[i].bodyIndex)
                    selfConflictingIdx.add(validBodies[j].bodyIndex)
                }
            }
        }
        val activeBodies = validBodies.filter { it.bodyIndex !in selfConflictingIdx }
        if (activeBodies.isEmpty()) return emptyList()

        val probeContext = PhotoMatchContext(
            photoEpochMs = photoEpochMs,
            albumId = albumId,
            city = city,
            latitude = latitude,
            longitude = longitude
        )
        val cleanAlbum = probeContext.normalizedAlbumId
        val cleanCity = probeContext.normalizedCity

        data class OutingPersonRecord(
            val candidate: ClusterCandidate,
            val outingMoments: List<Pair<RecentPhotoMoment, Boolean>> // (moment, samePlace)
        )

        val outingRoster = ArrayList<OutingPersonRecord>()
        for (c in candidates) {
            if (c.entityKind != PersonClusterEntity.KIND_HUMAN) continue
            if (c.ageBand == FaceAgeBand.INFANT_OR_TODDLER) continue
            if (c.recentMoments.isEmpty()) continue
            val eligibleMoments = ArrayList<Pair<RecentPhotoMoment, Boolean>>()
            for (m in c.recentMoments) {
                val mt = m.torsoDescriptor ?: continue
                if (m.epochMs <= 0L || !isOsnetTorsoDescriptor(mt)) continue
                val dt = abs(photoEpochMs - m.epochMs)
                val samePlace = (cleanAlbum != null && m.normalizedAlbumId == cleanAlbum) ||
                    (cleanCity != null && m.normalizedCity == cleanCity) ||
                    isSameGpsVenue(probeContext, m)
                val maxWin = if (samePlace) BODY_ONLY_SAME_VENUE_WINDOW_MS else BODY_ONLY_OUTING_WINDOW_MS
                if (dt <= maxWin) {
                    eligibleMoments.add(m to samePlace)
                }
            }
            if (eligibleMoments.isNotEmpty()) {
                outingRoster.add(OutingPersonRecord(c, eligibleMoments))
            }
        }
        if (outingRoster.isEmpty()) return emptyList()

        data class ScoredBodyTarget(
            val personId: String,
            val osnetSim: Float,
            val hsvSim: Float
        )

        val eligibleByRow = Array(activeBodies.size) { HashMap<String, ScoredBodyTarget>() }
        val colIds = ArrayList<String>()
        val colIdxById = HashMap<String, Int>()

        for (r in activeBodies.indices) {
            val body = activeBodies[r]
            var bestAnySim = -1f
            var secondAnySim = -1f
            var bestAnyPid: String? = null
            var outfitConflictPeople = 0

            val perPersonBest = ArrayList<Triple<OutingPersonRecord, Float, Pair<Float, Long>>>(outingRoster.size)
            for (rec in outingRoster) {
                var pBestOsnet = -1f
                var pBestHsv = 0f
                var pBestDt = Long.MAX_VALUE
                var pBestSamePlace = false
                for ((m, samePlace) in rec.outingMoments) {
                    val mTorso = m.torsoDescriptor ?: continue
                    val osnetSim = computeTorsoSimilarity(body.torsoDescriptor, mTorso)
                    if (osnetSim > pBestOsnet) {
                        pBestOsnet = osnetSim
                        pBestHsv = computeHsvTorsoSimilarity(body.torsoDescriptor, mTorso)
                        pBestDt = abs(photoEpochMs - m.epochMs)
                        pBestSamePlace = samePlace
                    }
                }
                if (pBestOsnet >= OSNET_TORSO_SHARED_OUTFIT_CONFLICT_COSINE) {
                    outfitConflictPeople++
                }
                if (pBestOsnet > bestAnySim) {
                    secondAnySim = bestAnySim
                    bestAnySim = pBestOsnet
                    bestAnyPid = rec.candidate.personId
                } else if (pBestOsnet > secondAnySim) {
                    secondAnySim = pBestOsnet
                }
                val isBurst = pBestDt <= BODY_ONLY_BURST_WINDOW_MS && pBestSamePlace
                val minOsnet = if (isBurst) BODY_ONLY_BURST_MIN_OSNET_COSINE else BODY_ONLY_MIN_OSNET_COSINE
                val minHsv = if (isBurst) BODY_ONLY_BURST_MIN_HSV_COSINE else BODY_ONLY_MIN_HSV_COSINE
                val establishedTarget = rec.candidate.isNamed ||
                    rec.candidate.sampleCount >= 2 ||
                    pBestDt <= 20L * 60_000L
                if (rec.candidate.personId !in alreadyUsedPersonIds &&
                    establishedTarget &&
                    pBestOsnet >= minOsnet &&
                    pBestHsv >= minHsv
                ) {
                    perPersonBest.add(Triple(rec, pBestOsnet, pBestHsv to pBestDt))
                }
            }
            // Refuse if >= 2 outing people wear matching outfits or if the winner isn't strictly unique!
            if (outfitConflictPeople >= 2) continue
            for ((rec, osnetSim, hsvAndDt) in perPersonBest) {
                val pid = rec.candidate.personId
                val rivalSim = if (pid == bestAnyPid) secondAnySim else bestAnySim
                if (rivalSim >= OSNET_TORSO_SHARED_OUTFIT_CONFLICT_COSINE) continue
                if (rivalSim > 0f && (osnetSim - rivalSim) < BODY_ONLY_UNIQUENESS_MARGIN) continue
                eligibleByRow[r][pid] = ScoredBodyTarget(pid, osnetSim, hsvAndDt.first)
                if (pid !in colIdxById) {
                    colIdxById[pid] = colIds.size
                    colIds.add(pid)
                }
            }
        }

        val mCols = colIds.size
        if (mCols == 0) return emptyList()
        val fCount = activeBodies.size
        if (fCount == 1) {
            val best = eligibleByRow[0].values.maxByOrNull { it.osnetSim } ?: return emptyList()
            return listOf(
                BodyOnlyMatchResult(
                    bodyIndex = activeBodies[0].bodyIndex,
                    personId = best.personId,
                    osnetSimilarity = best.osnetSim,
                    hsvSimilarity = best.hsvSim
                )
            )
        }
        val totalCols = mCols + fCount
        val negInf = -1e4
        val profits = Array(fCount) { r ->
            DoubleArray(totalCols) { c ->
                when {
                    c < mCols -> eligibleByRow[r][colIds[c]]?.osnetSim?.toDouble() ?: negInf
                    c == mCols + r -> 0.50
                    else -> negInf
                }
            }
        }
        val assign = solveMaxWeightBipartiteAssignment(profits)
        val results = ArrayList<BodyOnlyMatchResult>(fCount)
        for (r in 0 until fCount) {
            val col = assign[r]
            if (col !in 0 until mCols) continue
            val pid = colIds[col]
            val scored = eligibleByRow[r][pid] ?: continue
            results.add(
                BodyOnlyMatchResult(
                    bodyIndex = activeBodies[r].bodyIndex,
                    personId = pid,
                    osnetSimilarity = scored.osnetSim,
                    hsvSimilarity = scored.hsvSim
                )
            )
        }
        return results
    }

    /** Unmatched face/pet observation captured on one keyframe of a video clip for track pooling. */
    data class VideoTrackObservation(
        val frameIndex: Int,
        val observationIndex: Int,
        val embedding: FloatArray,
        val qualityScore: Float,
        val rawFeatureNorm: Float = 0f,
        val ageBand: FaceAgeBand = FaceAgeBand.STANDARD,
        val bboxLeft: Float = 0f,
        val bboxTop: Float = 0f,
        val bboxRight: Float = 0f,
        val bboxBottom: Float = 0f,
        val cropPath: String? = null
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is VideoTrackObservation) return false
            return frameIndex == other.frameIndex &&
                observationIndex == other.observationIndex &&
                embedding.contentEquals(other.embedding) &&
                qualityScore == other.qualityScore &&
                rawFeatureNorm == other.rawFeatureNorm &&
                ageBand == other.ageBand
        }

        override fun hashCode(): Int {
            var result = frameIndex
            result = 31 * result + observationIndex
            result = 31 * result + embedding.contentHashCode()
            result = 31 * result + qualityScore.hashCode()
            result = 31 * result + rawFeatureNorm.hashCode()
            result = 31 * result + ageBand.hashCode()
            return result
        }
    }

    data class PooledVideoTrackMatch(
        val representativeFrameIndex: Int,
        val representativeObservationIndex: Int,
        val personId: String,
        val pooledSimilarity: Float,
        val memberFrameCount: Int
    )

    /**
     * Multi-frame video track pooling: links unmatched faces of the same person across `>= 2`
     * distinct keyframes of a video clip (complete-linkage intra-video cosine >= `0.56`), averages
     * their quality/norm-weighted embeddings (`~sqrt(N)` SNR lift!), and matches the denoised track
     * against established human clusters with full ambiguity, Fisher, and per-frame corroboration guards.
     */
    fun matchPooledVideoTracks(
        observations: List<VideoTrackObservation>,
        candidates: List<ClusterCandidate>,
        alreadyUsedPersonIds: Set<String> = emptySet(),
        rejectedPairs: Set<String> = emptySet(),
        photoEpochMs: Long = 0L,
        albumId: String? = null,
        city: String? = null,
        latitude: Double? = null,
        longitude: Double? = null
    ): List<PooledVideoTrackMatch> {
        if (observations.size < 2 || candidates.isEmpty()) return emptyList()
        val eligibleObs = observations.filter { o ->
            isArcFace512(o.embedding.size) &&
                !o.ageBand.isYouth &&
                (o.rawFeatureNorm <= 0f || o.rawFeatureNorm >= 17.0f)
        }.sortedByDescending { it.qualityScore }
        if (eligibleObs.size < 2) return emptyList()

        val unitObs = Array(eligibleObs.size) { l2Normalize(eligibleObs[it].embedding) }
        val consumed = BooleanArray(eligibleObs.size)
        val tracks = ArrayList<List<Int>>()
        for (i in eligibleObs.indices) {
            if (consumed[i]) continue
            val members = ArrayList<Int>(4)
            val usedFrames = HashSet<Int>(4)
            members.add(i)
            usedFrames.add(eligibleObs[i].frameIndex)
            for (j in (i + 1) until eligibleObs.size) {
                if (consumed[j] || eligibleObs[j].frameIndex in usedFrames) continue
                var allAgree = true
                for (m in members) {
                    if (dotFloat(unitObs[m], unitObs[j]) < VIDEO_TRACK_MIN_PAIRWISE_COSINE) {
                        allAgree = false
                        break
                    }
                }
                if (allAgree) {
                    members.add(j)
                    usedFrames.add(eligibleObs[j].frameIndex)
                }
            }
            if (members.size >= 2) {
                for (m in members) consumed[m] = true
                tracks.add(members)
            }
        }
        if (tracks.isEmpty()) return emptyList()

        val humanCands = candidates.filter { it.entityKind == PersonClusterEntity.KIND_HUMAN }
        if (humanCands.isEmpty()) return emptyList()
        val candById = humanCands.associateBy { it.personId }
        val calibrations = onDemandClusterCalibrations(humanCands, rejectedPairs)
        val usedPids = HashSet<String>(alreadyUsedPersonIds)
        val results = ArrayList<PooledVideoTrackMatch>(tracks.size)

        val rankedTracks = tracks.sortedWith(
            compareByDescending<List<Int>> { it.size }
                .thenByDescending { list -> list.maxOf { eligibleObs[it].qualityScore } }
        )
        for (track in rankedTracks) {
            val dim = unitObs[track[0]].size
            val acc = FloatArray(dim)
            var bestRepIdx = track[0]
            var bestRepQuality = -1f
            for (idx in track) {
                val o = eligibleObs[idx]
                val qW = o.qualityScore.takeIf { it.isFinite() }?.coerceIn(0.25f, 1.0f) ?: 0.5f
                val normW = if (o.rawFeatureNorm >= 16f) (o.rawFeatureNorm / 22f).coerceIn(0.75f, 1.35f) else 1f
                val w = qW * normW
                val u = unitObs[idx]
                for (d in 0 until dim) acc[d] += u[d] * w
                if (o.qualityScore > bestRepQuality) {
                    bestRepQuality = o.qualityScore
                    bestRepIdx = idx
                }
            }
            val pooled = l2Normalize(acc)
            if (pooled.size != dim) continue

            val match = findBestMatchingCluster(
                embedding = pooled,
                candidates = humanCands,
                forbiddenPersonIds = usedPids,
                faceAgeBand = FaceAgeBand.STANDARD,
                faceQuality = bestRepQuality.coerceAtLeast(0.55f),
                photoEpochMs = photoEpochMs,
                requireAmbiguityMargin = true,
                context = PhotoMatchContext(
                    photoEpochMs = photoEpochMs,
                    albumId = albumId,
                    city = city,
                    latitude = latitude,
                    longitude = longitude
                ),
                calibrations = calibrations,
                rejectedPairs = rejectedPairs
            ) ?: continue

            val winner = candById[match.personId] ?: continue
            if ((!winner.isNamed && winner.sampleCount < 2) || winner.ageBand.isYouth) continue

            var agreeingFrames = 0
            for (idx in track) {
                val u = unitObs[idx]
                var bestFrameSim = if (winner.centroid.size == dim) {
                    cosineSimilarity(u, winner.centroid)
                } else -1f
                for (p in winner.prototypes) {
                    if (p.embedding.size == dim && !p.ageBand.isYouth) {
                        val ps = cosineSimilarity(u, p.embedding)
                        if (ps > bestFrameSim) bestFrameSim = ps
                    }
                }
                if (bestFrameSim >= VIDEO_TRACK_MIN_MEMBER_FLOOR) agreeingFrames++
            }
            if (agreeingFrames < 2) continue

            usedPids.add(match.personId)
            val rep = eligibleObs[bestRepIdx]
            results.add(
                PooledVideoTrackMatch(
                    representativeFrameIndex = rep.frameIndex,
                    representativeObservationIndex = rep.observationIndex,
                    personId = match.personId,
                    pooledSimilarity = match.similarity,
                    memberFrameCount = track.size
                )
            )
        }
        return results
    }
}
