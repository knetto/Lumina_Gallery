package com.luminagallery.drive.data.repository.ai

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import java.util.Locale
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Pure-Kotlin domestic pet recognition, multi-pet localization, spatial coat Re-ID, and
 * multi-prototype clustering engine supporting unmistakable household **dogs**, **cats**,
 * **rabbits/bunnies**, **small furry pets** (hamsters & guinea pigs), and **pet parrots** —
 * while strictly excluding wildlife (lions, tigers, cheetahs, wolves, foxes, monkeys, bears,
 * wild rodents, outdoor wild birds, zoo animals, etc.) and hiding 1-photo stray encounters.
 */
object PetRecognitionEngine {

    /**
     * Pets are ONLY surfaced in People & Search once they appear in at least this many photos
     * (unless explicitly named or pinned by the user), keeping 1-shot stray sightings out.
     */
    const val MIN_PET_PHOTOS_TO_SHOW: Int = 2

    /** 118 breed/species slots + 42 coat slots + 64 spatial marking slots = 224 dims (legacy). */
    const val PET_BREED_SLOTS: Int = 118
    const val PET_COAT_SLOTS: Int = 42
    const val PET_SPATIAL_SLOTS: Int = 64
    const val PET_VISUAL_SLOTS: Int = 256
    const val PET_DINOV2_VISUAL_SLOTS: Int = 384
    const val PET_DINOV2_BASE_VISUAL_SLOTS: Int = 768
    const val PET_MEGADESCRIPTOR_VISUAL_SLOTS: Int = 768
    const val PET_HYBRID_VISUAL_SLOTS: Int = PET_DINOV2_VISUAL_SLOTS + PET_MEGADESCRIPTOR_VISUAL_SLOTS // 1152
    const val PET_OPEN_NOODLE_VISUAL_SLOTS: Int = 512
    const val PET_MEGADESCRIPTOR_B_VISUAL_SLOTS: Int = 1024
    const val PET_V2_HYBRID_VISUAL_SLOTS: Int = PET_OPEN_NOODLE_VISUAL_SLOTS + PET_MEGADESCRIPTOR_B_VISUAL_SLOTS // 1536
    const val PET_EMBEDDING_DIM: Int = PET_BREED_SLOTS + PET_COAT_SLOTS + PET_SPATIAL_SLOTS // 224 (legacy)
    /** 224 legacy slots + 256 background-free masked MobileNetV3-Small visual slots = 480 dims. */
    const val PET_DEEP_EMBEDDING_DIM: Int = PET_EMBEDDING_DIM + PET_VISUAL_SLOTS // 480
    /** 224 legacy slots + 384 full DINOv2-Small-INT8 CLS visual slots = 608 dims (99.84% DogFaceNet AUC!). */
    const val PET_DINOV2_EMBEDDING_DIM: Int = PET_EMBEDDING_DIM + PET_DINOV2_VISUAL_SLOTS // 608
    /** 224 legacy slots + 512 OpenNoodle-B Q4 visual slots = 736 dims (Flagship Dog / Pet Re-ID v2). */
    const val PET_V2_DOG_EMBEDDING_DIM: Int = PET_EMBEDDING_DIM + PET_OPEN_NOODLE_VISUAL_SLOTS // 736
    /** 224 legacy slots + 768 full DINOv2-Base-INT8 CLS visual slots = 992 dims (flagship pet Re-ID!). */
    const val PET_DINOV2_BASE_EMBEDDING_DIM: Int = PET_EMBEDDING_DIM + PET_DINOV2_BASE_VISUAL_SLOTS // 992
    /** 224 legacy + 384 DINOv2-Small + 768 MegaDescriptor-T-224 = 1,376 dims (Hybrid Animal Re-ID v1). */
    const val PET_HYBRID_EMBEDDING_DIM: Int = PET_EMBEDDING_DIM + PET_HYBRID_VISUAL_SLOTS // 1376
    /** 224 legacy + 512 OpenNoodle-B Q4 (60%) + 1,024 MegaDescriptor-B Q4 (40%) = 1,760 dims (Flagship Pet Re-ID v2). */
    const val PET_V2_HYBRID_EMBEDDING_DIM: Int = PET_EMBEDDING_DIM + PET_V2_HYBRID_VISUAL_SLOTS // 1760

    /** Cosine similarity thresholds for legacy 224-dim pet embeddings. */
    const val PET_SINGLETON_MATCH_THRESHOLD: Float = 0.79f
    const val PET_CLUSTER_MATCH_THRESHOLD: Float = 0.76f
    const val PET_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.84f
    const val PET_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.66f

    /** Cosine similarity thresholds for 480-dim masked MV3-Small + EffNet-Lite2 + zero-centered coat pet embeddings. */
    const val PET_DEEP_SINGLETON_MATCH_THRESHOLD: Float = 0.63f
    const val PET_DEEP_CLUSTER_MATCH_THRESHOLD: Float = 0.60f
    const val PET_DEEP_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.70f
    const val PET_DEEP_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.52f
    /** Stricter cat-specific 480-dim thresholds (only 5 generic ImageNet cat classes; prevents multi-cat households collapsing into 1 "Cat" cluster!). */
    const val PET_DEEP_CAT_SINGLETON_MATCH_THRESHOLD: Float = 0.68f
    const val PET_DEEP_CAT_CLUSTER_MATCH_THRESHOLD: Float = 0.65f
    const val PET_DEEP_CAT_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.725f
    const val PET_DEEP_CAT_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.56f
    /** Bird-specific 480-dim thresholds so front/back/eating angles of the same parrot/lorikeet stay unified. */
    const val PET_DEEP_BIRD_SINGLETON_MATCH_THRESHOLD: Float = 0.57f
    const val PET_DEEP_BIRD_CLUSTER_MATCH_THRESHOLD: Float = 0.54f
    const val PET_DEEP_BIRD_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.62f
    const val PET_DEEP_BIRD_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.46f

    /** Cosine similarity thresholds for 608-dim DINOv2-Small-INT8 + zero-centered coat pet embeddings. */
    const val PET_DINOV2_SINGLETON_MATCH_THRESHOLD: Float = 0.700f
    const val PET_DINOV2_CLUSTER_MATCH_THRESHOLD: Float = 0.660f
    const val PET_DINOV2_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.730f
    const val PET_DINOV2_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.600f
    /** Cat-specific 608-dim dual-crop DINOv2 thresholds calibrated above same-breed different-cat separation so every individual cat stays separate without splitting poses/lighting! */
    const val PET_DINOV2_CAT_SINGLETON_MATCH_THRESHOLD: Float = 0.775f
    const val PET_DINOV2_CAT_CLUSTER_MATCH_THRESHOLD: Float = 0.745f
    const val PET_DINOV2_CAT_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.785f
    const val PET_DINOV2_CAT_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.665f
    /** Bird-specific 608-dim DINOv2 thresholds preventing front/back/feeding pose splits on multi-colored parrots & lorikeets. */
    const val PET_DINOV2_BIRD_SINGLETON_MATCH_THRESHOLD: Float = 0.63f
    const val PET_DINOV2_BIRD_CLUSTER_MATCH_THRESHOLD: Float = 0.59f
    const val PET_DINOV2_BIRD_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.66f
    const val PET_DINOV2_BIRD_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.52f

    /** Cosine similarity thresholds for 992-dim DINOv2-Base-INT8 + zero-centered coat pet embeddings (calibrated on DogFaceNet + same-breed Oxford cats). */
    const val PET_DINOV2_BASE_SINGLETON_MATCH_THRESHOLD: Float = 0.835f
    const val PET_DINOV2_BASE_CLUSTER_MATCH_THRESHOLD: Float = 0.795f
    const val PET_DINOV2_BASE_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.858f
    const val PET_DINOV2_BASE_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.725f
    const val PET_DINOV2_BASE_CAT_SINGLETON_MATCH_THRESHOLD: Float = 0.845f
    const val PET_DINOV2_BASE_CAT_CLUSTER_MATCH_THRESHOLD: Float = 0.815f
    const val PET_DINOV2_BASE_CAT_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.855f
    const val PET_DINOV2_BASE_CAT_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.745f
    const val PET_DINOV2_BASE_BIRD_SINGLETON_MATCH_THRESHOLD: Float = 0.655f
    const val PET_DINOV2_BASE_BIRD_CLUSTER_MATCH_THRESHOLD: Float = 0.615f
    const val PET_DINOV2_BASE_BIRD_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.685f
    const val PET_DINOV2_BASE_BIRD_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.545f

    /** DEV-calibrated thresholds for 1,376-dim Hybrid DINOv2-Small (75%) + MegaDescriptor-T-224 (25%) + coat pet embeddings. */
    const val PET_HYBRID_SINGLETON_MATCH_THRESHOLD: Float = 0.645f
    const val PET_HYBRID_CLUSTER_MATCH_THRESHOLD: Float = 0.605f
    const val PET_HYBRID_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.675f
    const val PET_HYBRID_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.545f
    const val PET_HYBRID_CAT_SINGLETON_MATCH_THRESHOLD: Float = 0.700f
    const val PET_HYBRID_CAT_CLUSTER_MATCH_THRESHOLD: Float = 0.675f
    const val PET_HYBRID_CAT_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.705f
    const val PET_HYBRID_CAT_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.630f
    const val PET_HYBRID_BIRD_SINGLETON_MATCH_THRESHOLD: Float = 0.590f
    const val PET_HYBRID_BIRD_CLUSTER_MATCH_THRESHOLD: Float = 0.550f
    const val PET_HYBRID_BIRD_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.620f
    const val PET_HYBRID_BIRD_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.480f

    /** Calibrated thresholds for 736-dim Flagship Pet Re-ID v2 (OpenNoodle-B Q4, ArcFace metric space). */
    const val PET_V2_DOG_SINGLETON_MATCH_THRESHOLD: Float = 0.630f
    const val PET_V2_DOG_CLUSTER_MATCH_THRESHOLD: Float = 0.590f
    const val PET_V2_DOG_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.620f
    const val PET_V2_DOG_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.500f
    const val PET_V2_DOG_CAT_SINGLETON_MATCH_THRESHOLD: Float = 0.550f
    const val PET_V2_DOG_CAT_CLUSTER_MATCH_THRESHOLD: Float = 0.510f
    const val PET_V2_DOG_CAT_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.560f
    const val PET_V2_DOG_CAT_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.440f
    const val PET_V2_DOG_BIRD_SINGLETON_MATCH_THRESHOLD: Float = 0.440f
    const val PET_V2_DOG_BIRD_CLUSTER_MATCH_THRESHOLD: Float = 0.400f
    const val PET_V2_DOG_BIRD_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.460f
    const val PET_V2_DOG_BIRD_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.350f

    /** Calibrated thresholds for 1,760-dim Flagship Pet Re-ID v2 Hybrid (50% OpenNoodle-B Q4 + 50% MegaDescriptor-B Q4). */
    const val PET_V2_HYBRID_SINGLETON_MATCH_THRESHOLD: Float = 0.460f
    const val PET_V2_HYBRID_CLUSTER_MATCH_THRESHOLD: Float = 0.430f
    const val PET_V2_HYBRID_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.470f
    const val PET_V2_HYBRID_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.380f
    const val PET_V2_HYBRID_CAT_SINGLETON_MATCH_THRESHOLD: Float = 0.450f
    const val PET_V2_HYBRID_CAT_CLUSTER_MATCH_THRESHOLD: Float = 0.420f
    const val PET_V2_HYBRID_CAT_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.460f
    const val PET_V2_HYBRID_CAT_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.370f
    const val PET_V2_HYBRID_BIRD_SINGLETON_MATCH_THRESHOLD: Float = 0.400f
    const val PET_V2_HYBRID_BIRD_CLUSTER_MATCH_THRESHOLD: Float = 0.370f
    const val PET_V2_HYBRID_BIRD_AUTO_CONSOLIDATE_THRESHOLD: Float = 0.420f
    const val PET_V2_HYBRID_BIRD_SUGGEST_MERGE_MIN_THRESHOLD: Float = 0.320f

    /** Ambiguity & context-boost guards for multi-pet households (prevents two similar pets from mixing). */
    const val PET_AMBIGUITY_MARGIN: Float = 0.055f
    const val PET_AMBIGUITY_BYPASS_RAW_SIM: Float = 0.87f
    const val PET_CONTEXT_VISUAL_FLOOR: Float = 0.68f
    const val PET_DEEP_AMBIGUITY_MARGIN: Float = 0.050f
    const val PET_DEEP_AMBIGUITY_BYPASS_RAW_SIM: Float = 0.78f
    const val PET_DEEP_CONTEXT_VISUAL_FLOOR: Float = 0.52f
    const val PET_DINOV2_AMBIGUITY_MARGIN: Float = 0.045f
    const val PET_DINOV2_AMBIGUITY_BYPASS_RAW_SIM: Float = 0.87f
    const val PET_DINOV2_CONTEXT_VISUAL_FLOOR: Float = 0.62f
    const val PET_HYBRID_AMBIGUITY_MARGIN: Float = 0.045f
    const val PET_HYBRID_AMBIGUITY_BYPASS_RAW_SIM: Float = 0.82f
    const val PET_HYBRID_CONTEXT_VISUAL_FLOOR: Float = 0.56f
    const val PET_V2_AMBIGUITY_MARGIN: Float = 0.045f
    const val PET_V2_AMBIGUITY_BYPASS_RAW_SIM: Float = 0.68f
    const val PET_V2_CONTEXT_VISUAL_FLOOR: Float = 0.36f
    const val MAX_PET_CONTEXT_BONUS: Float = 0.055f
    /** Tighter cap for cats so two household cats sharing the same owner/home never merge! */
    const val MAX_CAT_CONTEXT_BONUS: Float = 0.025f

    fun isPetV2DogEmbedding(dim: Int): Boolean = dim == PET_V2_DOG_EMBEDDING_DIM
    fun isPetV2HybridEmbedding(dim: Int): Boolean = dim == PET_V2_HYBRID_EMBEDDING_DIM
    fun isPetV2Embedding(dim: Int): Boolean = dim == PET_V2_DOG_EMBEDDING_DIM || dim == PET_V2_HYBRID_EMBEDDING_DIM
    fun isValidPetHeadDim(dim: Int): Boolean = dim == PET_DINOV2_VISUAL_SLOTS || dim == PET_OPEN_NOODLE_VISUAL_SLOTS
    fun isHybridPetEmbedding(dim: Int): Boolean = dim == PET_HYBRID_EMBEDDING_DIM
    fun isDinoBasePetEmbedding(dim: Int): Boolean = dim == PET_DINOV2_BASE_EMBEDDING_DIM
    fun isDinoPetEmbedding(dim: Int): Boolean = dim >= PET_DINOV2_EMBEDDING_DIM
    fun isDeepPetEmbedding(dim: Int): Boolean = dim >= PET_DEEP_EMBEDDING_DIM
    fun isValidPetEmbeddingDim(dim: Int): Boolean =
        dim == PET_EMBEDDING_DIM ||
            dim == PET_DEEP_EMBEDDING_DIM ||
            dim == PET_DINOV2_EMBEDDING_DIM ||
            dim == PET_V2_DOG_EMBEDDING_DIM ||
            dim == PET_DINOV2_BASE_EMBEDDING_DIM ||
            dim == PET_HYBRID_EMBEDDING_DIM ||
            dim == PET_V2_HYBRID_EMBEDDING_DIM

    fun singletonThresholdFor(dim: Int, species: PetSpecies? = null): Float = when {
        isPetV2HybridEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_V2_HYBRID_CAT_SINGLETON_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_V2_HYBRID_SINGLETON_MATCH_THRESHOLD + 0.02f
            PetSpecies.BIRD -> PET_V2_HYBRID_BIRD_SINGLETON_MATCH_THRESHOLD
            else -> PET_V2_HYBRID_SINGLETON_MATCH_THRESHOLD
        }
        isPetV2DogEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_V2_DOG_CAT_SINGLETON_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_V2_DOG_SINGLETON_MATCH_THRESHOLD + 0.02f
            PetSpecies.BIRD -> PET_V2_DOG_BIRD_SINGLETON_MATCH_THRESHOLD
            else -> PET_V2_DOG_SINGLETON_MATCH_THRESHOLD
        }
        isHybridPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_HYBRID_CAT_SINGLETON_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_HYBRID_SINGLETON_MATCH_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_HYBRID_BIRD_SINGLETON_MATCH_THRESHOLD
            else -> PET_HYBRID_SINGLETON_MATCH_THRESHOLD
        }
        isDinoBasePetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DINOV2_BASE_CAT_SINGLETON_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_DINOV2_BASE_SINGLETON_MATCH_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_DINOV2_BASE_BIRD_SINGLETON_MATCH_THRESHOLD
            else -> PET_DINOV2_BASE_SINGLETON_MATCH_THRESHOLD
        }
        isDinoPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DINOV2_CAT_SINGLETON_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_DINOV2_SINGLETON_MATCH_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_DINOV2_BIRD_SINGLETON_MATCH_THRESHOLD
            else -> PET_DINOV2_SINGLETON_MATCH_THRESHOLD
        }
        isDeepPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DEEP_CAT_SINGLETON_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_DEEP_SINGLETON_MATCH_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_DEEP_BIRD_SINGLETON_MATCH_THRESHOLD
            else -> PET_DEEP_SINGLETON_MATCH_THRESHOLD
        }
        else -> PET_SINGLETON_MATCH_THRESHOLD
    }

    fun clusterThresholdFor(dim: Int, species: PetSpecies? = null): Float = when {
        isPetV2HybridEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_V2_HYBRID_CAT_CLUSTER_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_V2_HYBRID_CLUSTER_MATCH_THRESHOLD + 0.02f
            PetSpecies.BIRD -> PET_V2_HYBRID_BIRD_CLUSTER_MATCH_THRESHOLD
            else -> PET_V2_HYBRID_CLUSTER_MATCH_THRESHOLD
        }
        isPetV2DogEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_V2_DOG_CAT_CLUSTER_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_V2_DOG_CLUSTER_MATCH_THRESHOLD + 0.02f
            PetSpecies.BIRD -> PET_V2_DOG_BIRD_CLUSTER_MATCH_THRESHOLD
            else -> PET_V2_DOG_CLUSTER_MATCH_THRESHOLD
        }
        isHybridPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_HYBRID_CAT_CLUSTER_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_HYBRID_CLUSTER_MATCH_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_HYBRID_BIRD_CLUSTER_MATCH_THRESHOLD
            else -> PET_HYBRID_CLUSTER_MATCH_THRESHOLD
        }
        isDinoBasePetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DINOV2_BASE_CAT_CLUSTER_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_DINOV2_BASE_CLUSTER_MATCH_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_DINOV2_BASE_BIRD_CLUSTER_MATCH_THRESHOLD
            else -> PET_DINOV2_BASE_CLUSTER_MATCH_THRESHOLD
        }
        isDinoPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DINOV2_CAT_CLUSTER_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_DINOV2_CLUSTER_MATCH_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_DINOV2_BIRD_CLUSTER_MATCH_THRESHOLD
            else -> PET_DINOV2_CLUSTER_MATCH_THRESHOLD
        }
        isDeepPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DEEP_CAT_CLUSTER_MATCH_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_DEEP_CLUSTER_MATCH_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_DEEP_BIRD_CLUSTER_MATCH_THRESHOLD
            else -> PET_DEEP_CLUSTER_MATCH_THRESHOLD
        }
        else -> PET_CLUSTER_MATCH_THRESHOLD
    }

    fun autoConsolidateThresholdFor(dim: Int, species: PetSpecies? = null): Float = when {
        isPetV2HybridEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_V2_HYBRID_CAT_AUTO_CONSOLIDATE_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_V2_HYBRID_AUTO_CONSOLIDATE_THRESHOLD + 0.02f
            PetSpecies.BIRD -> PET_V2_HYBRID_BIRD_AUTO_CONSOLIDATE_THRESHOLD
            else -> PET_V2_HYBRID_AUTO_CONSOLIDATE_THRESHOLD
        }
        isPetV2DogEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_V2_DOG_CAT_AUTO_CONSOLIDATE_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_V2_DOG_AUTO_CONSOLIDATE_THRESHOLD + 0.02f
            PetSpecies.BIRD -> PET_V2_DOG_BIRD_AUTO_CONSOLIDATE_THRESHOLD
            else -> PET_V2_DOG_AUTO_CONSOLIDATE_THRESHOLD
        }
        isHybridPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_HYBRID_CAT_AUTO_CONSOLIDATE_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_HYBRID_AUTO_CONSOLIDATE_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_HYBRID_BIRD_AUTO_CONSOLIDATE_THRESHOLD
            else -> PET_HYBRID_AUTO_CONSOLIDATE_THRESHOLD
        }
        isDinoBasePetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DINOV2_BASE_CAT_AUTO_CONSOLIDATE_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_DINOV2_BASE_AUTO_CONSOLIDATE_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_DINOV2_BASE_BIRD_AUTO_CONSOLIDATE_THRESHOLD
            else -> PET_DINOV2_BASE_AUTO_CONSOLIDATE_THRESHOLD
        }
        isDinoPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DINOV2_CAT_AUTO_CONSOLIDATE_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_DINOV2_AUTO_CONSOLIDATE_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_DINOV2_BIRD_AUTO_CONSOLIDATE_THRESHOLD
            else -> PET_DINOV2_AUTO_CONSOLIDATE_THRESHOLD
        }
        isDeepPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DEEP_CAT_AUTO_CONSOLIDATE_THRESHOLD
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> PET_DEEP_AUTO_CONSOLIDATE_THRESHOLD + 0.03f
            PetSpecies.BIRD -> PET_DEEP_BIRD_AUTO_CONSOLIDATE_THRESHOLD
            else -> PET_DEEP_AUTO_CONSOLIDATE_THRESHOLD
        }
        else -> PET_AUTO_CONSOLIDATE_THRESHOLD
    }

    fun suggestMergeMinThresholdFor(dim: Int, species: PetSpecies? = null): Float = when {
        isPetV2HybridEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_V2_HYBRID_CAT_SUGGEST_MERGE_MIN_THRESHOLD
            PetSpecies.BIRD -> PET_V2_HYBRID_BIRD_SUGGEST_MERGE_MIN_THRESHOLD
            else -> PET_V2_HYBRID_SUGGEST_MERGE_MIN_THRESHOLD
        }
        isPetV2DogEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_V2_DOG_CAT_SUGGEST_MERGE_MIN_THRESHOLD
            PetSpecies.BIRD -> PET_V2_DOG_BIRD_SUGGEST_MERGE_MIN_THRESHOLD
            else -> PET_V2_DOG_SUGGEST_MERGE_MIN_THRESHOLD
        }
        isHybridPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_HYBRID_CAT_SUGGEST_MERGE_MIN_THRESHOLD
            PetSpecies.BIRD -> PET_HYBRID_BIRD_SUGGEST_MERGE_MIN_THRESHOLD
            else -> PET_HYBRID_SUGGEST_MERGE_MIN_THRESHOLD
        }
        isDinoBasePetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DINOV2_BASE_CAT_SUGGEST_MERGE_MIN_THRESHOLD
            PetSpecies.BIRD -> PET_DINOV2_BASE_BIRD_SUGGEST_MERGE_MIN_THRESHOLD
            else -> PET_DINOV2_BASE_SUGGEST_MERGE_MIN_THRESHOLD
        }
        isDinoPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DINOV2_CAT_SUGGEST_MERGE_MIN_THRESHOLD
            PetSpecies.BIRD -> PET_DINOV2_BIRD_SUGGEST_MERGE_MIN_THRESHOLD
            else -> PET_DINOV2_SUGGEST_MERGE_MIN_THRESHOLD
        }
        isDeepPetEmbedding(dim) -> when (species) {
            PetSpecies.CAT -> PET_DEEP_CAT_SUGGEST_MERGE_MIN_THRESHOLD
            PetSpecies.BIRD -> PET_DEEP_BIRD_SUGGEST_MERGE_MIN_THRESHOLD
            else -> PET_DEEP_SUGGEST_MERGE_MIN_THRESHOLD
        }
        else -> PET_SUGGEST_MERGE_MIN_THRESHOLD
    }

    /** Maximum distinct pet detections accepted from a single standard photo. */
    const val MAX_PETS_PER_PHOTO: Int = 5
    /** Maximum distinct pet cutouts accepted from a verified multi-panel / sticker collage. */
    const val MAX_PETS_PER_COLLAGE: Int = 12

    private const val DOG_INDEX_START = 151
    private const val DOG_INDEX_END = 268 // 118 domestic dog breeds
    private const val CAT_INDEX_START = 281
    private const val CAT_INDEX_END = 285 // 5 domestic house-cat classes
    private const val RABBIT_INDEX_START = 330
    private const val RABBIT_INDEX_END = 332 // wood rabbit, hare, Angora
    private const val HAMSTER_INDEX = 333
    private const val GUINEA_PIG_INDEX = 338
    private val SMALL_PET_INDICES = intArrayOf(HAMSTER_INDEX /* hamster */, GUINEA_PIG_INDEX /* guinea pig */)
    private val WILD_RODENT_INDICES = intArrayOf(334 /* porcupine */, 335 /* fox squirrel */, 336 /* marmot */, 337 /* beaver */)
    private const val PARROT_INDEX_START = 87
    private const val PARROT_INDEX_END = 90 // African grey, macaw, sulphur-crested cockatoo, lorikeet
    private const val HORSE_INDEX = 339 // ImageNet sorrel horse
    private val CROCODILIAN_INDICES = intArrayOf(49 /* African crocodile */, 50 /* American alligator */)
    private val PET_REPTILE_INDICES = intArrayOf(
        // Turtles & terrapins (33..37)
        33, 34, 35, 36, 37,
        // Lizards, geckos, iguanas, chameleons, dragons (38..48)
        38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        // Snakes (52..68; strictly excludes 49..50 crocodilians & 51 triceratops dinosaur)
        52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68
    )

    /** Opt-in horse ML Kit cues (vetoed when Horses are OFF, triggers when Horses are ON). */
    private val HORSE_MLKIT_LABELS: Set<String> = setOf("horse", "pony", "foal", "equine", "stallion", "mare")
    /** Outdoor/paddock scene labels that ML Kit routinely emits on real pet horse photos. */
    internal val HORSE_PADDOCK_MLKIT_LABELS: Set<String> = setOf("pasture", "livestock", "herd", "farm animal")
    /** Opt-in reptile ML Kit cues (triggers when Reptiles & Turtles are ON). */
    private val REPTILE_MLKIT_LABELS: Set<String> = setOf(
        "reptile", "turtle", "tortoise", "terrapin", "lizard", "gecko",
        "iguana", "chameleon", "snake", "bearded dragon", "python", "boa"
    )
    private val CROCODILIAN_MLKIT_LABELS: Set<String> = setOf("crocodile", "alligator", "caiman", "crocodilian")

    /** Unmistakable wildlife / zoo / farm-livestock ML Kit cues that veto pet grouping (protects wildlife & farm photos). */
    private val WILDLIFE_VETO_MLKIT_LABELS: Set<String> = setOf(
        "lion", "tiger", "leopard", "cheetah", "jaguar", "cougar", "puma", "panther",
        "big cat", "hyena", "jackal",
        "monkey", "primate", "ape", "gorilla", "chimpanzee", "orangutan", "baboon", "macaque", "lemur",
        "bear", "panda", "elephant", "giraffe", "zebra", "rhino", "rhinoceros", "hippo", "hippopotamus",
        "cow", "cattle", "bull", "ox", "calf", "dairy cow", "livestock", "bovine", "herd", "pasture",
        "horse", "pony", "foal", "equine", "sheep", "lamb", "goat", "donkey", "mule", "llama", "alpaca",
        "pig", "swine", "hog", "boar", "wild boar", "warthog", "piglet", "sow", "suidae", "peccary",
        "miniature pig", "pot-bellied pig", "feral pig", "farm animal",
        "deer", "elk", "moose", "antelope", "gazelle", "bison", "buffalo", "camel", "kangaroo", "koala",
        "squirrel", "chipmunk", "beaver", "porcupine", "raccoon", "otter", "badger", "hedgehog",
        "red panda", "meerkat", "mongoose", "coati", "sloth", "capybara", "wombat", "wallaby",
        "skunk", "ferret", "weasel", "marten", "civet", "genet", "serval", "caracal", "ocelot", "bobcat",
        "gibbon", "sifaka", "marmoset", "tamarin", "capuchin", "langur", "tapir", "anteater", "armadillo",
        "prairie dog", "groundhog", "chinchilla",
        "bird of prey", "raptor", "songbird", "waterfowl", "seabird",
        "eagle", "hawk", "owl", "falcon", "vulture", "seagull", "gull", "pigeon", "dove",
        "sparrow", "robin", "crow", "raven", "magpie", "heron", "stork", "pelican", "toucan", "hornbill", "ostrich", "emu",
        "duck", "goose", "swan", "flamingo", "penguin", "chicken", "rooster", "hen", "turkey", "peacock"
    )

    /** Ambiguous ML Kit labels frequently fired on real Huskies, Shibas, Corgis & Maine Coons (defer to SigLIP 2 Jury when YOLO confirms a domestic pet!). */
    private val SOFT_WILDLIFE_MLKIT_LABELS: Set<String> = setOf(
        "wolf", "fox", "coyote", "dingo", "lynx", "wildcat", "wildlife", "zoo", "safari", "fauna", "wild animal"
    )

    /** ML Kit cues indicating a photo likely contains at least one pet/animal (triggers multi-box scan). */
    private val MULTI_PET_TRIGGER_MLKIT_LABELS: Set<String> = setOf(
        "dog", "puppy", "dog breed", "hound", "terrier", "retriever",
        "cat", "kitten", "feline",
        "rabbit", "bunny", "hare", "rabbits and hares",
        "hamster", "guinea pig", "rodent",
        "parrot", "macaw", "cockatoo", "parakeet", "budgie", "lovebird", "cockatiel",
        "pet", "animal", "mammal", "fur", "paw", "whiskers", "snout", "carnivore", "vertebrate"
    )

    private val DOG_CONFIRM_MLKIT_LABELS: Set<String> = setOf("dog", "puppy", "dog breed", "pet", "hound", "terrier", "retriever", "canine")
    private val CAT_CONFIRM_MLKIT_LABELS: Set<String> = setOf("cat", "kitten", "pet", "feline")
    private val EXPLICIT_DOG_MLKIT_LABELS: Set<String> = setOf("dog", "puppy", "dog breed", "hound", "terrier", "retriever", "canine")
    private val EXPLICIT_CAT_MLKIT_LABELS: Set<String> = setOf("cat", "kitten", "feline")
    private val GENERIC_MAMMAL_PET_MLKIT_LABELS: Set<String> = setOf("pet", "mammal", "fur")
    private val RABBIT_CONFIRM_MLKIT_LABELS: Set<String> = setOf("rabbit", "bunny", "hare", "rabbits and hares")
    private val GUINEA_PIG_CONFIRM_MLKIT_LABELS: Set<String> = setOf("guinea pig", "cavy", "rodent")
    private val SMALL_PET_CONFIRM_MLKIT_LABELS: Set<String> = setOf("hamster", "guinea pig", "cavy", "rodent")
    private val EXPLICIT_PET_BIRD_MLKIT_LABELS: Set<String> = setOf("parrot", "macaw", "cockatoo", "parakeet", "budgie", "cockatiel", "lovebird")
    private val BIRD_CONFIRM_MLKIT_LABELS: Set<String> = EXPLICIT_PET_BIRD_MLKIT_LABELS + setOf("pet", "bird")

    enum class PetSpecies(val entityKind: String, val displayLabel: String) {
        DOG(PersonClusterEntity.KIND_PET_DOG, "Dog"),
        CAT(PersonClusterEntity.KIND_PET_CAT, "Cat"),
        RABBIT(PersonClusterEntity.KIND_PET_RABBIT, "Rabbit"),
        GUINEA_PIG(PersonClusterEntity.KIND_PET_GUINEA_PIG, "Guinea Pig"),
        SMALL_PET(PersonClusterEntity.KIND_PET_SMALL, "Small Pet"),
        BIRD(PersonClusterEntity.KIND_PET_BIRD, "Pet Bird"),
        HORSE(PersonClusterEntity.KIND_PET_HORSE, "Horse"),
        REPTILE(PersonClusterEntity.KIND_PET_REPTILE, "Reptile");

        /** Extra companion species kept OFF by default unless the user opts in via Settings. */
        val isOptInByDefault: Boolean
            get() = this == HORSE || this == REPTILE

        /** Household mammal pets that can plausibly confuse each other on curled/angled crops (never Bird/Horse/Reptile). */
        val isConfusableDomesticMammal: Boolean
            get() = this == DOG || this == CAT || this == RABBIT || this == GUINEA_PIG || this == SMALL_PET

        companion object {
            /** Matches `UserPreferences.DEFAULT_ENABLED_PET_SPECIES` / `PersonClusterEntity.DEFAULT_ENABLED_PET_KINDS` (5 default pets). */
            val DEFAULT_ENABLED: Set<PetSpecies> = linkedSetOf(
                DOG, CAT, RABBIT, GUINEA_PIG, SMALL_PET
            )

            /** Classic 6 household species (including Pet Bird) used as backward-compatible default arg for standalone unit helpers. */
            internal val ALL_CLASSIC_DOMESTIC: Set<PetSpecies> = linkedSetOf(
                DOG, CAT, RABBIT, GUINEA_PIG, SMALL_PET, BIRD
            )

            fun fromEntityKind(kind: String?): PetSpecies? = entries.firstOrNull { it.entityKind == kind }

            fun fromEntityKinds(kinds: Set<String>): Set<PetSpecies> =
                kinds.mapNotNullTo(LinkedHashSet(kinds.size)) { fromEntityKind(it) }

            fun labelForEntityKind(kind: String): String =
                fromEntityKind(kind)?.displayLabel ?: "Pet"
        }
    }

    data class PetDetection(
        val species: PetSpecies,
        val confidence: Float
    )

    /** A localized close-up can be ambiguous between cat and dog. Only nominate the
     * crop classifier's species when the independent photo label also supports it.
     * The caller still needs a matching visual verdict before accepting a new proposal. */
    private val TOY_OR_STATUE_MLKIT_LABELS: Set<String> = setOf(
        "toy", "plush", "stuffed toy", "teddy bear", "figurine", "statue", "sculpture", "piggy bank", "doll", "ceramic"
    )

    private val UNMISTAKABLE_SWINE_OR_ZOO_MLKIT_LABELS: Set<String> = setOf(
        "pig", "hog", "swine", "boar", "wild boar", "warthog", "piglet", "sow", "suidae", "peccary",
        "miniature pig", "pot-bellied pig", "feral pig",
        "elephant", "giraffe", "zebra", "hippo", "hippopotamus", "rhino", "rhinoceros",
        "monkey", "gorilla", "chimpanzee", "orangutan"
    )

    private val FARM_LIVESTOCK_MLKIT_LABELS: Set<String> = setOf(
        "cow", "cattle", "sheep", "goat"
    )

    internal data class PetProposalGateDecision(
        val verifiedProposal: Boolean,
        val attachOnlyRescuePass: Boolean
    )

    /**
     * Pure-Kotlin monotonicity & promotion gate deciding whether a pet proposal passes as a full
     * `standardPass` (`verifiedProposal = true`) or falls back to strict `attachOnlyRescuePass`:
     *  - Promotes an overhead/person-occluded `YOLO CAT/DOG >= 0.70` crop to a full standard pet
     *    when natural-background person carving (+ `180°` check) independently confirms the exact
     *    claimed species with high SigLIP-2 margin (`DOM >= 0.65`, `claimed >= 0.45`) and zero
     *    wildlife/toy/depiction cues — even on brand-new photos before any cluster exists!
     *  - Prevents monotonicity black holes where a Jury-accepted proposal (`!vetoedByVlm`) with
     *    low raw `claimedSpeciesProb < 0.45` (e.g. `dualConfirmedIndoorPet` or `isPreFallbackAttachOnly`)
     *    previously had BOTH `verifiedProposal = false` AND `attachOnlyRescuePass = false`!
     */
    internal fun evaluatePetProposalGate(
        isPreFallbackAttachOnly: Boolean,
        hasLocalizedOrMaskedDetection: Boolean,
        acceptedByMaskedJury: Boolean,
        acceptedByNaturalBgPersonCarve: Boolean,
        portraitConfirmed: Boolean,
        vetoedByVlm: Boolean,
        resolvedMatchesClaimed: Boolean,
        resolvedDomesticProb: Float,
        resolvedClaimedProb: Float,
        resolvedReason: String?,
        yoloScore: Float,
        cropWildCleanForAttachRescue: Boolean,
        canAttachToEstablishedCluster: Boolean,
        rawClutterOrFluffyBedEligible: Boolean
    ): PetProposalGateDecision {
        val promotedByPersonCarvedJury = acceptedByNaturalBgPersonCarve &&
            !vetoedByVlm &&
            resolvedMatchesClaimed &&
            yoloScore >= 0.70f &&
            cropWildCleanForAttachRescue &&
            resolvedDomesticProb >= 0.65f &&
            resolvedClaimedProb >= 0.45f
        val verifiedProposal = promotedByPersonCarvedJury || (
            !isPreFallbackAttachOnly && (
                hasLocalizedOrMaskedDetection ||
                    acceptedByMaskedJury ||
                    (!vetoedByVlm && resolvedMatchesClaimed && (
                        resolvedClaimedProb >= 0.45f ||
                            (portraitConfirmed && resolvedReason == "accept-dual-clutter")
                        ))
                )
            )
        val attachOnlyRescuePass = !verifiedProposal &&
            canAttachToEstablishedCluster &&
            (!vetoedByVlm || rawClutterOrFluffyBedEligible)
        return PetProposalGateDecision(
            verifiedProposal = verifiedProposal,
            attachOnlyRescuePass = attachOnlyRescuePass
        )
    }

    /**
     * Pure-Kotlin dual-detector confirmation used by [SubjectVerificationJury.judgePet] so an
     * indoor/held/top-down domestic pet independently confirmed by BOTH YOLO instance segmentation
     * AND EfficientNet-Lite2 (with zero wildlife/toy/primate/rodent/small-mammal/bird cues) is
     * protected from clutter & curled-fur mimic blips (`Sloth`/`Hedgehog`/`Beaver`/`Coati`/
     * `Raccoon`/`Owl`), while real wildlife never satisfies dual-detector domestic dominance.
     */
    internal fun hasStrongDualDetectorPetConfirmation(
        species: PetSpecies,
        cocoClassId: Int?,
        semanticScore: Float,
        probs: FloatArray,
        analysis: AnimalTaxonomy.Analysis,
        hasConfirmedSameSpeciesPeer: Boolean = false
    ): Boolean {
        if (cocoClassId == null) return false
        if (analysis.humanCueMass >= 0.25f ||
            analysis.fakeFaceMass >= 0.15f ||
            analysis.hoofedOrPigMass >= 0.04f ||
            analysis.massOf(AnimalTaxonomy.Group.BEAR) >= 0.04f ||
            analysis.primateMass >= 0.03f ||
            (probs.size > 850 && probs[850] >= 0.10f)
        ) {
            return false
        }
        return when (species) {
            PetSpecies.BIRD -> {
                val birdMass = analysis.massOf(AnimalTaxonomy.Group.BIRD)
                val parrotMass = birdMass * analysis.parrotShareOfBirds
                val nonParrotBirdMass = (birdMass - parrotMass).coerceAtLeast(0f)
                cocoClassId == SemanticSegmentationEngine.COCO_CLASS_BIRD &&
                    analysis.dominant == AnimalTaxonomy.Group.BIRD &&
                    nonParrotBirdMass < 0.08f &&
                    ((semanticScore >= 0.35f && parrotMass >= 0.36f && analysis.parrotShareOfBirds >= 0.75f) ||
                        (semanticScore >= 0.22f && parrotMass >= 0.50f && analysis.parrotShareOfBirds >= 0.82f) ||
                        (hasConfirmedSameSpeciesPeer && semanticScore >= 0.22f && parrotMass >= 0.28f && analysis.parrotShareOfBirds >= 0.72f))
            }
            PetSpecies.CAT -> {
                val catMass = analysis.massOf(AnimalTaxonomy.Group.CAT)
                val bigCatMass = analysis.massOf(AnimalTaxonomy.Group.BIG_CAT)
                val lynxProb = probs.getOrNull(287)?.coerceAtLeast(0f) ?: 0f
                val nonLynxBigCat = (bigCatMass - lynxProb).coerceAtLeast(0f)
                val tabbyBleedSafe = bigCatMass < 0.20f &&
                    lynxProb < catMass * 0.25f &&
                    (nonLynxBigCat < 0.04f ||
                        (catMass >= 0.45f && nonLynxBigCat < catMass * 0.22f && nonLynxBigCat < 0.14f))
                val highYoloDominantCleanCat = semanticScore >= 0.80f &&
                    catMass >= 0.25f &&
                    catMass >= analysis.runnerUpMass * 4.0f &&
                    analysis.massOf(AnimalTaxonomy.Group.SMALL_MAMMAL) < 0.03f &&
                    analysis.massOf(AnimalTaxonomy.Group.RODENT) < 0.03f &&
                    analysis.massOf(AnimalTaxonomy.Group.BIRD) < 0.03f &&
                    analysis.wildCanineOrFoxMass < 0.03f
                // Container / background-diluted top-down indoor cat (e.g. cat sitting inside a
                // white perforated laundry basket, sink, or cardboard box where household object
                // classes like hamper/washer/strainer soak up 60–85% of ImageNet softmax while
                // domestic CAT still holds >= 75% of all animal mass with zero wildlife cues).
                val catAnimalShare = if (analysis.animalMass > 1e-4f) catMass / analysis.animalMass else 0f
                val containerDilutedDominantCleanCat = semanticScore >= 0.75f &&
                    catMass >= 0.09f &&
                    catMass >= analysis.runnerUpMass * 4.0f &&
                    catAnimalShare >= 0.75f &&
                    bigCatMass < 0.03f &&
                    analysis.massOf(AnimalTaxonomy.Group.SMALL_MAMMAL) < 0.025f &&
                    analysis.massOf(AnimalTaxonomy.Group.RODENT) < 0.025f &&
                    analysis.massOf(AnimalTaxonomy.Group.BIRD) < 0.025f &&
                    analysis.wildCanineOrFoxMass < 0.025f &&
                    analysis.massOf(AnimalTaxonomy.Group.PANDA) < 0.02f &&
                    analysis.massOf(AnimalTaxonomy.Group.ELEPHANT) < 0.02f &&
                    analysis.massOf(AnimalTaxonomy.Group.ZEBRA) < 0.02f &&
                    analysis.massOf(AnimalTaxonomy.Group.REPTILE) < 0.04f &&
                    analysis.fakeFaceMass < 0.10f &&
                    (probs.size <= 850 || probs[850] < 0.08f)
                cocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT &&
                    analysis.dominant == AnimalTaxonomy.Group.CAT &&
                    tabbyBleedSafe &&
                    ((semanticScore >= 0.55f && catMass >= 0.42f) ||
                        highYoloDominantCleanCat ||
                        containerDilutedDominantCleanCat)
            }
            PetSpecies.DOG -> {
                val dogMass = analysis.massOf(AnimalTaxonomy.Group.DOG)
                val highYoloDominantCleanDog = semanticScore >= 0.80f &&
                    dogMass >= 0.28f &&
                    dogMass >= analysis.runnerUpMass * 4.0f &&
                    analysis.massOf(AnimalTaxonomy.Group.SMALL_MAMMAL) < 0.03f &&
                    analysis.massOf(AnimalTaxonomy.Group.RODENT) < 0.03f &&
                    analysis.massOf(AnimalTaxonomy.Group.BIRD) < 0.03f
                val dogAnimalShare = if (analysis.animalMass > 1e-4f) dogMass / analysis.animalMass else 0f
                val containerDilutedDominantCleanDog = semanticScore >= 0.75f &&
                    dogMass >= 0.12f &&
                    dogMass >= analysis.runnerUpMass * 4.0f &&
                    dogAnimalShare >= 0.75f &&
                    analysis.massOf(AnimalTaxonomy.Group.BIG_CAT) < 0.03f &&
                    analysis.massOf(AnimalTaxonomy.Group.SMALL_MAMMAL) < 0.025f &&
                    analysis.massOf(AnimalTaxonomy.Group.RODENT) < 0.025f &&
                    analysis.massOf(AnimalTaxonomy.Group.BIRD) < 0.025f &&
                    analysis.wildCanineOrFoxMass < 0.025f &&
                    analysis.massOf(AnimalTaxonomy.Group.PANDA) < 0.02f &&
                    analysis.massOf(AnimalTaxonomy.Group.ELEPHANT) < 0.02f &&
                    analysis.massOf(AnimalTaxonomy.Group.ZEBRA) < 0.02f &&
                    analysis.massOf(AnimalTaxonomy.Group.REPTILE) < 0.04f &&
                    analysis.fakeFaceMass < 0.10f &&
                    (probs.size <= 850 || probs[850] < 0.08f)
                cocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG &&
                    analysis.dominant == AnimalTaxonomy.Group.DOG &&
                    analysis.wildCanineOrFoxMass < 0.05f &&
                    ((semanticScore >= 0.55f && dogMass >= 0.45f) ||
                        highYoloDominantCleanDog ||
                        containerDilutedDominantCleanDog)
            }
            PetSpecies.RABBIT,
            PetSpecies.GUINEA_PIG,
            PetSpecies.SMALL_PET,
            PetSpecies.REPTILE -> false
            PetSpecies.HORSE -> {
                cocoClassId == SemanticSegmentationEngine.COCO_CLASS_HORSE &&
                    semanticScore >= 0.60f &&
                    analysis.massOf(AnimalTaxonomy.Group.ZEBRA) < 0.04f &&
                    analysis.massOf(AnimalTaxonomy.Group.DOG) < 0.25f &&
                    analysis.massOf(AnimalTaxonomy.Group.CAT) < 0.25f
            }
        }
    }

    internal fun dualConfirmedIndoorPetProposal(
        crop: AnimalTaxonomy.Analysis,
        labels: List<Pair<String, Float>>,
        cocoClass: Int,
        score: Float
    ): PetDetection? {
        if (cocoClass != SemanticSegmentationEngine.COCO_CLASS_CAT &&
            cocoClass != SemanticSegmentationEngine.COCO_CLASS_DOG
        ) return null
        // Strict wildlife/livestock/toy/human guards: only fires on clean indoor/cozy cat/dog crops
        // that go straight into SigLIP-2 Pet Jury for independent visual verification!
        if (crop.humanCueMass >= 0.25f || crop.fakeFaceMass >= 0.10f || crop.primateMass >= 0.08f ||
            crop.pigMass >= 0.03f || crop.hoofedOrPigMass >= 0.06f || crop.piggyBankProb >= 0.10f ||
            crop.massOf(AnimalTaxonomy.Group.HORSE) >= 0.04f ||
            crop.massOf(AnimalTaxonomy.Group.SMALL_MAMMAL) >= 0.06f ||
            crop.massOf(AnimalTaxonomy.Group.PANDA) >= 0.04f ||
            crop.massOf(AnimalTaxonomy.Group.ELEPHANT) >= 0.04f ||
            crop.massOf(AnimalTaxonomy.Group.ZEBRA) >= 0.04f ||
            crop.massOf(AnimalTaxonomy.Group.MARINE_MAMMAL) >= 0.04f ||
            crop.massOf(AnimalTaxonomy.Group.BIG_CAT) >= 0.06f ||
            crop.massOf(AnimalTaxonomy.Group.BEAR) >= 0.05f ||
            crop.massOf(AnimalTaxonomy.Group.BIRD) >= 0.08f ||
            crop.massOf(AnimalTaxonomy.Group.REPTILE) >= 0.06f ||
            crop.wildCanineOrFoxMass >= 0.20f
        ) return null
        if (labels.any { (label, confidence) ->
                val low = label.trim().lowercase(java.util.Locale.US)
                (low in WILDLIFE_VETO_MLKIT_LABELS && confidence >= 0.45f) ||
                    (low in TOY_OR_STATUE_MLKIT_LABELS && confidence >= 0.45f) ||
                    (low in setOf("insect", "invertebrate", "arthropod", "crocodile", "lizard", "snake", "cartoon", "drawing", "illustration", "poster") && confidence >= 0.45f)
            }
        ) return null
        fun mlMax(vararg names: String): Float {
            var best = 0f
            for ((lbl, conf) in labels) {
                val low = lbl.trim().lowercase(java.util.Locale.US)
                if (names.any { it == low } && conf > best) best = conf
            }
            return best
        }
        return when (cocoClass) {
            SemanticSegmentationEngine.COCO_CLASS_CAT -> {
                val mlCat = mlMax("cat", "kitten")
                val mlSupport = mlMax("pet", "fur")
                if (score >= 0.55f && mlCat >= 0.90f && mlSupport >= 0.65f) {
                    PetDetection(PetSpecies.CAT, minOf(score, mlCat))
                } else null
            }
            SemanticSegmentationEngine.COCO_CLASS_DOG -> {
                val mlDog = mlMax("dog", "puppy")
                val mlSupport = mlMax("pet", "fur", "ear")
                if (score >= 0.50f && mlDog >= 0.85f &&
                    (mlSupport >= 0.70f || crop.massOf(AnimalTaxonomy.Group.DOG) >= 0.08f)
                ) {
                    PetDetection(PetSpecies.DOG, minOf(score, mlDog))
                } else null
            }
            else -> null
        }
    }

    internal fun closeUpProposal(
        crop: AnimalTaxonomy.Analysis,
        labels: List<Pair<String, Float>>,
        area: Float,
        cocoClass: Int,
        score: Float
    ): PetDetection? {
        if (area < 0.50f || score < 0.50f ||
            (cocoClass != SemanticSegmentationEngine.COCO_CLASS_DOG && cocoClass != SemanticSegmentationEngine.COCO_CLASS_CAT) ||
            crop.humanCueMass >= 0.20f || crop.fakeFaceMass >= 0.10f || crop.primateMass >= 0.15f ||
            crop.pigMass >= 0.03f || crop.hoofedOrPigMass >= 0.05f || crop.piggyBankProb >= 0.12f ||
            crop.massOf(AnimalTaxonomy.Group.HORSE) >= 0.04f ||
            crop.massOf(AnimalTaxonomy.Group.SMALL_MAMMAL) >= 0.06f ||
            crop.massOf(AnimalTaxonomy.Group.PANDA) >= 0.04f ||
            crop.massOf(AnimalTaxonomy.Group.ELEPHANT) >= 0.04f ||
            crop.massOf(AnimalTaxonomy.Group.ZEBRA) >= 0.04f ||
            crop.massOf(AnimalTaxonomy.Group.MARINE_MAMMAL) >= 0.04f ||
            crop.wildCanineOrFoxMass >= 0.10f ||
            crop.massOf(AnimalTaxonomy.Group.BIG_CAT) >= 0.10f ||
            crop.massOf(AnimalTaxonomy.Group.BEAR) >= 0.05f ||
            crop.dominantMass < 0.22f || crop.dominantMass < crop.runnerUpMass * 1.5f
        ) return null
        if (labels.any { (label, confidence) ->
                val low = label.trim().lowercase(java.util.Locale.US)
                (low in WILDLIFE_VETO_MLKIT_LABELS && confidence >= 0.48f) ||
                    (low in TOY_OR_STATUE_MLKIT_LABELS && confidence >= 0.45f)
            }) return null
        val species = when (crop.dominant) {
            AnimalTaxonomy.Group.DOG -> PetSpecies.DOG
            AnimalTaxonomy.Group.CAT -> PetSpecies.CAT
            else -> return null
        }
        if (labels.none { (label, confidence) ->
                label.trim().equals(species.displayLabel, ignoreCase = true) && confidence >= 0.80f
            }) return null
        return PetDetection(species, minOf(score, crop.dominantMass))
    }

    /**
     * Normalized `[0..1]` region proposal for localized pet detection.
     * `fromObjectDetector = true` indicates a tight bounding box from ML Kit Object Detection
     * (preferred over wide tile crops during NMS when confidence is similar).
     */
    data class PetProposalRegion(
        val box: PersonMemoryEngine.FaceBox,
        val fromObjectDetector: Boolean = false,
        val fromSemanticMask: Boolean = false
    )

    data class PhotoPetForAssignment(
        val petIndex: Int,
        val species: PetSpecies,
        val embedding: FloatArray,
        val qualityScore: Float = 0.7f,
        val context: FaceClusteringEngine.PhotoMatchContext = FaceClusteringEngine.PhotoMatchContext(),
        val forbiddenPersonIds: Set<String> = emptySet()
    )

    /**
     * Returns true when a photo has enough animal/pet evidence to warrant running multi-object
     * localization & crop classification. Landscapes, food, documents, and pure-human portraits
     * return false immediately with zero extra compute!
     */
    fun shouldRunMultiPetLocalization(
        wholeAnimal: AnimalTaxonomy.Analysis?,
        rawMlLabels: List<Pair<String, Float>>,
        humanFaceCount: Int = 0,
        hasSemanticAnimals: Boolean = false,
        enabledSpecies: Set<PetSpecies> = PetSpecies.ALL_CLASSIC_DOMESTIC
    ): Boolean {
        if (enabledSpecies.isEmpty()) return false
        val allowHorse = PetSpecies.HORSE in enabledSpecies
        val allowReptile = PetSpecies.REPTILE in enabledSpecies
        // When YOLO11-seg already localized a COCO cat/dog/bird/horse, ALWAYS allow per-crop verification
        // (prevents a dog at a park with ducks/horses or a Shiba labeled "Fox" from being skipped!).
        if (hasSemanticAnimals) return true
        val lowerMl = rawMlLabels.map { it.first.trim().lowercase(Locale.US) to it.second }
        val hasHorseCue = allowHorse && (
            lowerMl.any { (lbl, conf) -> conf >= 0.38f && lbl in HORSE_MLKIT_LABELS } ||
                (wholeAnimal?.massOf(AnimalTaxonomy.Group.HORSE) ?: 0f) >= 0.15f
            )
        // Fast skip on unmistakable wildlife/zoo scenes (allow paddock/pasture labels on explicit horse photos)
        if (lowerMl.any { (lbl, conf) ->
                conf >= 0.55f &&
                    !(allowHorse && lbl in HORSE_MLKIT_LABELS) &&
                    !(hasHorseCue && lbl in HORSE_PADDOCK_MLKIT_LABELS) &&
                    (lbl in WILDLIFE_VETO_MLKIT_LABELS || lbl in SOFT_WILDLIFE_MLKIT_LABELS)
            }
        ) {
            return false
        }
        // Fast skip unmistakable insect/invertebrate macro scenes when no domestic pet ML cue exists
        val hasStrongInsectCue = lowerMl.any { (lbl, conf) ->
            conf >= 0.60f && lbl in setOf("insect", "invertebrate", "arthropod", "butterfly", "spider", "beetle", "bee")
        }
        val hasExplicitDomesticMlCue = lowerMl.any { (lbl, conf) ->
            conf >= 0.38f && (
                lbl in MULTI_PET_TRIGGER_MLKIT_LABELS ||
                    (allowHorse && lbl in HORSE_MLKIT_LABELS) ||
                    (allowReptile && lbl in REPTILE_MLKIT_LABELS)
                )
        }
        if (hasStrongInsectCue && !hasExplicitDomesticMlCue) {
            return false
        }
        if (hasExplicitDomesticMlCue) {
            return true
        }
        // Sum ONLY ImageNet mass from enabled domestic pet groups so wild birds, insects, fish,
        // reptiles, underwater scenes, and zoo wildlife never waste 3-5 multi-crop evaluations!
        val enabledPetMass = if (wholeAnimal == null) 0f else {
            var m = 0f
            if (PetSpecies.DOG in enabledSpecies) m += wholeAnimal.massOf(AnimalTaxonomy.Group.DOG)
            if (PetSpecies.CAT in enabledSpecies) m += wholeAnimal.massOf(AnimalTaxonomy.Group.CAT)
            if (PetSpecies.RABBIT in enabledSpecies) m += wholeAnimal.massOf(AnimalTaxonomy.Group.RABBIT)
            if (PetSpecies.GUINEA_PIG in enabledSpecies || PetSpecies.SMALL_PET in enabledSpecies) {
                m += wholeAnimal.massOf(AnimalTaxonomy.Group.RODENT)
            }
            if (PetSpecies.BIRD in enabledSpecies) m += wholeAnimal.massOf(AnimalTaxonomy.Group.BIRD)
            if (allowHorse) m += wholeAnimal.massOf(AnimalTaxonomy.Group.HORSE)
            if (allowReptile) m += wholeAnimal.massOf(AnimalTaxonomy.Group.REPTILE)
            // Keep minor confusable furry mammal bleed (e.g. Husky/Shiba/fluffy cat) when at least
            // 4% enabled domestic mass already exists.
            if (m >= 0.04f && (PetSpecies.DOG in enabledSpecies || PetSpecies.CAT in enabledSpecies ||
                    PetSpecies.RABBIT in enabledSpecies || PetSpecies.GUINEA_PIG in enabledSpecies ||
                    PetSpecies.SMALL_PET in enabledSpecies)
            ) {
                m += wholeAnimal.wildCanineOrFoxMass * 0.5f + wholeAnimal.massOf(AnimalTaxonomy.Group.SMALL_MAMMAL) * 0.5f
            }
            m
        }
        if (enabledPetMass >= 0.12f) return true
        // When people are in the photo with zero YOLO animal boxes and no ML Kit pet cue, require
        // >= 0.10 enabled pet mass (or >= 0.07 for non-COCO rabbits/rodents, which YOLO lacks) so
        // beach/outdoor clothing doesn't trigger 5+ wasted multi-crop pet evaluations!
        val nonCocoSmallPetMass = if (wholeAnimal == null) 0f else {
            (if (PetSpecies.RABBIT in enabledSpecies) wholeAnimal.massOf(AnimalTaxonomy.Group.RABBIT) else 0f) +
                (if (PetSpecies.GUINEA_PIG in enabledSpecies || PetSpecies.SMALL_PET in enabledSpecies) {
                    wholeAnimal.massOf(AnimalTaxonomy.Group.RODENT)
                } else 0f)
        }
        if (humanFaceCount >= 1 && (enabledPetMass >= 0.10f || nonCocoSmallPetMass >= 0.07f)) return true
        return false
    }

    /**
     * Builds deduplicated candidate boxes for multi-pet localization by combining:
     *  1. Tight ML Kit Object Detection boxes (excluding boxes that are strictly a detected human face),
     *  2. Overlapping split/quadrant proposals when multiple animals or mixed human+pet scenes could
     *     have been merged into a single object box, and
     *  3. A whole/center square fallback when no object box fired.
     */
    fun computePetCandidateRegions(
        imageWidth: Int,
        imageHeight: Int,
        mlKitObjectBoxes: List<PersonMemoryEngine.FaceBox>,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList(),
        wholeAnimal: AnimalTaxonomy.Analysis? = null,
        maxProposals: Int = 9,
        semanticAnimalBoxes: List<PersonMemoryEngine.FaceBox> = emptyList(),
        enabledSpecies: Set<PetSpecies> = PetSpecies.DEFAULT_ENABLED
    ): List<PetProposalRegion> {
        if (imageWidth < 64 || imageHeight < 64) return emptyList()
        val proposals = ArrayList<PetProposalRegion>(maxProposals + 4)

        fun isPureHumanFaceBox(box: PersonMemoryEngine.FaceBox): Boolean {
            if (humanFaceBoxes.isEmpty()) return false
            val boxArea = box.area.coerceAtLeast(1e-6f)
            return humanFaceBoxes.any { face ->
                val iou = PersonMemoryEngine.computeIoU(box, face)
                val inter = computeIntersectionArea(box, face)
                iou >= 0.42f || (inter / boxArea >= 0.58f && boxArea <= face.area * 2.2f)
            }
        }

        fun swallowsHumanFace(box: PersonMemoryEngine.FaceBox): Boolean {
            if (humanFaceBoxes.isEmpty()) return false
            return humanFaceBoxes.any { face ->
                PersonMemoryEngine.containsPoint(box, face.centerX, face.centerY) ||
                    (computeIntersectionArea(box, face) / face.area.coerceAtLeast(1e-6f)) >= 0.50f
            }
        }

        fun expandAndClamp(box: PersonMemoryEngine.FaceBox, padFraction: Float = 0.08f): PersonMemoryEngine.FaceBox {
            val w = (box.right - box.left).coerceAtLeast(0.01f)
            val h = (box.bottom - box.top).coerceAtLeast(0.01f)
            val padX = w * padFraction
            val padY = h * padFraction
            return PersonMemoryEngine.FaceBox(
                left = (box.left - padX).coerceIn(0f, 1f),
                top = (box.top - padY).coerceIn(0f, 1f),
                right = (box.right + padX).coerceIn(0f, 1f),
                bottom = (box.bottom + padY).coerceIn(0f, 1f)
            )
        }

        fun addIfNovel(region: PetProposalRegion) {
            val b = region.box
            val w = b.right - b.left
            val h = b.bottom - b.top
            if (w < 0.06f || h < 0.06f) return
            if (isPureHumanFaceBox(b)) return
            if (proposals.any { PersonMemoryEngine.computeIoU(it.box, b) >= 0.78f }) return
            proposals.add(region)
        }

        // 0. Pixel-tight semantic animal masks FIRST (allow full-frame close-up pet portraits up to 100%!)
        for (semBox in semanticAnimalBoxes) {
            addIfNovel(PetProposalRegion(semBox, fromObjectDetector = true, fromSemanticMask = true))
        }

        // 1. Tight ML Kit Object Detection boxes (skip loose owner+pet, duplicate semantic masks, or merged multi-pet boxes!)
        for (rawBox in mlKitObjectBoxes) {
            val w = rawBox.right - rawBox.left
            val h = rawBox.bottom - rawBox.top
            val rawArea = (w * h).coerceAtLeast(1e-6f)
            // Skip whole-frame boxes (> 88% of entire photo) here — handled by split/fallback logic below
            if (rawArea > 0.86f) continue
            if (semanticAnimalBoxes.isNotEmpty()) {
                val coveredSemanticCount = semanticAnimalBoxes.count { sb ->
                    computeIntersectionArea(rawBox, sb) / sb.area.coerceAtLeast(1e-6f) >= 0.50f
                }
                if (coveredSemanticCount >= 2) continue
                val duplicatesSemanticPet = semanticAnimalBoxes.any { sb ->
                    PersonMemoryEngine.computeIoU(rawBox, sb) >= 0.72f ||
                        (computeIntersectionArea(rawBox, sb) / min(rawArea, sb.area.coerceAtLeast(1e-6f)) >= 0.88f &&
                            rawArea <= sb.area * 1.35f)
                }
                if (duplicatesSemanticPet) continue
                if (swallowsHumanFace(rawBox)) {
                    val containsSemanticPet = semanticAnimalBoxes.any { sb ->
                        computeIntersectionArea(rawBox, sb) / sb.area.coerceAtLeast(1e-6f) >= 0.55f
                    }
                    if (containsSemanticPet) continue
                }
            }
            addIfNovel(PetProposalRegion(expandAndClamp(rawBox, 0.08f), fromObjectDetector = true))
        }

        // 2. When <= 1 tight object box was found (e.g., two cuddling cats/bunnies merged into one box,
        //    or ML Kit missed a pet beside a person), OR when non-COCO domestic pets (rabbits / guinea
        //    pigs / hamsters, which have no YOLO COCO class!) are present in the scene, add smart
        //    overlapping halves/quadrants + portrait center focus so center-frame bunnies never get missed!
        val distinctDomesticGroups = if (wholeAnimal == null) 0 else {
            var count = 0
            if (wholeAnimal.massOf(AnimalTaxonomy.Group.DOG) >= 0.12f) count++
            if (wholeAnimal.massOf(AnimalTaxonomy.Group.CAT) >= 0.12f) count++
            if (wholeAnimal.massOf(AnimalTaxonomy.Group.BIRD) >= 0.12f) count++
            if (wholeAnimal.massOf(AnimalTaxonomy.Group.RABBIT) >= 0.12f) count++
            if (wholeAnimal.massOf(AnimalTaxonomy.Group.RODENT) >= 0.12f) count++
            count
        }
        val hasMixedAnimalMass = wholeAnimal != null &&
            ((semanticAnimalBoxes.isEmpty() && wholeAnimal.runnerUpMass >= 0.07f) ||
                distinctDomesticGroups >= 2)
        val hasNonCocoPetCue = wholeAnimal != null && (
            wholeAnimal.massOf(AnimalTaxonomy.Group.RABBIT) >= 0.08f ||
                wholeAnimal.massOf(AnimalTaxonomy.Group.RODENT) >= 0.08f ||
                (PetSpecies.REPTILE in enabledSpecies && wholeAnimal.massOf(AnimalTaxonomy.Group.REPTILE) >= 0.08f)
            )
        val hasWeakUnlocalizedSignal = semanticAnimalBoxes.isEmpty() &&
            mlKitObjectBoxes.isNotEmpty() &&
            !hasMixedAnimalMass &&
            !hasNonCocoPetCue &&
            wholeAnimal != null &&
            wholeAnimal.animalMass < 0.18f
        val needSplitRegions = (!hasWeakUnlocalizedSignal &&
            proposals.size <= 1 && (semanticAnimalBoxes.isEmpty() || proposals.isEmpty())) ||
            hasMixedAnimalMass ||
            hasNonCocoPetCue ||
            (humanFaceBoxes.isNotEmpty() && proposals.isEmpty())
        if (needSplitRegions) {
            val aspect = imageWidth.toFloat() / imageHeight.toFloat().coerceAtLeast(1f)
            if (aspect >= 1.15f) {
                // Landscape: left half, right half, center square
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0f, 0.04f, 0.58f, 0.98f)))
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0.42f, 0.04f, 1f, 0.98f)))
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0.20f, 0.08f, 0.80f, 0.96f)))
            } else if (aspect <= 0.87f) {
                // Portrait: center focus (catches center-frame rabbits/pets straddling y=0.5!) +
                // top/bottom/quadrant overlapping regions
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0.14f, 0.16f, 0.86f, 0.76f)))
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0.03f, 0f, 0.97f, 0.58f)))
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0.03f, 0.42f, 0.97f, 1f)))
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0f, 0.35f, 0.56f, 0.98f)))
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0.44f, 0.35f, 1f, 0.98f)))
            } else {
                // Near-square: left/right + center + lower half
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0.16f, 0.14f, 0.84f, 0.82f)))
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0f, 0.08f, 0.56f, 0.96f)))
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0.44f, 0.08f, 1f, 0.96f)))
                addIfNovel(PetProposalRegion(PersonMemoryEngine.FaceBox(0.10f, 0.40f, 0.90f, 1f)))
            }
        }

        return proposals.take(maxProposals)
    }

    /**
     * Generates tight human-avoiding sub-windows inside an oversized non-semantic fallback box
     * (`area >= 0.28f`) so a camouflaged parrot or non-COCO pet never saves a giant half-photo
     * bounding box spanning sky, palm trees, and a person's head!
     */
    fun computeRefinementSubWindows(
        giantBox: PersonMemoryEngine.FaceBox,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox> = emptyList()
    ): List<PersonMemoryEngine.FaceBox> {
        if (!giantBox.isValidBox || giantBox.area < 0.26f) return emptyList()
        val w = giantBox.width
        val h = giantBox.height
        val windows = ArrayList<PersonMemoryEngine.FaceBox>(8)
        fun addSub(l: Float, t: Float, r: Float, b: Float) {
            val box = PersonMemoryEngine.FaceBox(
                left = l.coerceIn(giantBox.left, giantBox.right),
                top = t.coerceIn(giantBox.top, giantBox.bottom),
                right = r.coerceIn(giantBox.left, giantBox.right),
                bottom = b.coerceIn(giantBox.top, giantBox.bottom)
            )
            if (!box.isValidBox || box.width < 0.14f || box.height < 0.14f) return
            if (box.area >= giantBox.area * 0.72f) return
            val swallowsHuman = humanFaceBoxes.any { hf ->
                hf.isValidBox &&
                    (PersonMemoryEngine.containsPoint(box, hf.centerX, hf.centerY) ||
                        computeIntersectionArea(box, hf) / hf.area.coerceAtLeast(1e-6f) >= 0.45f)
            }
            if (swallowsHuman) return
            if (windows.any { PersonMemoryEngine.computeIoU(it, box) >= 0.72f }) return
            windows.add(box)
        }

        // Overlapping 2×2 + vertical/horizontal strips inside giantBox
        val halfW = w * 0.54f
        val halfH = h * 0.56f
        addSub(giantBox.left, giantBox.top, giantBox.left + halfW, giantBox.top + halfH)
        addSub(giantBox.right - halfW, giantBox.top, giantBox.right, giantBox.top + halfH)
        addSub(giantBox.left, giantBox.bottom - halfH, giantBox.left + halfW, giantBox.bottom)
        addSub(giantBox.right - halfW, giantBox.bottom - halfH, giantBox.right, giantBox.bottom)
        // Full-height left / right non-human strips (great for vertical shoulder parrots!)
        addSub(giantBox.left, giantBox.top + h * 0.12f, giantBox.left + w * 0.48f, giantBox.bottom)
        addSub(giantBox.right - w * 0.48f, giantBox.top + h * 0.12f, giantBox.right, giantBox.bottom)
        // Center focus window
        addSub(giantBox.left + w * 0.22f, giantBox.top + h * 0.22f, giantBox.right - w * 0.22f, giantBox.bottom - h * 0.22f)
        return windows
    }

    /**
     * NMS deduplication for multi-pet detections in one photo:
     * collapses overlapping proposals of the SAME pet (preferring tighter, higher-confidence boxes)
     * while preserving multiple adjacent pets (e.g., two bunnies or dog + cat sitting side-by-side).
     */
    fun <T> deduplicatePetDetections(
        items: List<T>,
        boxOf: (T) -> PersonMemoryEngine.FaceBox,
        speciesOf: (T) -> PetSpecies,
        scoreOf: (T) -> Float,
        maxKeep: Int = MAX_PETS_PER_PHOTO,
        maskIoUProvider: ((T, T) -> Float?)? = null,
        maskContainmentProvider: ((T, T) -> Float?)? = null,
        isSemanticMaskOf: ((T) -> Boolean)? = null
    ): List<T> {
        if (items.size <= 1) return items
        val filteredItems = if (isSemanticMaskOf != null) {
            val semanticBoxes = items.filter(isSemanticMaskOf).map(boxOf)
            if (semanticBoxes.size >= 2) {
                items.filter { item ->
                    if (isSemanticMaskOf(item)) return@filter true
                    val b = boxOf(item)
                    val coveredCount = semanticBoxes.count { sb ->
                        computeIntersectionArea(b, sb) / sb.area.coerceAtLeast(1e-6f) >= 0.50f
                    }
                    coveredCount < 2
                }
            } else {
                items
            }
        } else {
            items
        }
        val sorted = filteredItems.sortedByDescending(scoreOf)
        val kept = ArrayList<T>(min(sorted.size, maxKeep))
        for (cand in sorted) {
            val candBox = boxOf(cand)
            val candSpecies = speciesOf(cand)
            val candArea = candBox.area.coerceAtLeast(1e-6f)
            val isDuplicate = kept.any { existing ->
                val exBox = boxOf(existing)
                val iou = PersonMemoryEngine.computeIoU(candBox, exBox)
                val inter = computeIntersectionArea(candBox, exBox)
                val minArea = min(candArea, exBox.area.coerceAtLeast(1e-6f))
                val containment = inter / minArea
                // When BOTH detections have pixel-accurate YOLO instance masks, trust their actual
                // mask IoU + mask containment so overlapping/cuddling pets survive while same-species
                // head-only sub-parts inside a full-body box collapse cleanly!
                val maskIou = if (maskIoUProvider != null && (iou >= 0.20f || containment >= 0.65f)) {
                    maskIoUProvider(cand, existing)
                } else null
                if (maskIou != null) {
                    val maskCont = maskContainmentProvider?.invoke(cand, existing) ?: 0f
                    val sameSpecies = candSpecies == speciesOf(existing)
                    return@any maskIou >= 0.45f ||
                        iou >= 0.78f ||
                        (sameSpecies && maskCont >= 0.72f && containment >= 0.65f)
                }
                val existingSpecies = speciesOf(existing)
                val sameFamilyPair = existingSpecies == candSpecies ||
                    (existingSpecies in setOf(PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET) &&
                        candSpecies in setOf(PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET)) ||
                    (existingSpecies in setOf(PetSpecies.CAT, PetSpecies.DOG) &&
                        candSpecies in setOf(PetSpecies.CAT, PetSpecies.DOG))
                val bothDomesticMammals = existingSpecies.isConfusableDomesticMammal && candSpecies.isConfusableDomesticMammal
                if (iou >= 0.40f || (sameFamilyPair && iou >= 0.32f) || (bothDomesticMammals && iou >= 0.35f)) return@any true
                // Same or confusable species (e.g. Guinea Pig vs Rabbit, Cat vs Dog, or a non-semantic
                // split-tile Guinea Pig sitting directly on top of a Cat) with high containment means
                // two overlapping boxes on the EXACT same animal!
                when {
                    sameFamilyPair -> containment >= 0.62f
                    bothDomesticMammals -> containment >= 0.68f
                    else -> containment >= 0.80f
                }
            }
            if (!isDuplicate) {
                kept.add(cand)
                if (kept.size >= maxKeep) break
            }
        }
        return kept
    }

    /**
     * Pure-Kotlin portrait & cover quality scorer for detected pets: prefers sharp, well-centered,
     * unclipped pet portraits over edge-cropped, blurry, or extreme-sliver shots so pet profile
     * covers and Best Shots consistently showcase crisp framing.
     */
    fun computePetPortraitQualityScore(
        confidence: Float,
        box: PersonMemoryEngine.FaceBox,
        fromObjectDetector: Boolean,
        fromSemanticMask: Boolean = false,
        sharpnessScore: Float = 16f
    ): Float {
        var score = confidence.coerceIn(0.25f, 0.96f)
        if (fromObjectDetector) score += 0.05f
        if (fromSemanticMask) score += 0.04f

        if (box.isValidBox) {
            val area = box.area.coerceIn(0f, 1f)
            // Sweet-spot portrait size (7%..68% of frame) beats tiny specks or ultra-tight fur macro
            val sizeBonus = when {
                area in 0.07f..0.68f -> 0.06f
                area in 0.03f..0.82f -> 0.02f
                else -> -0.05f
            }
            score += sizeBonus

            // Prefer centered subjects slightly over corner-tucked detections
            val centerDist = sqrt(
                (box.centerX - 0.5f) * (box.centerX - 0.5f) +
                    (box.centerY - 0.5f) * (box.centerY - 0.5f)
            )
            score += ((0.35f - centerDist).coerceIn(-0.15f, 0.25f) * 0.16f)

            // Gently penalize edge-clipped shots where part of the pet is cut off by frame borders
            var clippedEdges = 0
            if (box.left <= 0.015f) clippedEdges++
            if (box.right >= 0.985f) clippedEdges++
            if (box.top <= 0.015f) clippedEdges++
            if (box.bottom >= 0.985f) clippedEdges++
            score -= (clippedEdges * 0.045f).coerceAtMost(0.12f)

            // Penalize extreme sliver boxes (often tail/ear/leg peeking in from frame edge)
            val aspect = box.width / box.height.coerceAtLeast(1e-4f)
            if (aspect < 0.38f || aspect > 2.65f) {
                score -= 0.08f
            }
        }

        // Fold in sharpness so crisp portraits outrank motion-blurred frames
        if (sharpnessScore.isFinite()) {
            val sharpDelta = when {
                sharpnessScore >= 18f -> 0.05f
                sharpnessScore >= 10f -> 0.02f
                sharpnessScore < 4.5f -> -0.09f
                else -> -0.03f
            }
            score += sharpDelta
        }

        return score.coerceIn(0.30f, 1.0f)
    }

    internal fun computeIntersectionArea(a: PersonMemoryEngine.FaceBox, b: PersonMemoryEngine.FaceBox): Float {
        val ix1 = max(a.left, b.left)
        val iy1 = max(a.top, b.top)
        val ix2 = min(a.right, b.right)
        val iy2 = min(a.bottom, b.bottom)
        if (ix2 <= ix1 || iy2 <= iy1) return 0f
        return (ix2 - ix1) * (iy2 - iy1)
    }

    /**
     * Guards against non-pet livestock/wildlife whole-photo scenes (pigs, boars, cows, bears,
     * elephants, zebras, big cats) leaking a cropped head/ear as a domestic pet.
     */
    internal fun passesWildOrLivestockScenePetCheck(
        species: PetSpecies,
        scene: AnimalTaxonomy.Analysis?,
        crop: AnimalTaxonomy.Analysis,
        semanticCocoClassId: Int?,
        semanticScore: Float,
        verdict: SubjectVerificationJury.PetVerdict?
    ): Boolean {
        if (scene == null) return true
        val isWildOrLivestockScene = scene.pigMass >= 0.18f ||
            scene.hoofedOrPigMass >= 0.25f ||
            scene.massOf(AnimalTaxonomy.Group.BEAR) >= 0.22f ||
            scene.massOf(AnimalTaxonomy.Group.ELEPHANT) >= 0.22f ||
            scene.massOf(AnimalTaxonomy.Group.ZEBRA) >= 0.22f ||
            scene.massOf(AnimalTaxonomy.Group.BIG_CAT) >= 0.22f
        if (!isWildOrLivestockScene) return true
        if (species == PetSpecies.HORSE && scene.pigMass < 0.12f) {
            return crop.pigMass < 0.02f &&
                semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_HORSE &&
                (verdict == null || !verdict.reject)
        }
        if (species == PetSpecies.BIRD) return true
        if (crop.pigMass >= 0.02f || crop.hoofedOrPigMass >= 0.03f) return false
        val (group, cocoClass, concept) = when (species) {
            PetSpecies.DOG -> Triple(AnimalTaxonomy.Group.DOG, SemanticSegmentationEngine.COCO_CLASS_DOG, SubjectVerificationJury.PetConcept.DOG)
            PetSpecies.CAT -> Triple(AnimalTaxonomy.Group.CAT, SemanticSegmentationEngine.COCO_CLASS_CAT, SubjectVerificationJury.PetConcept.CAT)
            PetSpecies.RABBIT -> Triple(AnimalTaxonomy.Group.RABBIT, null, SubjectVerificationJury.PetConcept.RABBIT)
            PetSpecies.GUINEA_PIG -> Triple(AnimalTaxonomy.Group.RODENT, null, SubjectVerificationJury.PetConcept.GUINEA_PIG)
            PetSpecies.SMALL_PET -> Triple(AnimalTaxonomy.Group.RODENT, null, SubjectVerificationJury.PetConcept.SMALL_PET)
            else -> return true
        }
        if (cocoClass != null && semanticCocoClassId != cocoClass) return false
        val domMass = crop.massOf(group)
        if (verdict == null) return if (cocoClass != null) semanticScore >= 0.78f && domMass >= 0.60f else domMass >= 0.70f
        if (verdict.reject || verdict.topNonPetProb >= 0.15f) return false
        return verdict.resolvedDomesticConcept == concept && verdict.resolvedDomesticProb >= 0.65f
    }

    internal fun passesPrimateScenePetCheck(
        species: PetSpecies,
        scene: AnimalTaxonomy.Analysis?,
        crop: AnimalTaxonomy.Analysis,
        semanticCocoClassId: Int?,
        semanticScore: Float,
        verdict: SubjectVerificationJury.PetVerdict?
    ): Boolean {
        if (scene == null) return true
        val isPrimateScene = (scene.dominant == AnimalTaxonomy.Group.PRIMATE && scene.primateMass >= 0.18f) ||
            scene.primateMass >= 0.22f
        if (!isPrimateScene) return true
        val (group, cocoClass, concept) = when (species) {
            PetSpecies.DOG -> Triple(AnimalTaxonomy.Group.DOG, SemanticSegmentationEngine.COCO_CLASS_DOG, SubjectVerificationJury.PetConcept.DOG)
            PetSpecies.CAT -> Triple(AnimalTaxonomy.Group.CAT, SemanticSegmentationEngine.COCO_CLASS_CAT, SubjectVerificationJury.PetConcept.CAT)
            PetSpecies.RABBIT -> Triple(AnimalTaxonomy.Group.RABBIT, null, SubjectVerificationJury.PetConcept.RABBIT)
            PetSpecies.GUINEA_PIG -> Triple(AnimalTaxonomy.Group.RODENT, null, SubjectVerificationJury.PetConcept.GUINEA_PIG)
            PetSpecies.SMALL_PET -> Triple(AnimalTaxonomy.Group.RODENT, null, SubjectVerificationJury.PetConcept.SMALL_PET)
            PetSpecies.BIRD -> return true
            PetSpecies.HORSE -> return crop.primateMass < 0.03f &&
                semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_HORSE &&
                (verdict == null || !verdict.reject)
            PetSpecies.REPTILE -> return crop.primateMass < 0.03f &&
                crop.massOf(AnimalTaxonomy.Group.REPTILE) >= 0.45f &&
                (verdict == null || !verdict.reject)
        }
        // A monkey's limbs or back can resemble a dog/cat/small mammal when cropped. Require strong
        // independent crop species evidence + clean SigLIP 2 verdict so real pets can still coexist.
        if (cocoClass != null && semanticCocoClassId != cocoClass) return false
        if (crop.primateMass >= 0.03f) return false
        val domesticMass = crop.massOf(group)
        val strongLocalEvidence = if (cocoClass != null) {
            (semanticScore >= 0.78f && domesticMass >= 0.52f) ||
                (semanticScore >= 0.70f && domesticMass >= 0.65f)
        } else {
            crop.primateMass < 0.02f && domesticMass >= 0.65f
        }
        if (verdict == null) return strongLocalEvidence
        if (verdict.reject || verdict.topNonPetProb >= 0.30f) return false
        val cropOk = if (cocoClass != null) semanticScore >= 0.60f && domesticMass >= 0.35f else domesticMass >= 0.42f
        return strongLocalEvidence || (cropOk &&
            verdict.resolvedDomesticConcept == concept && verdict.resolvedDomesticProb >= 0.60f &&
            verdict.topNonPetProb < 0.20f)
    }

    /**
     * Strict domestic-pet gate. Returns `DOG`, `CAT`, `RABBIT`, `SMALL_PET` (hamster / guinea pig),
     * or `BIRD` (pet parrot) ONLY when ImageNet-1k overwhelmingly identifies a domestic household pet
     * with zero wild-species ambiguity (lions, cheetahs, wolves, foxes, monkeys, bears, wild squirrels,
     * beavers, outdoor wild birds, and zoo/safari photos are all strictly rejected).
     */
    fun detectDomesticPet(
        probs: FloatArray,
        analysis: AnimalTaxonomy.Analysis,
        mlKitLabels: List<Pair<String, Float>> = emptyList(),
        isLocalizedCrop: Boolean = false,
        semanticCocoClassId: Int? = null,
        semanticScore: Float = 0f,
        hasConfirmedSameSpeciesPeer: Boolean = false,
        repeatedInstance: Boolean = false,
        deferWildToJury: Boolean = false,
        enabledSpecies: Set<PetSpecies> = PetSpecies.ALL_CLASSIC_DOMESTIC
    ): PetDetection? {
        if (enabledSpecies.isEmpty()) return null
        return detectDomesticPetInternal(
            probs = probs,
            analysis = analysis,
            mlKitLabels = mlKitLabels,
            isLocalizedCrop = isLocalizedCrop,
            semanticCocoClassId = semanticCocoClassId,
            semanticScore = semanticScore,
            hasConfirmedSameSpeciesPeer = hasConfirmedSameSpeciesPeer,
            repeatedInstance = repeatedInstance,
            deferWildToJury = deferWildToJury,
            enabledSpecies = enabledSpecies
        )?.takeIf { it.species in enabledSpecies }
    }

    private fun detectDomesticPetInternal(
        probs: FloatArray,
        analysis: AnimalTaxonomy.Analysis,
        mlKitLabels: List<Pair<String, Float>>,
        isLocalizedCrop: Boolean,
        semanticCocoClassId: Int?,
        semanticScore: Float,
        hasConfirmedSameSpeciesPeer: Boolean,
        repeatedInstance: Boolean,
        deferWildToJury: Boolean,
        enabledSpecies: Set<PetSpecies>
    ): PetDetection? {
        if (probs.size <= 338) return null
        val allowHorse = PetSpecies.HORSE in enabledSpecies
        val allowReptile = PetSpecies.REPTILE in enabledSpecies

        val dogMass = analysis.massOf(AnimalTaxonomy.Group.DOG)
        val catMass = analysis.massOf(AnimalTaxonomy.Group.CAT)
        val bigCatMass = analysis.massOf(AnimalTaxonomy.Group.BIG_CAT)
        val wildCanineMass = analysis.wildCanineOrFoxMass
        val bearMass = analysis.massOf(AnimalTaxonomy.Group.BEAR)
        val rabbitMass = analysis.massOf(AnimalTaxonomy.Group.RABBIT)
        val rodentMass = analysis.massOf(AnimalTaxonomy.Group.RODENT)
        val birdMass = analysis.massOf(AnimalTaxonomy.Group.BIRD)
        var topDogClassProb = 0f
        val dogEndIdx = minOf(DOG_INDEX_END, probs.lastIndex)
        for (idx in DOG_INDEX_START..dogEndIdx) {
            val p = probs[idx]
            if (p > topDogClassProb) topDogClassProb = p
        }
        val hairlessDogConf = if (probs.size > 268) probs[268].coerceAtLeast(0f) else 0f
        val nonHairlessDogMass = (dogMass - hairlessDogConf).coerceAtLeast(0f)
        // ImageNet class 287 = lynx (frequently misfires on pointed Ragdoll/Maine Coon cats)
        val nonLynxBigCatMass = (bigCatMass - probs[287].coerceAtLeast(0f)).coerceAtLeast(0f)
        // ImageNet class 51 = triceratops dinosaur (frequently misfires on pink wrinkled Sphynx cats!)
        val nonDinoReptileMass = (analysis.massOf(AnimalTaxonomy.Group.REPTILE) - probs[51].coerceAtLeast(0f)).coerceAtLeast(0f)
        val hamsterMass = probs[HAMSTER_INDEX].coerceAtLeast(0f)
        val guineaPigMass = probs[GUINEA_PIG_INDEX].coerceAtLeast(0f)
        val domesticRodentMass = hamsterMass + guineaPigMass
        var wildRodentMass = 0f
        for (idx in WILD_RODENT_INDICES) wildRodentMass += probs[idx].coerceAtLeast(0f)

        val semIsCat = semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT && semanticScore >= 0.38f
        val semIsDog = semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG && semanticScore >= 0.42f
        val semIsDomesticMammal = (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT ||
            semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG) && semanticScore >= 0.32f
        val semIsBird = semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_BIRD && semanticScore >= 0.22f

        // Veto if ML Kit explicitly detects wildlife / zoo / big cats / wild canines / primates / wild birds
        // (when SigLIP 2 PetJury will verify this exact localized crop, defer whole-photo ML Kit wildlife
        // tags — e.g. "Pasture"/"Bear"/"Wildlife" on grass rabbit/guinea-pig pens or "Lion"/"Owl" on fluffy
        // Persian cats — and minor <=25% ratio spillover <0.20 to SigLIP 2 PetJury!)
        val lowerMl = mlKitLabels.map { it.first.trim().lowercase(Locale.US) to it.second }
        val strongCocoDomestic = isLocalizedCrop &&
            (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT ||
                semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG) &&
            semanticScore >= 0.55f
        val overwhelmingDomesticCrop = isLocalizedCrop &&
            (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT ||
                semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG) &&
            semanticScore >= 0.70f &&
            (catMass >= 0.50f || dogMass >= 0.50f) &&
            bigCatMass < 0.04f && wildCanineMass < 0.04f && bearMass < 0.04f &&
            analysis.primateMass < 0.03f && analysis.hoofedOrPigMass < 0.04f
        val strongDomCatOrDogMass = max(catMass, dogMass)
        val minorSpilloverCap = min(0.20f, strongDomCatOrDogMass * 0.25f)
        val juryVerifiedStrongDomesticCatOrDog = deferWildToJury && isLocalizedCrop &&
            ((catMass >= 0.55f && (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT || catMass >= 0.70f)) ||
                (dogMass >= 0.55f && (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG || dogMass >= 0.70f))) &&
            bigCatMass < 0.05f &&
            wildCanineMass < 0.05f &&
            analysis.hoofedOrPigMass < 0.05f &&
            bearMass < minorSpilloverCap &&
            analysis.primateMass < minorSpilloverCap &&
            analysis.massOf(AnimalTaxonomy.Group.ELEPHANT) < minorSpilloverCap &&
            analysis.massOf(AnimalTaxonomy.Group.ZEBRA) < minorSpilloverCap
        val juryVerifiedStrongRabbitOrGuineaPig = deferWildToJury && isLocalizedCrop &&
            bigCatMass < 0.05f && wildCanineMass < 0.05f && bearMass < 0.05f &&
            analysis.primateMass < 0.05f && analysis.hoofedOrPigMass < 0.05f &&
            analysis.massOf(AnimalTaxonomy.Group.ELEPHANT) < 0.05f && analysis.massOf(AnimalTaxonomy.Group.ZEBRA) < 0.05f &&
            ((rabbitMass >= 0.42f && rabbitMass >= analysis.runnerUpMass * 2.0f && catMass < 0.18f && dogMass < 0.18f) ||
                (domesticRodentMass >= 0.44f && rodentMass >= analysis.runnerUpMass * 2.0f &&
                    wildRodentMass < 0.18f && domesticRodentMass >= wildRodentMass * 2.5f &&
                    catMass < 0.16f && dogMass < 0.18f))
        val semIsHorseEarly = allowHorse &&
            semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_HORSE &&
            semanticScore >= 0.42f
        val horseMassEarly = analysis.massOf(AnimalTaxonomy.Group.HORSE)
        val mlExplicitHorseEarly = lowerMl.any { (lbl, conf) -> conf >= 0.48f && lbl in HORSE_MLKIT_LABELS }
        // Opt-in Horses in paddocks/pastures frequently trigger ML Kit "pasture"/"livestock"/"herd"
        // and (for black/white/grey horses absent from ImageNet's sole "sorrel" class) modest HOOFED
        // spillover; defer those cleanly to Section 2C + SigLIP 2 opt-in Horse Jury while keeping
        // pigs, cows, sheep, bears, primates, and zebras strictly vetoed!
        val juryVerifiedOptInHorse = allowHorse &&
            isLocalizedCrop &&
            semIsHorseEarly &&
            semanticScore >= 0.48f &&
            analysis.pigMass < 0.04f &&
            analysis.primateMass < 0.04f &&
            bearMass < 0.04f &&
            analysis.massOf(AnimalTaxonomy.Group.ZEBRA) < 0.10f &&
            analysis.massOf(AnimalTaxonomy.Group.ELEPHANT) < 0.05f
        val juryVerifiedStrongYoloCatOrDog = deferWildToJury && isLocalizedCrop &&
            (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT ||
                semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG) &&
            semanticScore >= 0.78f &&
            ((catMass + dogMass) >= 0.24f ||
                (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT &&
                    hasStrongDualDetectorPetConfirmation(PetSpecies.CAT, semanticCocoClassId, semanticScore, probs, analysis)) ||
                (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG &&
                    hasStrongDualDetectorPetConfirmation(PetSpecies.DOG, semanticCocoClassId, semanticScore, probs, analysis))) &&
            bigCatMass < 0.04f &&
            wildCanineMass < 0.04f &&
            bearMass < 0.04f &&
            analysis.primateMass < 0.04f &&
            analysis.hoofedOrPigMass < 0.03f &&
            analysis.pigMass < 0.02f &&
            analysis.massOf(AnimalTaxonomy.Group.ELEPHANT) < 0.03f &&
            analysis.massOf(AnimalTaxonomy.Group.ZEBRA) < 0.03f &&
            analysis.massOf(AnimalTaxonomy.Group.PANDA) < 0.03f &&
            (probs.size <= 850 || probs[850] < 0.06f) &&
            analysis.piggyBankProb < 0.05f
        val allowHorsePaddockMl = allowHorse && (semIsHorseEarly || mlExplicitHorseEarly || horseMassEarly >= 0.28f)
        val deferMlWildlifeToJury = juryVerifiedStrongDomesticCatOrDog ||
            juryVerifiedStrongYoloCatOrDog ||
            juryVerifiedStrongRabbitOrGuineaPig ||
            (deferWildToJury && juryVerifiedOptInHorse)
        val deferSoftMlWildlife = strongCocoDomestic ||
            (deferWildToJury && isLocalizedCrop && semIsDomesticMammal && (catMass + dogMass) >= 0.28f &&
                bigCatMass < 0.05f && wildCanineMass < 0.05f && bearMass < 0.05f &&
                analysis.primateMass < 0.05f && analysis.hoofedOrPigMass < 0.05f)
        val hasUnmistakableSwineOrZooLabel = lowerMl.any { (lbl, conf) ->
            conf >= 0.58f && lbl in UNMISTAKABLE_SWINE_OR_ZOO_MLKIT_LABELS
        }
        if (hasUnmistakableSwineOrZooLabel) return null
        val deferFarmLivestockToJury = deferMlWildlifeToJury &&
            isLocalizedCrop &&
            semIsDomesticMammal &&
            ((catMass >= 0.55f || dogMass >= 0.55f) || juryVerifiedStrongYoloCatOrDog) &&
            analysis.hoofedOrPigMass < 0.05f
        val hasFarmLivestockLabel = !deferFarmLivestockToJury && lowerMl.any { (lbl, conf) ->
            conf >= 0.58f && lbl in FARM_LIVESTOCK_MLKIT_LABELS
        }
        if (hasFarmLivestockLabel) return null
        if (!deferMlWildlifeToJury && lowerMl.any { (lbl, conf) ->
                !(allowHorse && lbl in HORSE_MLKIT_LABELS) &&
                    !(allowHorsePaddockMl && lbl in HORSE_PADDOCK_MLKIT_LABELS) && (
                    (conf >= 0.48f && !deferSoftMlWildlife && lbl in SOFT_WILDLIFE_MLKIT_LABELS) ||
                        (lbl in WILDLIFE_VETO_MLKIT_LABELS && conf >= if (overwhelmingDomesticCrop) 0.72f else 0.48f)
                    )
            }
        ) {
            return null
        }

        // Universal wild-species, farm-livestock & plush teddy-bear vetoes.
        // When SigLIP 2 PetJury will verify a localized YOLO cat/dog crop, defer moderate plush-teddy
        // spillover (fluffy Poodles/Bichons/Pomeranians/Persians) and moderate SMALL_MAMMAL spillover
        // (sleek Dachshunds/Whippets/Sphynx cats) to SigLIP 2 instead of hard-killing pre-Jury!
        if ((!allowHorse && semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_HORSE) ||
            semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_SHEEP ||
            semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_COW ||
            semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_ELEPHANT ||
            semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_BEAR ||
            semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_ZEBRA ||
            semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_GIRAFFE
        ) return null
        val teddyVetoCeil = if (deferWildToJury && isLocalizedCrop && semIsDomesticMammal &&
            semanticScore >= 0.40f && (dogMass + catMass) >= 0.16f
        ) 0.58f else 0.25f
        if (probs.size > 850 && probs[850] >= teddyVetoCeil) return null
        if (analysis.piggyBankProb >= 0.12f) return null
        val fakeFaceVetoCeil = if (deferWildToJury && isLocalizedCrop && semIsDomesticMammal &&
            semanticScore >= 0.40f && (dogMass + catMass) >= 0.16f && analysis.piggyBankProb < 0.08f
        ) 0.58f else if (deferWildToJury && isLocalizedCrop && semIsDomesticMammal) 0.35f else 0.18f
        if (analysis.fakeFaceMass >= fakeFaceVetoCeil) return null
        val minorWildCeil = if (juryVerifiedStrongDomesticCatOrDog) minorSpilloverCap else 0.05f
        val minorReptileBirdCeil = if (juryVerifiedStrongDomesticCatOrDog) minorSpilloverCap else 0.08f
        val lemurMass = (if (probs.size > 383) probs[383].coerceAtLeast(0f) else 0f) +
            (if (probs.size > 384) probs[384].coerceAtLeast(0f) else 0f)
        if (lemurMass >= 0.05f) return null
        val primateVetoCeil = when {
            deferWildToJury && isLocalizedCrop && (semIsDog || semIsCat) && semanticScore >= 0.60f &&
                (dogMass >= 0.30f || catMass >= 0.30f) && analysis.humanCueMass >= 0.12f -> 0.22f
            deferWildToJury && isLocalizedCrop && (semIsDog || semIsCat) && semanticScore >= 0.60f &&
                (dogMass >= 0.25f || catMass >= 0.25f) -> 0.08f
            else -> minorWildCeil
        }
        if (analysis.primateMass >= primateVetoCeil) return null
        val hoofedVetoCeil = if (juryVerifiedOptInHorse) 0.28f else 0.05f
        if (analysis.pigMass >= 0.04f || analysis.hoofedOrPigMass >= hoofedVetoCeil) return null
        val smallMammalVetoCeil = if (deferWildToJury && isLocalizedCrop && semIsDomesticMammal &&
            semanticScore >= 0.42f && (dogMass + catMass) >= 0.28f
        ) 0.22f else 0.06f
        if (analysis.massOf(AnimalTaxonomy.Group.SMALL_MAMMAL) >= smallMammalVetoCeil) return null
        if (analysis.massOf(AnimalTaxonomy.Group.PANDA) >= minorWildCeil) return null
        val horseMass = horseMassEarly
        if (!allowHorse && horseMass >= minorWildCeil) return null
        if (analysis.massOf(AnimalTaxonomy.Group.MARINE_MAMMAL) >= minorWildCeil) return null
        if (bearMass >= minorWildCeil) return null
        if (analysis.massOf(AnimalTaxonomy.Group.ELEPHANT) >= minorWildCeil) return null
        if (analysis.massOf(AnimalTaxonomy.Group.ZEBRA) >= minorWildCeil) return null
        val crocodilianMass = (probs[49].coerceAtLeast(0f) + probs[50].coerceAtLeast(0f))
        if (allowReptile && (crocodilianMass >= 0.05f ||
                lowerMl.any { (lbl, conf) -> conf >= 0.45f && lbl in CROCODILIAN_MLKIT_LABELS })
        ) return null
        val effectiveReptileMass = if (isLocalizedCrop &&
            (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT ||
                semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG) &&
            (semanticScore >= 0.75f || (deferWildToJury && semanticScore >= 0.32f))
        ) nonDinoReptileMass else analysis.massOf(AnimalTaxonomy.Group.REPTILE)
        if (!allowReptile && effectiveReptileMass >= minorReptileBirdCeil) return null
        // When opt-in HORSE or REPTILE is enabled, keep strict horse/reptile wildlife vetoes intact
        // for ALL non-horse / non-reptile household pet branches!
        val nonHorseOptInBlocked = allowHorse && (
            horseMass >= minorWildCeil ||
                semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_HORSE ||
                lowerMl.any { (lbl, conf) -> conf >= 0.48f && lbl in HORSE_MLKIT_LABELS }
            )
        val nonReptileOptInBlocked = allowReptile && effectiveReptileMass >= minorReptileBirdCeil
        val householdPetBlockedByOptInSpecies = nonHorseOptInBlocked || nonReptileOptInBlocked ||
            (juryVerifiedOptInHorse && analysis.hoofedOrPigMass >= 0.05f)
        if (analysis.massOf(AnimalTaxonomy.Group.FISH) >= 0.12f ||
            analysis.massOf(AnimalTaxonomy.Group.AMPHIBIAN) >= 0.12f ||
            analysis.massOf(AnimalTaxonomy.Group.SEA_LIFE) >= 0.12f ||
            analysis.massOf(AnimalTaxonomy.Group.INSECT) >= 0.15f ||
            analysis.massOf(AnimalTaxonomy.Group.BUTTERFLY) >= 0.15f
        ) return null

        val mlExplicitCat = lowerMl.any { (lbl, conf) -> conf >= 0.55f && lbl in EXPLICIT_CAT_MLKIT_LABELS }
        val mlExplicitDog = lowerMl.any { (lbl, conf) -> conf >= 0.55f && lbl in EXPLICIT_DOG_MLKIT_LABELS }
        // Guard against primates / wild animals smearing weak mass across ImageNet's 118 dog classes
        // with no single breed peak (`topDogClassProb < 0.075f`) and weak YOLO confirmation.
        val isDiffuseDogSmear = dogMass > 0f &&
            topDogClassProb < 0.075f &&
            dogMass < 0.65f &&
            semanticScore < 0.62f &&
            !mlExplicitDog
        // When SigLIP 2 PetJury is active and YOLO strongly confirms a localized domestic dog/cat,
        // defer wolf/dingo spillover on Shiba/Husky/Shepherds and lynx/spotted spillover on Ragdoll/Bengal cats
        // to SigLIP 2 PetJury instead of hard-killing them pre-Jury!
        val effectiveWildCanineForDog = if (deferWildToJury && isLocalizedCrop && semIsDog && semanticScore >= 0.60f && dogMass >= 0.10f) {
            if (wildCanineMass < 0.65f) 0f else wildCanineMass
        } else {
            wildCanineMass
        }
        val effectiveBigCatForCat = if (deferWildToJury && isLocalizedCrop && semIsCat && semanticScore >= 0.60f && catMass >= 0.10f) {
            // Close-up striped tabby cat foreheads/ears can spill minor tiger/leopard mass (< 22% of
            // domestic cat mass and < 0.14 total) while domestic cat dominates >= 0.45; defer that
            // minor tabby-stripe bleed to SigLIP 2 Pet Jury (which strictly vetoes real big cats!).
            if (catMass >= 0.45f && nonLynxBigCatMass < catMass * 0.22f && nonLynxBigCatMass < 0.14f) 0f
            else nonLynxBigCatMass
        } else {
            bigCatMass
        }
        val rodentBlocksCatRescue = rodentMass >= 0.10f && !(catMass >= rodentMass * 1.5f && rodentMass < 0.22f)
        val rodentBlocksDogRescue = rodentMass >= 0.10f && !(dogMass >= rodentMass * 1.5f && rodentMass < 0.22f)
        val hasToyStatueMlCue = lowerMl.any { (lbl, conf) -> conf >= 0.45f && lbl in TOY_OR_STATUE_MLKIT_LABELS }
        if (!householdPetBlockedByOptInSpecies && isLocalizedCrop && repeatedInstance && semanticScore >= 0.65f &&
            analysis.pigMass < 0.04f &&
            analysis.hoofedOrPigMass < 0.04f &&
            analysis.fakeFaceMass < 0.18f &&
            analysis.humanCueMass < 0.30f &&
            !hasToyStatueMlCue &&
            ((catMass + dogMass) >= 0.03f || mlExplicitCat || mlExplicitDog) &&
            rabbitMass < 0.12f &&
            birdMass < 0.12f) {
            if (semIsCat && effectiveBigCatForCat < 0.08f && wildCanineMass < 0.08f && !rodentBlocksCatRescue && dogMass < 0.50f) {
                return PetDetection(PetSpecies.CAT, semanticScore)
            }
            if (semIsDog && !isDiffuseDogSmear && bigCatMass < 0.08f && effectiveWildCanineForDog < 0.08f && !rodentBlocksDogRescue && catMass < 0.50f) {
                return PetDetection(PetSpecies.DOG, semanticScore)
            }
        }

        // High-confidence YOLO11s-seg dark/rear-facing/curled household pet rescue:
        // When YOLO11s-seg is confident (>= 0.62) this localized instance is a COCO cat or dog,
        // wildlife/livestock/toy/human/rabbit/rodent vetoes are completely clean, and EfficientNet or
        // genuine ML Kit corroborates domestic cat/dog presence, accept it!
        val rodentBlocksHighConfRescue = rodentMass >= 0.08f && !(
            (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT &&
                catMass >= rodentMass * 1.5f && rodentMass < 0.22f) ||
                (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG &&
                    dogMass >= rodentMass * 1.5f && rodentMass < 0.22f)
            )
        val rescueBigCatOk = if (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT) {
            effectiveBigCatForCat < 0.06f
        } else {
            bigCatMass < 0.06f
        }
        val rescueWildCanineOk = if (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG) {
            effectiveWildCanineForDog < 0.06f
        } else {
            wildCanineMass < 0.06f
        }
        if (!householdPetBlockedByOptInSpecies && isLocalizedCrop &&
            (semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT ||
                semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG) &&
            semanticScore >= 0.62f &&
            rescueBigCatOk &&
            rescueWildCanineOk &&
            analysis.hoofedOrPigMass < 0.04f &&
            rabbitMass < 0.08f &&
            !rodentBlocksHighConfRescue &&
            birdMass < minorReptileBirdCeil &&
            analysis.humanCueMass < 0.30f &&
            (juryVerifiedStrongYoloCatOrDog || lowerMl.none { (lbl, conf) ->
                conf >= 0.45f && lbl in setOf("toy", "stuffed toy", "plush", "teddy", "doll", "figurine", "statue", "sculpture")
            })
        ) {
            val domesticMass = catMass + dogMass
            // Require species-specific cat/dog ML Kit labels (excluding generic "pet") so rabbits
            // and guinea pigs flow cleanly into the RABBIT/GUINEA_PIG branch instead of hijacking CAT/DOG!
            val mlSpecificCatOrDog = lowerMl.any { (lbl, conf) ->
                conf >= 0.45f && lbl != "pet" && (lbl in DOG_CONFIRM_MLKIT_LABELS || lbl in CAT_CONFIRM_MLKIT_LABELS)
            }
            if (domesticMass >= 0.10f || mlSpecificCatOrDog) {
                // ImageNet has 118 dog classes vs only 5 cat classes, so solid/black/tuxedo/curled
                // cats routinely leak 0.15-0.40 dog tail mass while YOLO cleanly identifies COCO_CLASS_CAT.
                // Protect confident YOLO cats (>= 0.62) from weak/moderate dog tail overrides!
                val strongYoloCatProtectsAgainstWeakDogTail =
                    semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT &&
                        ((semanticScore >= 0.62f && dogMass < 0.45f && (catMass >= 0.03f || dogMass < 0.30f)) ||
                            (semanticScore >= 0.85f && dogMass < 0.52f && (catMass >= 0.03f || dogMass < 0.36f)))
                val resolvedSpecies = when {
                    strongYoloCatProtectsAgainstWeakDogTail -> PetSpecies.CAT
                    catMass >= 0.10f && catMass >= dogMass * 1.4f -> PetSpecies.CAT
                    dogMass >= 0.14f && dogMass >= catMass * 1.4f -> PetSpecies.DOG
                    semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT -> PetSpecies.CAT
                    !isDiffuseDogSmear -> PetSpecies.DOG
                    else -> return null
                }
                return PetDetection(resolvedSpecies, max(domesticMass, semanticScore * 0.85f))
            }
        }

        // 1. Peer parrot rescue: when another parrot in the SAME photo already passed the strict gate
        //    and YOLOv8n-seg localized a second COCO bird box (e.g. second green parrot partially tucked
        //    behind a shoulder/hand), allow a slightly lower parrot mass while keeping wild-bird vetoes strict!
        if (!householdPetBlockedByOptInSpecies && isLocalizedCrop && semIsBird && hasConfirmedSameSpeciesPeer) {
            var parrotMass = 0f
            for (idx in PARROT_INDEX_START..PARROT_INDEX_END) parrotMass += probs[idx].coerceAtLeast(0f)
            val nonParrotBirdMass = (birdMass - parrotMass).coerceAtLeast(0f)
            val mlBirdConfirmed = lowerMl.any { (lbl, conf) -> conf >= 0.48f && lbl in BIRD_CONFIRM_MLKIT_LABELS }
            val passesParrotEvidence = (parrotMass >= 0.16f && (birdMass <= 0f || parrotMass / birdMass >= 0.62f)) ||
                (semanticScore >= 0.36f && mlBirdConfirmed && nonParrotBirdMass < 0.08f)
            if (nonParrotBirdMass < 0.12f && passesParrotEvidence) {
                return PetDetection(PetSpecies.BIRD, max(parrotMass, semanticScore * 0.72f))
            }
        }

        // 2. YOLOv8n-seg Cat-vs-Dog disambiguator: ImageNet has 118 dog classes vs only 5 cat classes,
        //    so dim/noisy cats can split probability across cat + dog breeds. When YOLOv8n-seg sees a
        //    confident COCO cat and wild-cat/canine vetoes are clean, resolve cleanly as CAT (never Dog!).
        if (!householdPetBlockedByOptInSpecies && isLocalizedCrop && semIsCat &&
            effectiveBigCatForCat < 0.08f &&
            wildCanineMass < 0.06f &&
            rabbitMass < 0.12f &&
            !rodentBlocksCatRescue &&
            birdMass < minorReptileBirdCeil
        ) {
            val explicitMlDog = lowerMl.any { (lbl, conf) -> conf >= 0.65f && (lbl == "dog" || lbl == "puppy" || lbl == "dog breed") }
            val combinedFelineEvidence = catMass + (if (semanticScore >= 0.50f) 0.22f else 0.12f)
            if (!explicitMlDog && dogMass < 0.75f &&
                (catMass >= 0.26f || (semanticScore >= 0.48f && catMass >= 0.12f && (catMass + dogMass) >= 0.32f) ||
                    (semanticScore >= 0.70f && catMass >= 0.06f && catMass >= dogMass * 2f))
            ) {
                return PetDetection(PetSpecies.CAT, max(catMass, min(0.88f, combinedFelineEvidence)))
            }
        }

        // 2B. SigLIP 2 Jury-backed domestic cat/dog disambiguator (e.g. hairless Sphynx cat where
        //     YOLO sees COCO_CLASS_CAT 0.35 while EfficientNet mistakes skin for hairless dog 0.31):
        //     pass clean localized YOLO cat/dog crops (combined >= 0.28f) to SigLIP 2 PetJury!
        val combinedCatDogMass = catMass + dogMass
        if (!householdPetBlockedByOptInSpecies && deferWildToJury && isLocalizedCrop && semIsDomesticMammal &&
            combinedCatDogMass >= 0.28f &&
            bigCatMass < 0.06f &&
            wildCanineMass < 0.06f &&
            analysis.hoofedOrPigMass < 0.04f &&
            rabbitMass < 0.10f &&
            !rodentBlocksHighConfRescue &&
            birdMass < minorReptileBirdCeil &&
            analysis.humanCueMass < 0.30f &&
            analysis.fakeFaceMass < 0.22f &&
            lowerMl.none { (lbl, conf) ->
                conf >= 0.45f && lbl in setOf("toy", "stuffed toy", "plush", "teddy", "doll", "figurine", "statue", "sculpture")
            }
        ) {
            val claimedSpecies = when {
                semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_CAT &&
                    (dogMass < 0.45f || (hairlessDogConf >= 0.20f && nonHairlessDogMass < 0.45f)) -> PetSpecies.CAT
                semanticCocoClassId == SemanticSegmentationEngine.COCO_CLASS_DOG && catMass < 0.45f && !isDiffuseDogSmear -> PetSpecies.DOG
                catMass >= dogMass -> PetSpecies.CAT
                !isDiffuseDogSmear -> PetSpecies.DOG
                else -> return null
            }
            return PetDetection(claimedSpecies, max(combinedCatDogMass, semanticScore))
        }

        // 2C. Opt-in Horses & Ponies (OFF by default): ImageNet only has a single "sorrel" horse
        //     class (339), so black/white/grey/spotted horses rely primarily on YOLO COCO_CLASS_HORSE
        //     + ML Kit + SigLIP 2 opt-in verification.
        val semIsHorse = semIsHorseEarly
        val mlExplicitHorse = mlExplicitHorseEarly
        if (allowHorse && isLocalizedCrop && semIsHorse &&
            dogMass < 0.35f && catMass < 0.35f &&
            bigCatMass < 0.06f && wildCanineMass < 0.06f &&
            birdMass < 0.10f && rabbitMass < 0.10f && rodentMass < 0.10f &&
            (!allowReptile || effectiveReptileMass < minorReptileBirdCeil) &&
            analysis.humanCueMass < 0.35f &&
            lowerMl.none { (lbl, conf) ->
                conf >= 0.45f && lbl in setOf("toy", "stuffed toy", "plush", "teddy", "doll", "figurine", "statue", "sculpture")
            } &&
            (semanticScore >= 0.55f || horseMass >= 0.12f || mlExplicitHorse)
        ) {
            return PetDetection(PetSpecies.HORSE, max(horseMass, semanticScore * 0.85f))
        }

        val dom = analysis.dominant ?: return null

        // Allow YOLOv8n-seg species confirmation to break an ambiguous cat-vs-dog split (where 118 dog
        // classes steal minor tail mass from a dim cat) while keeping cross-group wildlife lead strict!
        val minLead = when {
            isLocalizedCrop && ((dom == AnimalTaxonomy.Group.CAT && semIsCat) || (dom == AnimalTaxonomy.Group.DOG && semIsDog)) -> 1.45f
            isLocalizedCrop -> 2.2f
            else -> 2.5f
        }
        if (analysis.runnerUpMass > 0f && analysis.dominantMass < analysis.runnerUpMass * minLead) {
            return null
        }

        return when (dom) {
            AnimalTaxonomy.Group.DOG -> {
                if (householdPetBlockedByOptInSpecies) return null
                if (isDiffuseDogSmear) return null
                if (effectiveWildCanineForDog >= 0.08f) return null
                if (bigCatMass >= 0.06f) return null
                if (birdMass >= minorReptileBirdCeil) return null
                val mlConfirmed = lowerMl.any { (lbl, conf) -> conf >= 0.52f && lbl in DOG_CONFIRM_MLKIT_LABELS }
                val minRequired = when {
                    isLocalizedCrop && (semIsDog || semIsDomesticMammal) -> 0.40f
                    isLocalizedCrop && mlConfirmed -> 0.48f
                    mlConfirmed -> 0.52f
                    isLocalizedCrop -> 0.60f
                    else -> 0.66f
                }
                if (analysis.dominantMass < minRequired) null
                else PetDetection(PetSpecies.DOG, analysis.dominantMass)
            }

            AnimalTaxonomy.Group.CAT -> {
                if (householdPetBlockedByOptInSpecies) return null
                if (effectiveBigCatForCat >= 0.08f) return null
                if (wildCanineMass >= 0.06f) return null
                if (birdMass >= minorReptileBirdCeil) return null
                val mlConfirmed = lowerMl.any { (lbl, conf) -> conf >= 0.52f && lbl in CAT_CONFIRM_MLKIT_LABELS }
                val minRequired = when {
                    isLocalizedCrop && (semIsCat || semIsDomesticMammal) -> 0.36f
                    isLocalizedCrop && mlConfirmed -> 0.48f
                    mlConfirmed -> 0.52f
                    isLocalizedCrop -> 0.60f
                    else -> 0.66f
                }
                if (analysis.dominantMass < minRequired) null
                else PetDetection(PetSpecies.CAT, analysis.dominantMass)
            }

            AnimalTaxonomy.Group.RABBIT -> {
                if (householdPetBlockedByOptInSpecies) return null
                if (analysis.wildCanineOrFoxMass >= 0.06f) return null
                if (analysis.massOf(AnimalTaxonomy.Group.BIG_CAT) >= 0.06f) return null
                // Tolerate moderate co-occurring guinea pig / cat / dog tail mass (e.g. a bunny
                // sitting right behind guinea pigs in hay!) since line 836 already verifies >= 2.2× lead.
                if (rodentMass >= 0.22f) return null
                if (dogMass >= 0.18f) return null
                if (catMass >= 0.18f) return null
                val mlRabbitSpecific = lowerMl.any { (lbl, conf) -> conf >= 0.48f && lbl in RABBIT_CONFIRM_MLKIT_LABELS }
                val mlGenericAssist = !mlExplicitCat && !mlExplicitDog && !semIsCat && !semIsDog &&
                    lowerMl.any { (lbl, conf) -> conf >= 0.48f && lbl in GENERIC_MAMMAL_PET_MLKIT_LABELS }
                val mlConfirmed = mlRabbitSpecific || mlGenericAssist
                val minRequired = when {
                    (semIsCat && semanticScore >= 0.55f && !mlRabbitSpecific) -> 0.74f
                    isLocalizedCrop && (mlConfirmed || deferWildToJury) -> 0.42f
                    mlConfirmed -> 0.48f
                    isLocalizedCrop -> 0.56f
                    else -> 0.62f
                }
                if (analysis.dominantMass < minRequired) null
                else PetDetection(PetSpecies.RABBIT, analysis.dominantMass)
            }

            AnimalTaxonomy.Group.RODENT -> {
                if (householdPetBlockedByOptInSpecies) return null
                // ONLY accept unmistakably domestic hamsters (333) & guinea pigs (338);
                // strictly reject squirrels (335), beavers (337), marmots (336), porcupines (334),
                // and calico/fluffy cats or dogs spilling into ImageNet class 338!
                if (analysis.wildCanineOrFoxMass >= 0.06f) return null
                if (analysis.massOf(AnimalTaxonomy.Group.BIG_CAT) >= 0.06f) return null
                if (birdMass >= 0.08f) return null
                if (catMass >= 0.16f) return null
                if (dogMass >= 0.18f) return null
                val maxWildRodent = if (deferWildToJury && isLocalizedCrop) 0.18f else 0.08f
                val minDomToWildRatio = if (deferWildToJury && isLocalizedCrop) 2.5f else 3.5f
                if (wildRodentMass >= maxWildRodent ||
                    (wildRodentMass > 0f && domesticRodentMass < wildRodentMass * minDomToWildRatio)
                ) {
                    return null
                }
                val mlGuineaPigExplicit = lowerMl.any { (lbl, conf) ->
                    conf >= 0.48f && (lbl == "guinea pig" || lbl == "cavy")
                }
                val mlRodentSpecific = lowerMl.any { (lbl, conf) ->
                    conf >= 0.48f && (lbl in SMALL_PET_CONFIRM_MLKIT_LABELS || lbl in GUINEA_PIG_CONFIRM_MLKIT_LABELS)
                }
                // Generic "Pet"/"Mammal"/"Fur" labels fire on virtually every cat & dog photo, so
                // NEVER let generic labels lower the RODENT threshold when YOLO or ML Kit explicitly
                // reports a Cat or Dog!
                val mlGenericAssist = !mlExplicitCat && !mlExplicitDog && !semIsCat && !semIsDog &&
                    lowerMl.any { (lbl, conf) -> conf >= 0.48f && lbl in GENERIC_MAMMAL_PET_MLKIT_LABELS }
                val mlConfirmed = mlRodentSpecific || mlGenericAssist
                val strongCatOrDogConflict = !mlGuineaPigExplicit && (
                    (semIsCat && semanticScore >= 0.55f) ||
                        (semIsDog && semanticScore >= 0.62f) ||
                        (lowerMl.any { (lbl, conf) -> conf >= 0.65f && lbl in EXPLICIT_CAT_MLKIT_LABELS } &&
                            (!deferWildToJury || catMass >= 0.05f || semIsCat))
                    )
                val minRequired = when {
                    strongCatOrDogConflict -> 0.78f
                    isLocalizedCrop && (mlConfirmed || deferWildToJury) -> 0.44f
                    mlConfirmed -> 0.50f
                    isLocalizedCrop -> 0.58f
                    else -> 0.64f
                }
                if (domesticRodentMass < minRequired) null
                else {
                    val species = if (guineaPigMass > hamsterMass || (mlGuineaPigExplicit && guineaPigMass >= hamsterMass * 0.75f)) {
                        PetSpecies.GUINEA_PIG
                    } else {
                        PetSpecies.SMALL_PET
                    }
                    PetDetection(species, domesticRodentMass)
                }
            }

            AnimalTaxonomy.Group.BIRD -> {
                if (householdPetBlockedByOptInSpecies) return null
                // Accept domestic pet parrots (African grey, macaw, cockatoo, lorikeet) and — when
                // SigLIP 2 PetJury is active on a localized YOLO bird crop — allow small colorful pet
                // cage/shoulder birds (budgies, parakeets, cockatiels, lovebirds, canaries) whose
                // ImageNet probability spreads across parrot + goldfinch/house-finch/bee-eater classes,
                // while strictly vetoing wild backyard songbirds (robins, juncos, buntings, bulbuls,
                // hummingbirds, jays, magpies), raptors, waterfowl, poultry, crows, owls, gulls, and waders!
                var parrotMass = 0f
                for (idx in PARROT_INDEX_START..PARROT_INDEX_END) parrotMass += probs[idx].coerceAtLeast(0f)
                val nonParrotBirdMass = (birdMass - parrotMass).coerceAtLeast(0f)
                val mlExplicitPetBird = lowerMl.any { (lbl, conf) -> conf >= 0.48f && lbl in EXPLICIT_PET_BIRD_MLKIT_LABELS }
                val mlConfirmed = lowerMl.any { (lbl, conf) -> conf >= 0.48f && lbl in BIRD_CONFIRM_MLKIT_LABELS }
                if (deferWildToJury && isLocalizedCrop && semIsBird && semanticScore >= 0.34f) {
                    val smallCageBirdPlausibleMass = parrotMass +
                        probs[11].coerceAtLeast(0f) + // goldfinch (canary/yellow budgie look-alike)
                        probs[12].coerceAtLeast(0f) + // house finch
                        probs[92].coerceAtLeast(0f)   // bee eater (green/blue budgie/lovebird look-alike)
                    val explicitWildOutdoorBirdMass = (birdMass - smallCageBirdPlausibleMass).coerceAtLeast(0f)
                    val plausiblePetBird = explicitWildOutdoorBirdMass < 0.08f && (
                        parrotMass >= 0.16f ||
                            (birdMass >= 0.28f && parrotMass >= 0.06f) ||
                            (birdMass >= 0.36f && mlExplicitPetBird)
                        )
                    if (plausiblePetBird) {
                        return PetDetection(PetSpecies.BIRD, max(parrotMass, birdMass * 0.72f))
                    }
                }
                val minParrotShare = if (isLocalizedCrop && semIsBird) 0.66f else 0.72f
                val maxNonParrot = if (isLocalizedCrop && semIsBird) 0.15f else 0.12f
                if (nonParrotBirdMass >= maxNonParrot || analysis.parrotShareOfBirds < minParrotShare) return null
                val minRequired = when {
                    isLocalizedCrop && semIsBird && hasConfirmedSameSpeciesPeer -> 0.28f
                    isLocalizedCrop && semIsBird && semanticScore >= 0.30f -> 0.36f
                    isLocalizedCrop && mlConfirmed -> 0.52f
                    mlConfirmed -> 0.56f
                    isLocalizedCrop -> 0.64f
                    else -> 0.70f
                }
                if (parrotMass < minRequired) null
                else PetDetection(PetSpecies.BIRD, parrotMass)
            }

            AnimalTaxonomy.Group.HORSE -> {
                if (!allowHorse) return null
                if (nonReptileOptInBlocked) return null
                if (dogMass >= 0.25f || catMass >= 0.25f || bigCatMass >= 0.06f || wildCanineMass >= 0.06f) return null
                val minRequired = when {
                    isLocalizedCrop && semIsHorse -> 0.28f
                    isLocalizedCrop && (mlExplicitHorse || deferWildToJury) -> 0.38f
                    mlExplicitHorse -> 0.45f
                    isLocalizedCrop -> 0.50f
                    else -> 0.58f
                }
                if (horseMass < minRequired) null
                else PetDetection(PetSpecies.HORSE, max(horseMass, semanticScore * 0.85f))
            }

            AnimalTaxonomy.Group.REPTILE -> {
                if (!allowReptile) return null
                if (nonHorseOptInBlocked || analysis.hoofedOrPigMass >= 0.05f) return null
                if (dogMass >= 0.16f || catMass >= 0.16f || birdMass >= 0.10f ||
                    bigCatMass >= 0.06f || wildCanineMass >= 0.06f
                ) return null
                if (probs.size > 51 && probs[51] >= 0.08f) return null
                var petReptileMass = 0f
                for (idx in PET_REPTILE_INDICES) {
                    if (idx <= probs.lastIndex) petReptileMass += probs[idx].coerceAtLeast(0f)
                }
                val mlReptileConfirmed = lowerMl.any { (lbl, conf) -> conf >= 0.48f && lbl in REPTILE_MLKIT_LABELS }
                val minRequired = when {
                    isLocalizedCrop && mlReptileConfirmed -> 0.30f
                    isLocalizedCrop && deferWildToJury -> 0.38f
                    mlReptileConfirmed -> 0.42f
                    isLocalizedCrop -> 0.48f
                    else -> 0.56f
                }
                if (petReptileMass < minRequired) null
                else PetDetection(PetSpecies.REPTILE, petReptileMass)
            }

            else -> null
        }
    }

    /**
     * Checks whether a person/pet summary should be visible in People & Search strips:
     *  - Humans always appear.
     *  - Pets ONLY appear once they have at least [MIN_PET_PHOTOS_TO_SHOW] photos (or have been
     *    explicitly named or favorited by the user).
     */
    fun shouldDisplayCluster(
        entityKind: String,
        photoCount: Int,
        isNamed: Boolean,
        isFavorite: Boolean
    ): Boolean {
        if (entityKind == PersonClusterEntity.KIND_HUMAN) return true
        return isNamed || isFavorite || photoCount >= MIN_PET_PHOTOS_TO_SHOW
    }

    /**
     * Extracts a 42-dimensional center-weighted perceptual fur/coat/plumage descriptor from ARGB pixels
     * of a pet crop:
     *  - 24 hue × saturation bins (captures orange ginger vs cream vs brown vs blue-grey fur/feathers)
     *  - 12 lightness bins (captures black vs charcoal vs silver vs white coats)
     *  - 6 coat contrast & color-variance stats (distinguishes solid vs striped/tabby/spotted/tuxedo)
     */
    fun computeCoatColorDescriptor(argbPixels: IntArray, width: Int, height: Int): FloatArray {
        val out = FloatArray(PET_COAT_SLOTS)
        if (width <= 0 || height <= 0 || argbPixels.size < width * height) return out

        val halfW = (width - 1).coerceAtLeast(1) * 0.5f
        val halfH = (height - 1).coerceAtLeast(1) * 0.5f
        var weightSum = 0.0
        var lumSum = 0.0
        var lumSqSum = 0.0
        var satSum = 0.0
        var darkMass = 0.0
        var lightMass = 0.0
        var edgeSum = 0.0
        var edgeWeight = 0.0

        val step = max(1, min(width, height) / 48)
        for (y in 0 until height step step) {
            val ny = (y - halfH) / halfH
            val rowOffset = y * width
            for (x in 0 until width step step) {
                val nx = (x - halfW) / halfW
                val r2 = nx * nx + ny * ny
                if (r2 > 1.05f) continue
                val w = exp((-r2 * 2.2).coerceAtLeast(-10.0))

                val px = argbPixels[rowOffset + x]
                val r = ((px shr 16) and 0xFF) / 255f
                val g = ((px shr 8) and 0xFF) / 255f
                val b = (px and 0xFF) / 255f

                val maxC = maxOf(r, g, b)
                val minC = minOf(r, g, b)
                val delta = maxC - minC
                val sat = if (maxC > 1e-4f) delta / maxC else 0f
                val lum = 0.299f * r + 0.587f * g + 0.114f * b

                val hueDeg = when {
                    delta < 1e-4f -> 0f
                    maxC == r -> 60f * (((g - b) / delta) % 6f)
                    maxC == g -> 60f * (((b - r) / delta) + 2f)
                    else -> 60f * (((r - g) / delta) + 4f)
                }.let { if (it < 0f) it + 360f else it }

                val hueBin = ((hueDeg / 30f).toInt()).coerceIn(0, 11)
                if (sat >= 0.14f) {
                    val satTier = if (sat >= 0.40f) 1 else 0
                    val bin = hueBin * 2 + satTier
                    out[bin] += (w * sat).toFloat()
                }

                val lumBin = (lum * 12f).toInt().coerceIn(0, 11)
                out[24 + lumBin] += w.toFloat()

                weightSum += w
                lumSum += w * lum
                lumSqSum += w * lum * lum
                satSum += w * sat
                if (lum < 0.24f) darkMass += w
                if (lum > 0.74f) lightMass += w

                if (x + step < width) {
                    val pxNext = argbPixels[rowOffset + x + step]
                    val lumNext = 0.299f * (((pxNext shr 16) and 0xFF) / 255f) +
                        0.587f * (((pxNext shr 8) and 0xFF) / 255f) +
                        0.114f * ((pxNext and 0xFF) / 255f)
                    edgeSum += w * abs(lum - lumNext)
                    edgeWeight += w
                }
            }
        }

        if (weightSum > 1e-6) {
            val invW = (1.0 / weightSum).toFloat()
            for (i in 0 until 36) out[i] *= invW
            val meanLum = (lumSum / weightSum).toFloat()
            val varLum = ((lumSqSum / weightSum) - meanLum * meanLum).coerceAtLeast(0.0)
            out[36] = meanLum
            out[37] = sqrt(varLum).toFloat() * 2f
            out[38] = (satSum / weightSum).toFloat()
            out[39] = (darkMass / weightSum).toFloat()
            out[40] = (lightMass / weightSum).toFloat()
            out[41] = if (edgeWeight > 1e-6) ((edgeSum / edgeWeight) * 4.0).toFloat().coerceIn(0f, 1f) else 0f
        }

        for (i in 0 until 36) {
            out[i] = sqrt(out[i].coerceAtLeast(0f))
        }
        return FaceClusteringEngine.l2Normalize(out)
    }

    /**
     * Extracts a 64-dimensional **spatial coat & marking descriptor** that divides the pet crop
     * into 3 vertical body bands (**upper/ears-head**, **middle/face**, **lower/chest-body**) plus
     * bi-color, spotting, and left-vs-right patch asymmetry features.
     *
     * Crucial for multi-pet households: separates a white bunny with brown ears from a solid white
     * bunny, a tuxedo cat (dark head + white chest) from a solid black cat, or two tabby/spotted pets!
     */
    fun computeSpatialCoatDescriptor(argbPixels: IntArray, width: Int, height: Int): FloatArray {
        val out = FloatArray(PET_SPATIAL_SLOTS)
        if (width <= 0 || height <= 0 || argbPixels.size < width * height) return out

        val zoneWeights = DoubleArray(3)
        val zoneLumSum = DoubleArray(3)
        val zoneSatSum = DoubleArray(3)
        val zoneDarkSum = DoubleArray(3)
        val zoneLightSum = DoubleArray(3)
        val zoneEdgeSum = DoubleArray(3)
        val zoneEdgeW = DoubleArray(3)

        var leftLumSum = 0.0
        var rightLumSum = 0.0
        var leftSatSum = 0.0
        var rightSatSum = 0.0
        var leftW = 0.0
        var rightW = 0.0

        val step = max(1, min(width, height) / 48)
        val invW = 1f / (width - 1).coerceAtLeast(1)
        val invH = 1f / (height - 1).coerceAtLeast(1)

        for (y in 0 until height step step) {
            val fy = y * invH
            if (fy < 0.08f || fy > 0.95f) continue
            val zone = when {
                fy < 0.37f -> 0 // Ears / head crown
                fy < 0.66f -> 1 // Face / muzzle / cheeks
                else -> 2       // Chest / bib / body
            }
            val zoneBase = zone * 16
            val rowOffset = y * width

            for (x in 0 until width step step) {
                val fx = x * invW
                if (fx < 0.12f || fx > 0.88f) continue
                // Horizontal Gaussian favors the pet body over side background strips
                val nx = (fx - 0.5f) / 0.38f
                val w = exp((-nx * nx * 1.4).coerceAtLeast(-8.0))

                val px = argbPixels[rowOffset + x]
                val r = ((px shr 16) and 0xFF) / 255f
                val g = ((px shr 8) and 0xFF) / 255f
                val b = (px and 0xFF) / 255f

                val maxC = maxOf(r, g, b)
                val minC = minOf(r, g, b)
                val delta = maxC - minC
                val sat = if (maxC > 1e-4f) delta / maxC else 0f
                val lum = 0.299f * r + 0.587f * g + 0.114f * b

                val hueDeg = when {
                    delta < 1e-4f -> 0f
                    maxC == r -> 60f * (((g - b) / delta) % 6f)
                    maxC == g -> 60f * (((b - r) / delta) + 2f)
                    else -> 60f * (((r - g) / delta) + 4f)
                }.let { if (it < 0f) it + 360f else it }

                // 8 hue bins (slots 0..7 in each zone)
                if (sat >= 0.14f) {
                    val hBin = ((hueDeg / 45f).toInt()).coerceIn(0, 7)
                    out[zoneBase + hBin] += (w * sat).toFloat()
                }
                // 6 lightness bins (slots 8..13 in each zone)
                val lBin = (lum * 6f).toInt().coerceIn(0, 5)
                out[zoneBase + 8 + lBin] += w.toFloat()

                zoneWeights[zone] += w
                zoneLumSum[zone] += w * lum
                zoneSatSum[zone] += w * sat
                if (lum < 0.26f) zoneDarkSum[zone] += w
                if (lum > 0.72f) zoneLightSum[zone] += w

                if (fx < 0.5f) {
                    leftLumSum += w * lum
                    leftSatSum += w * sat
                    leftW += w
                } else {
                    rightLumSum += w * lum
                    rightSatSum += w * sat
                    rightW += w
                }

                if (x + step < width) {
                    val pxNext = argbPixels[rowOffset + x + step]
                    val lumNext = 0.299f * (((pxNext shr 16) and 0xFF) / 255f) +
                        0.587f * (((pxNext shr 8) and 0xFF) / 255f) +
                        0.114f * ((pxNext and 0xFF) / 255f)
                    zoneEdgeSum[zone] += w * abs(lum - lumNext)
                    zoneEdgeW[zone] += w
                }
            }
        }

        val zLum = FloatArray(3)
        val zSat = FloatArray(3)
        val zDark = FloatArray(3)
        val zLight = FloatArray(3)
        val zEdge = FloatArray(3)
        for (z in 0 until 3) {
            val base = z * 16
            val wz = zoneWeights[z]
            if (wz > 1e-6) {
                val inv = (1.0 / wz).toFloat()
                for (i in 0 until 14) {
                    out[base + i] = sqrt((out[base + i] * inv).coerceAtLeast(0f))
                }
                zLum[z] = (zoneLumSum[z] / wz).toFloat()
                zSat[z] = (zoneSatSum[z] / wz).toFloat()
                zDark[z] = (zoneDarkSum[z] / wz).toFloat()
                zLight[z] = (zoneLightSum[z] / wz).toFloat()
                zEdge[z] = if (zoneEdgeW[z] > 1e-6) ((zoneEdgeSum[z] / zoneEdgeW[z]) * 4.0).toFloat().coerceIn(0f, 1f) else 0f
                out[base + 14] = zDark[z]
                out[base + 15] = zLight[z]
            }
        }

        // Cross-zone marking, bi-color, & asymmetry summary (slots 48..63)
        val totalDark = (zDark[0] + zDark[1] + zDark[2]) / 3f
        val totalLight = (zLight[0] + zLight[1] + zLight[2]) / 3f
        val leftLum = if (leftW > 1e-6) (leftLumSum / leftW).toFloat() else 0.5f
        val rightLum = if (rightW > 1e-6) (rightLumSum / rightW).toFloat() else 0.5f
        val leftSat = if (leftW > 1e-6) (leftSatSum / leftW).toFloat() else 0f
        val rightSat = if (rightW > 1e-6) (rightSatSum / rightW).toFloat() else 0f

        out[48] = zLum[0]
        out[49] = zLum[1]
        out[50] = zLum[2]
        out[51] = ((zLum[0] - zLum[2]) * 2.4f).coerceIn(-1.4f, 1.4f) // Head vs chest brightness (tuxedo / Dutch bunny!)
        out[52] = ((zLum[1] - zLum[0]) * 2.4f).coerceIn(-1.4f, 1.4f) // Face vs ears brightness (brown-eared white bunny!)
        out[53] = ((zLum[2] - zLum[1]) * 2.0f).coerceIn(-1.2f, 1.2f) // Chest vs face brightness
        out[54] = zSat[0] * 1.4f
        out[55] = zSat[1] * 1.4f
        out[56] = zSat[2] * 1.4f
        out[57] = ((zSat[0] - zSat[2]) * 2.4f).coerceIn(-1.4f, 1.4f) // Colored head/ears vs plain chest
        out[58] = zEdge[0]
        out[59] = zEdge[1]
        out[60] = zEdge[2]
        out[61] = (min(totalDark, totalLight) * 2.6f).coerceIn(0f, 1.3f) // Bi-color / tuxedo / spotted index
        out[62] = (abs(leftLum - rightLum) * 2.6f).coerceIn(0f, 1.3f)    // Patch / calico asymmetry
        out[63] = (abs(leftSat - rightSat) * 2.6f).coerceIn(0f, 1.3f)    // Color-patch asymmetry

        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun sampleForegroundMaskProb(
        mask: FloatArray?,
        maskW: Int,
        maskH: Int,
        x: Int,
        y: Int,
        width: Int,
        height: Int
    ): Float {
        if (mask == null || maskW <= 0 || maskH <= 0 || mask.size < maskW * maskH) return 1f
        val mx = ((x.toFloat() / width.coerceAtLeast(1)) * maskW).toInt().coerceIn(0, maskW - 1)
        val my = ((y.toFloat() / height.coerceAtLeast(1)) * maskH).toInt().coerceIn(0, maskH - 1)
        return mask[my * maskW + mx]
    }

    /**
     * Computes background-anchored Shades-of-Gray (`p = 6` Minkowski norm) illuminant gains from
     * exterior non-pet pixels (`alpha < 0.25`) when at least 24 valid exterior pixels exist,
     * falling back to saturation-guarded whole-crop highlights when the pet fills the entire box.
     * Prevents vivid orange/ginger or solid-black fur from fooling white balance!
     */
    internal fun computeBackgroundAnchoredIlluminantGains(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        pixelAlpha: FloatArray?,
        contentLeft: Int = 0,
        contentTop: Int = 0,
        contentWidth: Int = width,
        contentHeight: Int = height
    ): FloatArray = computeForegroundIlluminantGains(
        argbPixels = argbPixels,
        width = width,
        height = height,
        foregroundMask = pixelAlpha,
        maskWidth = if (pixelAlpha != null && pixelAlpha.size >= width * height) width else 0,
        maskHeight = if (pixelAlpha != null && pixelAlpha.size >= width * height) height else 0,
        useMask = pixelAlpha != null && pixelAlpha.size >= width * height,
        contentLeft = contentLeft,
        contentTop = contentTop,
        contentWidth = contentWidth,
        contentHeight = contentHeight
    )

    private fun computeForegroundIlluminantGains(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        foregroundMask: FloatArray?,
        maskWidth: Int,
        maskHeight: Int,
        useMask: Boolean,
        contentLeft: Int = 0,
        contentTop: Int = 0,
        contentWidth: Int = width,
        contentHeight: Int = height
    ): FloatArray {
        val xStart = contentLeft.coerceIn(0, width - 1)
        val yStart = contentTop.coerceIn(0, height - 1)
        val xEnd = (contentLeft + contentWidth).coerceIn(xStart + 1, width)
        val yEnd = (contentTop + contentHeight).coerceIn(yStart + 1, height)
        val step = max(1, min(xEnd - xStart, yEnd - yStart) / 40)
        val validMask = if (useMask && maskWidth >= 4 && maskHeight >= 4) {
            foregroundMask?.takeIf { it.size >= maskWidth * maskHeight }
        } else null

        if (validMask != null) {
            var bgSumR6 = 0.0
            var bgSumG6 = 0.0
            var bgSumB6 = 0.0
            var bgCount = 0
            val invH = 1f / height.coerceAtLeast(1)
            val invW = 1f / width.coerceAtLeast(1)
            for (y in yStart until yEnd step step) {
                val rowOff = y * width
                val my = ((y * invH) * maskHeight).toInt().coerceIn(0, maskHeight - 1)
                val mRow = my * maskWidth
                for (x in xStart until xEnd step step) {
                    val mx = ((x * invW) * maskWidth).toInt().coerceIn(0, maskWidth - 1)
                    if (validMask[mRow + mx] >= 0.25f) continue
                    val px = argbPixels[rowOff + x]
                    val rl = SRGB_TO_LINEAR_LUT[(px shr 16) and 0xFF]
                    val gl = SRGB_TO_LINEAR_LUT[(px shr 8) and 0xFF]
                    val bl = SRGB_TO_LINEAR_LUT[px and 0xFF]
                    val linY = 0.2126f * rl + 0.7152f * gl + 0.0722f * bl
                    if (linY < 0.04f || linY > 0.96f) continue
                    val r2 = rl.toDouble() * rl; val r6 = r2 * r2 * r2
                    val g2 = gl.toDouble() * gl; val g6 = g2 * g2 * g2
                    val b2 = bl.toDouble() * bl; val b6 = b2 * b2 * b2
                    bgSumR6 += r6
                    bgSumG6 += g6
                    bgSumB6 += b6
                    bgCount++
                }
            }
            if (bgCount >= 24) {
                val invBg = 1.0 / bgCount.toDouble()
                val eR = Math.pow(bgSumR6 * invBg, 1.0 / 6.0).toFloat().coerceAtLeast(0.02f)
                val eG = Math.pow(bgSumG6 * invBg, 1.0 / 6.0).toFloat().coerceAtLeast(0.02f)
                val eB = Math.pow(bgSumB6 * invBg, 1.0 / 6.0).toFloat().coerceAtLeast(0.02f)
                val maxC = maxOf(eR, eG, eB)
                val minC = minOf(eR, eG, eB)
                val sat = if (maxC > 1e-4f) (maxC - minC) / maxC else 0f
                val isWarmTungsten = eR >= eG * 1.05f && eG >= eB * 1.08f && sat <= 0.72f
                // Only trust exterior background as illuminant when it is neutral or warm tungsten
                // (walls, floors, sheets). Ignore vividly colored backgrounds like green grass, cyan
                // pet beds, or blue sky so they fall back to highlight white-patch on the full crop!
                if (sat <= 0.45f || isWarmTungsten) {
                    val strength = if (sat <= 0.38f) 0.84f else 0.78f
                    val meanE = (eR + eG + eB) / 3f
                    val gR = (1f + (meanE / eR - 1f) * strength).coerceIn(0.62f, 1.55f)
                    val gG = (1f + (meanE / eG - 1f) * strength).coerceIn(0.75f, 1.32f)
                    val gB = (1f + (meanE / eB - 1f) * strength).coerceIn(0.62f, 1.85f)
                    return floatArrayOf(gR, gG, gB)
                }
            }
        }

        val maxCap = (((yEnd - yStart + step - 1) / step) * ((xEnd - xStart + step - 1) / step)).coerceAtLeast(16)
        val lumSamples = FloatArray(maxCap)
        val rLinSamples = FloatArray(maxCap)
        val gLinSamples = FloatArray(maxCap)
        val bLinSamples = FloatArray(maxCap)
        var n = 0

        for (y in yStart until yEnd step step) {
            val rowOff = y * width
            for (x in xStart until xEnd step step) {
                val px = argbPixels[rowOff + x]
                val rl = SRGB_TO_LINEAR_LUT[(px shr 16) and 0xFF]
                val gl = SRGB_TO_LINEAR_LUT[(px shr 8) and 0xFF]
                val bl = SRGB_TO_LINEAR_LUT[px and 0xFF]
                val linY = 0.2126f * rl + 0.7152f * gl + 0.0722f * bl
                if (linY < 0.03f || linY > 0.96f) continue
                lumSamples[n] = linY
                rLinSamples[n] = rl
                gLinSamples[n] = gl
                bLinSamples[n] = bl
                n++
            }
        }
        if (n < 16) return floatArrayOf(1f, 1f, 1f)

        val topCount = max(8, (n * 0.14f).toInt()).coerceAtMost(n)
        // O(n) primitive quickselect partitioning the top-`topCount` brightest indices (zero boxing!)
        val idxArr = IntArray(n) { it }
        var lo = 0
        var hi = n - 1
        val targetK = topCount - 1
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            val pivot = lumSamples[idxArr[mid]]
            var i = lo
            var j = hi
            while (i <= j) {
                while (lumSamples[idxArr[i]] > pivot) i++
                while (lumSamples[idxArr[j]] < pivot) j--
                if (i <= j) {
                    val tmp = idxArr[i]; idxArr[i] = idxArr[j]; idxArr[j] = tmp
                    i++; j--
                }
            }
            if (targetK <= j) hi = j
            else if (targetK >= i) lo = i
            else break
        }
        var sumR = 0.0
        var sumG = 0.0
        var sumB = 0.0
        for (k in 0 until topCount) {
            val idx = idxArr[k]
            sumR += rLinSamples[idx]
            sumG += gLinSamples[idx]
            sumB += bLinSamples[idx]
        }
        val avgR = (sumR / topCount).toFloat().coerceAtLeast(0.02f)
        val avgG = (sumG / topCount).toFloat().coerceAtLeast(0.02f)
        val avgB = (sumB / topCount).toFloat().coerceAtLeast(0.02f)
        val maxC = maxOf(avgR, avgG, avgB)
        val minC = minOf(avgR, avgG, avgB)
        val topSat = if (maxC > 1e-4f) (maxC - minC) / maxC else 0f
        val isWarmTungstenLike = avgR >= avgG * 1.05f && avgG >= avgB * 1.10f && topSat <= 0.78f
        val strength = when {
            topSat <= 0.35f -> 0.80f
            isWarmTungstenLike -> 0.72f
            topSat <= 0.55f -> 0.42f
            else -> 0.16f
        }
        val meanTop = (avgR + avgG + avgB) / 3f
        val gR = (1f + (meanTop / avgR - 1f) * strength).coerceIn(0.62f, 1.55f)
        val gG = (1f + (meanTop / avgG - 1f) * strength).coerceIn(0.75f, 1.32f)
        val gB = (1f + (meanTop / avgB - 1f) * strength).coerceIn(0.62f, 1.85f)
        return floatArrayOf(gR, gG, gB)
    }

    /** Softly distributes [weight] across adjacent histogram bins to eliminate quantization cliff noise under lighting shifts. */
    private fun addSoftBin(hist: FloatArray, offset: Int, binCount: Int, pos: Float, weight: Float) {
        val clamped = pos.coerceIn(0f, (binCount - 1).toFloat())
        val i0 = clamped.toInt().coerceIn(0, binCount - 1)
        val i1 = (i0 + 1).coerceAtMost(binCount - 1)
        val frac = (clamped - i0).coerceIn(0f, 1f)
        hist[offset + i0] += weight * (1f - frac)
        hist[offset + i1] += weight * frac
    }

    /** Smooths a contiguous 1D histogram slice with a `[side, 1-2*side, side]` kernel so subtle white-balance or exposure drift stays tightly correlated. */
    private fun smoothHistogramRange(hist: FloatArray, offset: Int, binCount: Int, sideWeight: Float = 0.22f) {
        if (binCount < 3) return
        val midWeight = 1f - 2f * sideWeight
        val tmp = FloatArray(binCount)
        for (i in 0 until binCount) {
            val left = hist[offset + (i - 1).coerceAtLeast(0)]
            val mid = hist[offset + i]
            val right = hist[offset + (i + 1).coerceAtMost(binCount - 1)]
            tmp[i] = left * sideWeight + mid * midWeight + right * sideWeight
        }
        for (i in 0 until binCount) hist[offset + i] = tmp[i]
    }

    /** Bit-exact precomputed sRGB `[0..255]` -> linear light lookup table (eliminates ~15k `Math.pow` calls/pet). */
    private val SRGB_TO_LINEAR_LUT: FloatArray = FloatArray(256) { i ->
        val c = i / 255f
        if (c <= 0.04045f) c / 12.92f else Math.pow(((c + 0.055f) / 1.055f).toDouble(), 2.4).toFloat()
    }

    private fun srgbToLinear(c: Float): Float =
        if (c <= 0.04045f) c / 12.92f else Math.pow(((c + 0.055f) / 1.055f).toDouble(), 2.4).toFloat()

    private fun labF(t: Float): Float =
        if (t > 0.008856f) Math.cbrt(t.toDouble()).toFloat() else (7.787f * t + 16f / 116f)

    /** Fast bit-exact CIE-LAB conversion directly from 8-bit ARGB pixel using [SRGB_TO_LINEAR_LUT]. */
    private fun rgb8ToLab(
        r8: Int,
        g8: Int,
        b8: Int,
        outLab: FloatArray,
        gR: Float = 1f,
        gG: Float = 1f,
        gB: Float = 1f
    ) {
        val rl = (SRGB_TO_LINEAR_LUT[r8] * gR).coerceIn(0f, 1.15f)
        val gl = (SRGB_TO_LINEAR_LUT[g8] * gG).coerceIn(0f, 1.15f)
        val bl = (SRGB_TO_LINEAR_LUT[b8] * gB).coerceIn(0f, 1.15f)
        val x = (0.4124564f * rl + 0.3575761f * gl + 0.1804375f * bl) / 0.95047f
        val y = (0.2126729f * rl + 0.7151522f * gl + 0.0721750f * bl)
        val z = (0.0193339f * rl + 0.1191920f * gl + 0.9503041f * bl) / 1.08883f
        val fx = labF(x)
        val fy = labF(y)
        val fz = labF(z)
        outLab[0] = (116f * fy - 16f).coerceIn(0f, 100f)
        outLab[1] = (500f * (fx - fy)).coerceIn(-110f, 110f)
        outLab[2] = (200f * (fy - fz)).coerceIn(-110f, 110f)
    }

    /** Converts sRGB `[0..1]` with **linear-space** Von Kries gains to perceptual CIE-LAB (`L* in [0..100]`). */
    private fun rgbToLab(
        r: Float,
        g: Float,
        b: Float,
        outLab: FloatArray,
        gR: Float = 1f,
        gG: Float = 1f,
        gB: Float = 1f
    ) {
        val rl = (srgbToLinear(r.coerceIn(0f, 1f)) * gR).coerceIn(0f, 1.15f)
        val gl = (srgbToLinear(g.coerceIn(0f, 1f)) * gG).coerceIn(0f, 1.15f)
        val bl = (srgbToLinear(b.coerceIn(0f, 1f)) * gB).coerceIn(0f, 1.15f)
        // sRGB D65 -> XYZ
        val x = (0.4124564f * rl + 0.3575761f * gl + 0.1804375f * bl) / 0.95047f
        val y = (0.2126729f * rl + 0.7151522f * gl + 0.0721750f * bl)
        val z = (0.0193339f * rl + 0.1191920f * gl + 0.9503041f * bl) / 1.08883f
        val fx = labF(x)
        val fy = labF(y)
        val fz = labF(z)
        outLab[0] = (116f * fy - 16f).coerceIn(0f, 100f)
        outLab[1] = (500f * (fx - fy)).coerceIn(-110f, 110f)
        outLab[2] = (200f * (fy - fz)).coerceIn(-110f, 110f)
    }

    /**
     * Background-free, illumination-invariant 42-dim CIE-LAB fur/coat/plumage descriptor.
     *  - Ignores all non-animal exterior pixels (`maskProb < 0.45f`) when a YOLOv8n-seg mask is available,
     *    so the same pet on a cyan bed, wooden floor, or green lawn produces the same coat signature!
     *  - Applies saturation-guarded White-Patch chromatic adaptation before CIE-LAB binning so warm
     *    indoor lamps vs cool outdoor daylight stay tightly aligned.
     */
    fun computeMaskedLabCoatDescriptor(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        foregroundMask: FloatArray? = null,
        maskWidth: Int = 0,
        maskHeight: Int = 0
    ): FloatArray {
        val out = FloatArray(PET_COAT_SLOTS)
        if (width <= 0 || height <= 0 || argbPixels.size < width * height) return out

        val hasMask = foregroundMask != null && maskWidth > 0 && maskHeight > 0 && foregroundMask.size >= maskWidth * maskHeight
        val step = max(1, min(width, height) / 48)
        var maskFgCount = 0
        if (hasMask) {
            for (y in 0 until height step step) {
                for (x in 0 until width step step) {
                    if (sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x, y, width, height) >= 0.45f) {
                        maskFgCount++
                    }
                }
            }
        }
        val useMask = hasMask && maskFgCount >= 18
        val gains = computeForegroundIlluminantGains(argbPixels, width, height, foregroundMask, maskWidth, maskHeight, useMask)
        val gR = gains[0]
        val gG = gains[1]
        val gB = gains[2]

        val halfW = (width - 1).coerceAtLeast(1) * 0.5f
        val halfH = (height - 1).coerceAtLeast(1) * 0.5f
        val lab = FloatArray(3)
        var weightSum = 0.0
        var pigmentWeightSum = 0.0
        var nonWhiteWeightSum = 0.0
        var nonWhiteChromaSum = 0.0
        var lSum = 0.0
        var lSqSum = 0.0
        var chromaSum = 0.0
        var darkMass = 0.0
        var lightMass = 0.0
        var edgeSum = 0.0
        var edgeWeight = 0.0

        for (y in 0 until height step step) {
            val ny = (y - halfH) / halfH
            val rowOffset = y * width
            for (x in 0 until width step step) {
                val w: Double
                if (useMask) {
                    val mp = sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x, y, width, height)
                    if (mp < 0.45f) continue
                    w = mp.toDouble()
                } else {
                    val nx = (x - halfW) / halfW
                    val r2 = nx * nx + ny * ny
                    if (r2 > 1.05f) continue
                    w = exp((-r2 * 2.2).coerceAtLeast(-10.0))
                }

                val px = argbPixels[rowOffset + x]
                val r8 = (px shr 16) and 0xFF
                val g8 = (px shr 8) and 0xFF
                val b8 = px and 0xFF
                rgb8ToLab(r8, g8, b8, lab, gR = gR, gG = gG, gB = gB)
                val r = r8 * (1f / 255f)
                val g = g8 * (1f / 255f)
                val b = b8 * (1f / 255f)
                val lNorm = (lab[0] / 100f).coerceIn(0f, 1f)
                val aVal = lab[1]
                val bVal = lab[2]
                val chroma = (sqrt((aVal * aVal + bVal * bVal).toDouble()) / 90.0).toFloat().coerceIn(0f, 1f)

                // Mammal-focused CIE-LAB bin ranges: a* in [-20, +40] (5.5 ΔE/bin) & b* in [-20, +55]
                // (6.8 ΔE/bin) give ~2× sharper separation between black, gray, cream, brown tabby & ginger!
                // Attenuate pure-white chest/belly pixels in chroma channels so bicolor black-and-white
                // vs brown-grey-and-white cats are not drowned out by shared white fur!
                val lPos = lNorm * 11f
                val aPos = ((aVal + 20f) / 60f) * 11f
                val bPos = ((bVal + 20f) / 75f) * 11f
                val wf = w.toFloat()
                val isPureWhiteFur = lNorm > 0.76f && chroma < 0.08f
                val pigmentWf = if (isPureWhiteFur) wf * 0.35f else wf
                addSoftBin(out, 0, 12, lPos, wf)
                addSoftBin(out, 12, 12, aPos, pigmentWf)
                addSoftBin(out, 24, 12, bPos, pigmentWf)

                weightSum += w
                pigmentWeightSum += pigmentWf.toDouble()
                lSum += w * lNorm
                lSqSum += w * lNorm * lNorm
                chromaSum += w * chroma
                if (lNorm <= 0.74f) {
                    nonWhiteWeightSum += w
                    nonWhiteChromaSum += w * chroma
                }
                if (lNorm < 0.18f) darkMass += w
                if (lNorm > 0.72f) lightMass += w

                if (x + step < width) {
                    val nextIsFg = !useMask ||
                        sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x + step, y, width, height) >= 0.45f
                    if (nextIsFg) {
                        val pxN = argbPixels[rowOffset + x + step]
                        val rN = ((pxN shr 16) and 0xFF) / 255f
                        val gN = ((pxN shr 8) and 0xFF) / 255f
                        val bN = (pxN and 0xFF) / 255f
                        val lumCur = 0.299f * r + 0.587f * g + 0.114f * b
                        val lumNext = 0.299f * rN + 0.587f * gN + 0.114f * bN
                        edgeSum += w * abs(lumCur - lumNext)
                        edgeWeight += w
                    }
                }
            }
        }

        if (weightSum > 1e-6) {
            // Keep L* smoothing tighter ([0.14, 0.72, 0.14]) so jet-black fur never smears into
            // mid-tone brown/grey tabby fur while preserving lighting-shift resilience on a*/b*!
            smoothHistogramRange(out, 0, 12, sideWeight = 0.14f)
            smoothHistogramRange(out, 12, 12, sideWeight = 0.22f)
            smoothHistogramRange(out, 24, 12, sideWeight = 0.22f)
            val invW = (1.0 / weightSum).toFloat()
            val invPigmentW = if (pigmentWeightSum > 1e-6) (1.0 / pigmentWeightSum).toFloat() else invW
            for (i in 0 until 12) out[i] = sqrt((out[i] * invW).coerceAtLeast(0f))
            for (i in 12 until 36) out[i] = sqrt((out[i] * invPigmentW).coerceAtLeast(0f))
            val meanL = (lSum / weightSum).toFloat()
            val varL = ((lSqSum / weightSum) - meanL * meanL).coerceAtLeast(0.0)
            val useNonWhiteStats = nonWhiteWeightSum >= weightSum * 0.25
            out[36] = meanL
            out[37] = sqrt(varL).toFloat() * 2f
            out[38] = if (useNonWhiteStats) {
                (nonWhiteChromaSum / nonWhiteWeightSum).toFloat()
            } else {
                (chromaSum / weightSum).toFloat()
            }
            out[39] = if (useNonWhiteStats) {
                (darkMass / nonWhiteWeightSum).toFloat().coerceIn(0f, 1f)
            } else {
                (darkMass / weightSum).toFloat()
            }
            out[40] = (lightMass / weightSum).toFloat()
            out[41] = if (edgeWeight > 1e-6) ((edgeSum / edgeWeight) * 4.0).toFloat().coerceIn(0f, 1f) else 0f
        }
        return FaceClusteringEngine.l2Normalize(out)
    }

    /**
     * Background-free, white-balanced 64-dim spatial coat & marking descriptor aligned directly to
     * the foreground animal's vertical/horizontal mask extent (`ears/head`, `face/muzzle`, `chest/body`).
     */
    fun computeMaskedSpatialCoatDescriptor(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        foregroundMask: FloatArray? = null,
        maskWidth: Int = 0,
        maskHeight: Int = 0,
        cropAspectRatio: Float = 0f
    ): FloatArray {
        val out = FloatArray(PET_SPATIAL_SLOTS)
        if (width <= 0 || height <= 0 || argbPixels.size < width * height) return out

        val hasMask = foregroundMask != null && maskWidth > 0 && maskHeight > 0 && foregroundMask.size >= maskWidth * maskHeight
        val step = max(1, min(width, height) / 48)
        var fgMinX = width
        var fgMaxX = 0
        var fgMinY = height
        var fgMaxY = 0
        var maskFgCount = 0
        if (hasMask) {
            for (y in 0 until height step step) {
                for (x in 0 until width step step) {
                    if (sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x, y, width, height) >= 0.45f) {
                        maskFgCount++
                        if (x < fgMinX) fgMinX = x
                        if (x > fgMaxX) fgMaxX = x
                        if (y < fgMinY) fgMinY = y
                        if (y > fgMaxY) fgMaxY = y
                    }
                }
            }
        }
        val useMask = hasMask && maskFgCount >= 20 && (fgMaxX - fgMinX) >= 4 && (fgMaxY - fgMinY) >= 4
        if (!useMask) {
            fgMinX = (width * 0.12f).toInt()
            fgMaxX = (width * 0.88f).toInt().coerceAtLeast(fgMinX + 1)
            fgMinY = (height * 0.08f).toInt()
            fgMaxY = (height * 0.95f).toInt().coerceAtLeast(fgMinY + 1)
        }
        val gains = computeForegroundIlluminantGains(argbPixels, width, height, foregroundMask, maskWidth, maskHeight, useMask)
        val gR = gains[0]
        val gG = gains[1]
        val gB = gains[2]

        val zoneWeights = DoubleArray(3)
        val zoneLumSum = DoubleArray(3)
        val zoneChromaSum = DoubleArray(3)
        val zoneDarkSum = DoubleArray(3)
        val zoneLightSum = DoubleArray(3)
        val zoneEdgeSum = DoubleArray(3)
        val zoneEdgeW = DoubleArray(3)

        var leftLumSum = 0.0
        var rightLumSum = 0.0
        var leftChromaSum = 0.0
        var rightChromaSum = 0.0
        var leftW = 0.0
        var rightW = 0.0

        val spanX = (fgMaxX - fgMinX).coerceAtLeast(1).toFloat()
        val spanY = (fgMaxY - fgMinY).coerceAtLeast(1).toFloat()
        // Account for true physical crop aspect ratio (since callers often pass square 112×112 crops!)
        // so horizontal lying pets reliably trigger horizontal major-axis partitioning in production!
        val physAspect = when {
            cropAspectRatio > 0.1f -> cropAspectRatio
            useMask && maskWidth > 0 && maskHeight > 0 -> maskWidth.toFloat() / maskHeight.toFloat()
            else -> width.toFloat() / height.coerceAtLeast(1).toFloat()
        }
        val physSpanX = (spanX / width.coerceAtLeast(1).toFloat()) * physAspect
        val physSpanY = spanY / height.coerceAtLeast(1).toFloat()
        val useHorizontalAxis = physSpanX > physSpanY * 1.25f
        val lab = FloatArray(3)

        for (y in fgMinY..min(height - 1, fgMaxY) step step) {
            val fy = ((y - fgMinY) / spanY).coerceIn(0f, 1f)
            val rowOffset = y * width

            for (x in fgMinX..min(width - 1, fgMaxX) step step) {
                val fx = ((x - fgMinX) / spanX).coerceIn(0f, 1f)
                val axisCoord = if (useHorizontalAxis) fx else fy
                val zone = when {
                    axisCoord < 0.34f -> 0
                    axisCoord < 0.67f -> 1
                    else -> 2
                }
                val zoneBase = zone * 16
                val w: Double
                if (useMask) {
                    val mp = sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x, y, width, height)
                    if (mp < 0.45f) continue
                    w = mp.toDouble()
                } else {
                    val crossCoord = if (useHorizontalAxis) fy else fx
                    val nx = (crossCoord - 0.5f) / 0.5f
                    w = exp((-nx * nx * 1.4).coerceAtLeast(-8.0))
                }

                val px = argbPixels[rowOffset + x]
                val r8 = (px shr 16) and 0xFF
                val g8 = (px shr 8) and 0xFF
                val b8 = px and 0xFF
                rgb8ToLab(r8, g8, b8, lab, gR = gR, gG = gG, gB = gB)
                val r = r8 * (1f / 255f)
                val g = g8 * (1f / 255f)
                val b = b8 * (1f / 255f)
                val lNorm = (lab[0] / 100f).coerceIn(0f, 1f)
                val aVal = lab[1]
                val bVal = lab[2]
                val chroma = (sqrt((aVal * aVal + bVal * bVal).toDouble()) / 90.0).toFloat().coerceIn(0f, 1f)

                // 4 mammal-focused a* bins + 4 b* bins (slots 0..7) + 6 lightness bins (slots 8..13) per zone
                val wf = w.toFloat()
                addSoftBin(out, zoneBase, 4, ((aVal + 20f) / 60f) * 3f, wf)
                addSoftBin(out, zoneBase + 4, 4, ((bVal + 20f) / 75f) * 3f, wf)
                addSoftBin(out, zoneBase + 8, 6, lNorm * 5f, wf)

                zoneWeights[zone] += w
                zoneLumSum[zone] += w * lNorm
                zoneChromaSum[zone] += w * chroma
                if (lNorm < 0.26f) zoneDarkSum[zone] += w
                if (lNorm > 0.72f) zoneLightSum[zone] += w

                if (fx < 0.5f) {
                    leftLumSum += w * lNorm
                    leftChromaSum += w * chroma
                    leftW += w
                } else {
                    rightLumSum += w * lNorm
                    rightChromaSum += w * chroma
                    rightW += w
                }

                if (x + step < width) {
                    val nextFg = !useMask ||
                        sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x + step, y, width, height) >= 0.45f
                    if (nextFg) {
                        val pxN = argbPixels[rowOffset + x + step]
                        val lumCur = 0.299f * r + 0.587f * g + 0.114f * b
                        val lumNext = 0.299f * (((pxN shr 16) and 0xFF) / 255f) +
                            0.587f * (((pxN shr 8) and 0xFF) / 255f) +
                            0.114f * ((pxN and 0xFF) / 255f)
                        zoneEdgeSum[zone] += w * abs(lumCur - lumNext)
                        zoneEdgeW[zone] += w
                    }
                }
            }
        }

        val zLum = FloatArray(3)
        val zChroma = FloatArray(3)
        val zDark = FloatArray(3)
        val zLight = FloatArray(3)
        val zEdge = FloatArray(3)
        for (z in 0 until 3) {
            val base = z * 16
            val wz = zoneWeights[z]
            if (wz > 1e-6) {
                val inv = (1.0 / wz).toFloat()
                for (i in 0 until 14) {
                    out[base + i] = sqrt((out[base + i] * inv).coerceAtLeast(0f))
                }
                zLum[z] = (zoneLumSum[z] / wz).toFloat()
                zChroma[z] = (zoneChromaSum[z] / wz).toFloat()
                zDark[z] = (zoneDarkSum[z] / wz).toFloat()
                zLight[z] = (zoneLightSum[z] / wz).toFloat()
                zEdge[z] = if (zoneEdgeW[z] > 1e-6) ((zoneEdgeSum[z] / zoneEdgeW[z]) * 4.0).toFloat().coerceIn(0f, 1f) else 0f
                out[base + 14] = zDark[z]
                out[base + 15] = zLight[z]
            }
        }

        // Canonicalize outer zones (0 = darker end, 2 = lighter end) with 0.04 hysteresis so
        // uniform coats don't flip orientation continuously across small lighting shifts.
        if (zLum[2] + 0.04f < zLum[0]) {
            for (k in 0 until 16) {
                val tmp = out[k]
                out[k] = out[32 + k]
                out[32 + k] = tmp
            }
            fun swap(arr: FloatArray) {
                val t = arr[0]; arr[0] = arr[2]; arr[2] = t
            }
            swap(zLum); swap(zChroma); swap(zDark); swap(zLight); swap(zEdge)
        }

        val totalDark = (zDark[0] + zDark[1] + zDark[2]) / 3f
        val totalLight = (zLight[0] + zLight[1] + zLight[2]) / 3f
        val leftLum = if (leftW > 1e-6) (leftLumSum / leftW).toFloat() else 0.5f
        val rightLum = if (rightW > 1e-6) (rightLumSum / rightW).toFloat() else 0.5f
        val leftChroma = if (leftW > 1e-6) (leftChromaSum / leftW).toFloat() else 0f
        val rightChroma = if (rightW > 1e-6) (rightChromaSum / rightW).toFloat() else 0f

        out[48] = zLum[0]
        out[49] = zLum[1]
        out[50] = zLum[2]
        out[51] = ((zLum[2] - zLum[0]) * 2.4f).coerceIn(0f, 1.4f)
        out[52] = ((zLum[1] - zLum[0]) * 2.4f).coerceIn(-1.4f, 1.4f)
        out[53] = ((zLum[2] - zLum[1]) * 2.0f).coerceIn(-1.2f, 1.2f)
        out[54] = zChroma[0] * 1.4f
        out[55] = zChroma[1] * 1.4f
        out[56] = zChroma[2] * 1.4f
        out[57] = ((zChroma[2] - zChroma[0]) * 2.4f).coerceIn(-1.4f, 1.4f)
        out[58] = zEdge[0]
        out[59] = zEdge[1]
        out[60] = zEdge[2]
        out[61] = (min(totalDark, totalLight) * 2.6f).coerceIn(0f, 1.3f)
        out[62] = (abs(leftLum - rightLum) * 2.6f).coerceIn(0f, 1.3f)
        out[63] = (abs(leftChroma - rightChroma) * 2.6f).coerceIn(0f, 1.3f)

        return FaceClusteringEngine.l2Normalize(out)
    }

    /**
     * Single-pass combined coat (`42-d`) + spatial (`64-d`) extractor sharing foreground mask scan,
     * illuminant gains, and CIE-LAB conversion when mask validity agrees — ~2x faster than running
     * both separately with identical numerical output!
     */
    fun computeMaskedCoatAndSpatialDescriptors(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        foregroundMask: FloatArray? = null,
        maskWidth: Int = 0,
        maskHeight: Int = 0,
        cropAspectRatio: Float = 0f
    ): Pair<FloatArray, FloatArray> {
        if (width <= 0 || height <= 0 || argbPixels.size < width * height) {
            return FloatArray(PET_COAT_SLOTS) to FloatArray(PET_SPATIAL_SLOTS)
        }
        val hasMask = foregroundMask != null && maskWidth > 0 && maskHeight > 0 && foregroundMask.size >= maskWidth * maskHeight
        val step = max(1, min(width, height) / 48)
        var fgMinX = width
        var fgMaxX = 0
        var fgMinY = height
        var fgMaxY = 0
        var maskFgCount = 0
        if (hasMask) {
            for (y in 0 until height step step) {
                for (x in 0 until width step step) {
                    if (sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x, y, width, height) >= 0.45f) {
                        maskFgCount++
                        if (x < fgMinX) fgMinX = x
                        if (x > fgMaxX) fgMaxX = x
                        if (y < fgMinY) fgMinY = y
                        if (y > fgMaxY) fgMaxY = y
                    }
                }
            }
        }
        val useMaskCoat = hasMask && maskFgCount >= 18
        val useMaskSpatial = hasMask && maskFgCount >= 20 && (fgMaxX - fgMinX) >= 4 && (fgMaxY - fgMinY) >= 4
        if (useMaskCoat != useMaskSpatial) {
            // Rare edge case (18..19 fg pixels or degenerate thin mask): delegate individually for 100% parity
            return computeMaskedLabCoatDescriptor(argbPixels, width, height, foregroundMask, maskWidth, maskHeight) to
                computeMaskedSpatialCoatDescriptor(argbPixels, width, height, foregroundMask, maskWidth, maskHeight, cropAspectRatio)
        }
        val gains = computeForegroundIlluminantGains(argbPixels, width, height, foregroundMask, maskWidth, maskHeight, useMaskCoat)
        // True single-pass fused CIE-LAB loop whenever spatial sampling grid aligns with the
        // coat sampling grid (always true when `useMaskCoat` is true or `step == 1`), halving
        // `rgb8ToLab` (`3 × Math.cbrt`) & foreground mask sampling calls with bit-identical output!
        val spMinX = if (useMaskCoat) fgMinX else (width * 0.12f).toInt()
        val spMaxX = if (useMaskCoat) fgMaxX else (width * 0.88f).toInt().coerceAtLeast(spMinX + 1)
        val spMinY = if (useMaskCoat) fgMinY else (height * 0.08f).toInt()
        val spMaxY = if (useMaskCoat) fgMaxY else (height * 0.95f).toInt().coerceAtLeast(spMinY + 1)
        if (spMinX % step == 0 && spMinY % step == 0) {
            return computeMaskedCoatAndSpatialFused(
                argbPixels = argbPixels,
                width = width,
                height = height,
                foregroundMask = foregroundMask,
                maskWidth = maskWidth,
                maskHeight = maskHeight,
                cropAspectRatio = cropAspectRatio,
                step = step,
                useMask = useMaskCoat,
                fgMinX = spMinX,
                fgMaxX = spMaxX,
                fgMinY = spMinY,
                fgMaxY = spMaxY,
                gains = gains
            )
        }
        val coat = computeMaskedLabCoatDescriptorInternal(
            argbPixels = argbPixels,
            width = width,
            height = height,
            foregroundMask = foregroundMask,
            maskWidth = maskWidth,
            maskHeight = maskHeight,
            step = step,
            useMask = useMaskCoat,
            gains = gains
        )
        val spatial = computeMaskedSpatialCoatDescriptorInternal(
            argbPixels = argbPixels,
            width = width,
            height = height,
            foregroundMask = foregroundMask,
            maskWidth = maskWidth,
            maskHeight = maskHeight,
            cropAspectRatio = cropAspectRatio,
            step = step,
            useMask = useMaskSpatial,
            initFgMinX = fgMinX,
            initFgMaxX = fgMaxX,
            initFgMinY = fgMinY,
            initFgMaxY = fgMaxY,
            gains = gains
        )
        return coat to spatial
    }

    /**
     * True single-pass fused coat (`42-d`) + spatial (`64-d`) extractor sharing foreground mask
     * checks and CIE-LAB `rgb8ToLab` (`3 × Math.cbrt`) conversions on every foreground pixel.
     */
    private fun computeMaskedCoatAndSpatialFused(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        foregroundMask: FloatArray?,
        maskWidth: Int,
        maskHeight: Int,
        cropAspectRatio: Float,
        step: Int,
        useMask: Boolean,
        fgMinX: Int,
        fgMaxX: Int,
        fgMinY: Int,
        fgMaxY: Int,
        gains: FloatArray
    ): Pair<FloatArray, FloatArray> {
        val coatOut = FloatArray(PET_COAT_SLOTS)
        val spatialOut = FloatArray(PET_SPATIAL_SLOTS)
        val gR = gains[0]
        val gG = gains[1]
        val gB = gains[2]
        val halfW = (width - 1).coerceAtLeast(1) * 0.5f
        val halfH = (height - 1).coerceAtLeast(1) * 0.5f
        val spanX = (fgMaxX - fgMinX).coerceAtLeast(1).toFloat()
        val spanY = (fgMaxY - fgMinY).coerceAtLeast(1).toFloat()
        val physAspect = when {
            cropAspectRatio > 0.1f -> cropAspectRatio
            useMask && maskWidth > 0 && maskHeight > 0 -> maskWidth.toFloat() / maskHeight.toFloat()
            else -> width.toFloat() / height.coerceAtLeast(1).toFloat()
        }
        val physSpanX = (spanX / width.coerceAtLeast(1).toFloat()) * physAspect
        val physSpanY = spanY / height.coerceAtLeast(1).toFloat()
        val useHorizontalAxis = physSpanX > physSpanY * 1.25f

        val lab = FloatArray(3)
        var weightSum = 0.0
        var pigmentWeightSum = 0.0
        var nonWhiteWeightSum = 0.0
        var nonWhiteChromaSum = 0.0
        var lSum = 0.0
        var lSqSum = 0.0
        var chromaSum = 0.0
        var darkMass = 0.0
        var lightMass = 0.0
        var edgeSum = 0.0
        var edgeWeight = 0.0

        val zoneWeights = DoubleArray(3)
        val zoneLumSum = DoubleArray(3)
        val zoneChromaSum = DoubleArray(3)
        val zoneDarkSum = DoubleArray(3)
        val zoneLightSum = DoubleArray(3)
        val zoneEdgeSum = DoubleArray(3)
        val zoneEdgeW = DoubleArray(3)
        var leftLumSum = 0.0
        var rightLumSum = 0.0
        var leftChromaSum = 0.0
        var rightChromaSum = 0.0
        var leftW = 0.0
        var rightW = 0.0

        val spMaxXClamped = min(width - 1, fgMaxX)
        val spMaxYClamped = min(height - 1, fgMaxY)

        for (y in 0 until height step step) {
            val ny = (y - halfH) / halfH
            val inSpY = y in fgMinY..spMaxYClamped
            val fy = if (inSpY) ((y - fgMinY) / spanY).coerceIn(0f, 1f) else 0f
            val rowOffset = y * width
            for (x in 0 until width step step) {
                val inSp = inSpY && x in fgMinX..spMaxXClamped
                val coatW: Double
                val spW: Double
                if (useMask) {
                    val mp = sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x, y, width, height)
                    if (mp < 0.45f) continue
                    coatW = mp.toDouble()
                    spW = if (inSp) coatW else 0.0
                } else {
                    val nx = (x - halfW) / halfW
                    val r2 = nx * nx + ny * ny
                    coatW = if (r2 <= 1.05f) exp((-r2 * 2.2).coerceAtLeast(-10.0)) else 0.0
                    spW = if (inSp) {
                        val fx = ((x - fgMinX) / spanX).coerceIn(0f, 1f)
                        val crossCoord = if (useHorizontalAxis) fy else fx
                        val cnx = (crossCoord - 0.5f) / 0.5f
                        exp((-cnx * cnx * 1.4).coerceAtLeast(-8.0))
                    } else 0.0
                    if (coatW <= 0.0 && spW <= 0.0) continue
                }
                val px = argbPixels[rowOffset + x]
                val r8 = (px shr 16) and 0xFF
                val g8 = (px shr 8) and 0xFF
                val b8 = px and 0xFF
                rgb8ToLab(r8, g8, b8, lab, gR = gR, gG = gG, gB = gB)
                val lNorm = (lab[0] / 100f).coerceIn(0f, 1f)
                val aVal = lab[1]
                val bVal = lab[2]
                val chroma = (sqrt((aVal * aVal + bVal * bVal).toDouble()) / 90.0).toFloat().coerceIn(0f, 1f)

                var lumDiff = -1f
                if (x + step < width) {
                    val nextFg = !useMask ||
                        sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x + step, y, width, height) >= 0.45f
                    if (nextFg) {
                        val pxN = argbPixels[rowOffset + x + step]
                        val lumCur = (0.299f * r8 + 0.587f * g8 + 0.114f * b8) * (1f / 255f)
                        val lumNext = (0.299f * ((pxN shr 16) and 0xFF) + 0.587f * ((pxN shr 8) and 0xFF) + 0.114f * (pxN and 0xFF)) * (1f / 255f)
                        lumDiff = abs(lumCur - lumNext)
                    }
                }

                if (coatW > 0.0) {
                    val wf = coatW.toFloat()
                    val isPureWhiteFur = lNorm > 0.76f && chroma < 0.08f
                    val pigmentWf = if (isPureWhiteFur) wf * 0.35f else wf
                    addSoftBin(coatOut, 0, 12, lNorm * 11f, wf)
                    addSoftBin(coatOut, 12, 12, ((aVal + 20f) / 60f) * 11f, pigmentWf)
                    addSoftBin(coatOut, 24, 12, ((bVal + 20f) / 75f) * 11f, pigmentWf)
                    weightSum += coatW
                    pigmentWeightSum += pigmentWf.toDouble()
                    lSum += coatW * lNorm
                    lSqSum += coatW * lNorm * lNorm
                    chromaSum += coatW * chroma
                    if (lNorm <= 0.74f) {
                        nonWhiteWeightSum += coatW
                        nonWhiteChromaSum += coatW * chroma
                    }
                    if (lNorm < 0.18f) darkMass += coatW
                    if (lNorm > 0.72f) lightMass += coatW
                    if (lumDiff >= 0f) {
                        edgeSum += coatW * lumDiff
                        edgeWeight += coatW
                    }
                }

                if (spW > 0.0) {
                    val fx = ((x - fgMinX) / spanX).coerceIn(0f, 1f)
                    val axisCoord = if (useHorizontalAxis) fx else fy
                    val zone = when {
                        axisCoord < 0.34f -> 0
                        axisCoord < 0.67f -> 1
                        else -> 2
                    }
                    val zoneBase = zone * 16
                    val wf = spW.toFloat()
                    addSoftBin(spatialOut, zoneBase, 4, ((aVal + 20f) / 60f) * 3f, wf)
                    addSoftBin(spatialOut, zoneBase + 4, 4, ((bVal + 20f) / 75f) * 3f, wf)
                    addSoftBin(spatialOut, zoneBase + 8, 6, lNorm * 5f, wf)
                    zoneWeights[zone] += spW
                    zoneLumSum[zone] += spW * lNorm
                    zoneChromaSum[zone] += spW * chroma
                    if (lNorm < 0.26f) zoneDarkSum[zone] += spW
                    if (lNorm > 0.72f) zoneLightSum[zone] += spW
                    if (fx < 0.5f) {
                        leftLumSum += spW * lNorm; leftChromaSum += spW * chroma; leftW += spW
                    } else {
                        rightLumSum += spW * lNorm; rightChromaSum += spW * chroma; rightW += spW
                    }
                    if (lumDiff >= 0f) {
                        zoneEdgeSum[zone] += spW * lumDiff
                        zoneEdgeW[zone] += spW
                    }
                }
            }
        }

        if (weightSum > 1e-6) {
            smoothHistogramRange(coatOut, 0, 12, sideWeight = 0.14f)
            smoothHistogramRange(coatOut, 12, 12, sideWeight = 0.22f)
            smoothHistogramRange(coatOut, 24, 12, sideWeight = 0.22f)
            val invW = (1.0 / weightSum).toFloat()
            val invPigmentW = if (pigmentWeightSum > 1e-6) (1.0 / pigmentWeightSum).toFloat() else invW
            for (i in 0 until 12) coatOut[i] = sqrt((coatOut[i] * invW).coerceAtLeast(0f))
            for (i in 12 until 36) coatOut[i] = sqrt((coatOut[i] * invPigmentW).coerceAtLeast(0f))
            val meanL = (lSum / weightSum).toFloat()
            val varL = ((lSqSum / weightSum) - meanL * meanL).coerceAtLeast(0.0)
            val useNonWhiteStats = nonWhiteWeightSum >= weightSum * 0.25
            coatOut[36] = meanL
            coatOut[37] = sqrt(varL).toFloat() * 2f
            coatOut[38] = if (useNonWhiteStats) (nonWhiteChromaSum / nonWhiteWeightSum).toFloat() else (chromaSum / weightSum).toFloat()
            coatOut[39] = if (useNonWhiteStats) (darkMass / nonWhiteWeightSum).toFloat().coerceIn(0f, 1f) else (darkMass / weightSum).toFloat()
            coatOut[40] = (lightMass / weightSum).toFloat()
            coatOut[41] = if (edgeWeight > 1e-6) ((edgeSum / edgeWeight) * 4.0).toFloat().coerceIn(0f, 1f) else 0f
        }

        val zLum = FloatArray(3)
        val zChroma = FloatArray(3)
        val zDark = FloatArray(3)
        val zLight = FloatArray(3)
        val zEdge = FloatArray(3)
        for (z in 0 until 3) {
            val base = z * 16
            val wz = zoneWeights[z]
            if (wz > 1e-6) {
                val inv = (1.0 / wz).toFloat()
                for (i in 0 until 14) spatialOut[base + i] = sqrt((spatialOut[base + i] * inv).coerceAtLeast(0f))
                zLum[z] = (zoneLumSum[z] / wz).toFloat()
                zChroma[z] = (zoneChromaSum[z] / wz).toFloat()
                zDark[z] = (zoneDarkSum[z] / wz).toFloat()
                zLight[z] = (zoneLightSum[z] / wz).toFloat()
                zEdge[z] = if (zoneEdgeW[z] > 1e-6) ((zoneEdgeSum[z] / zoneEdgeW[z]) * 4.0).toFloat().coerceIn(0f, 1f) else 0f
                spatialOut[base + 14] = zDark[z]
                spatialOut[base + 15] = zLight[z]
            }
        }
        if (zLum[2] + 0.04f < zLum[0]) {
            for (k in 0 until 16) {
                val tmp = spatialOut[k]; spatialOut[k] = spatialOut[32 + k]; spatialOut[32 + k] = tmp
            }
            fun swap(arr: FloatArray) { val t = arr[0]; arr[0] = arr[2]; arr[2] = t }
            swap(zLum); swap(zChroma); swap(zDark); swap(zLight); swap(zEdge)
        }
        val totalDark = (zDark[0] + zDark[1] + zDark[2]) / 3f
        val totalLight = (zLight[0] + zLight[1] + zLight[2]) / 3f
        val leftLum = if (leftW > 1e-6) (leftLumSum / leftW).toFloat() else 0.5f
        val rightLum = if (rightW > 1e-6) (rightLumSum / rightW).toFloat() else 0.5f
        val leftChroma = if (leftW > 1e-6) (leftChromaSum / leftW).toFloat() else 0f
        val rightChroma = if (rightW > 1e-6) (rightChromaSum / rightW).toFloat() else 0f
        spatialOut[48] = zLum[0]; spatialOut[49] = zLum[1]; spatialOut[50] = zLum[2]
        spatialOut[51] = ((zLum[2] - zLum[0]) * 2.4f).coerceIn(0f, 1.4f)
        spatialOut[52] = ((zLum[1] - zLum[0]) * 2.4f).coerceIn(-1.4f, 1.4f)
        spatialOut[53] = ((zLum[2] - zLum[1]) * 2.0f).coerceIn(-1.2f, 1.2f)
        spatialOut[54] = zChroma[0] * 1.4f; spatialOut[55] = zChroma[1] * 1.4f; spatialOut[56] = zChroma[2] * 1.4f
        spatialOut[57] = ((zChroma[2] - zChroma[0]) * 2.4f).coerceIn(-1.4f, 1.4f)
        spatialOut[58] = zEdge[0]; spatialOut[59] = zEdge[1]; spatialOut[60] = zEdge[2]
        spatialOut[61] = (min(totalDark, totalLight) * 2.6f).coerceIn(0f, 1.3f)
        spatialOut[62] = (abs(leftLum - rightLum) * 2.6f).coerceIn(0f, 1.3f)
        spatialOut[63] = (abs(leftChroma - rightChroma) * 2.6f).coerceIn(0f, 1.3f)
        return FaceClusteringEngine.l2Normalize(coatOut) to FaceClusteringEngine.l2Normalize(spatialOut)
    }

    private fun computeMaskedLabCoatDescriptorInternal(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        foregroundMask: FloatArray?,
        maskWidth: Int,
        maskHeight: Int,
        step: Int,
        useMask: Boolean,
        gains: FloatArray
    ): FloatArray {
        val out = FloatArray(PET_COAT_SLOTS)
        val gR = gains[0]
        val gG = gains[1]
        val gB = gains[2]
        val halfW = (width - 1).coerceAtLeast(1) * 0.5f
        val halfH = (height - 1).coerceAtLeast(1) * 0.5f
        val lab = FloatArray(3)
        var weightSum = 0.0
        var pigmentWeightSum = 0.0
        var nonWhiteWeightSum = 0.0
        var nonWhiteChromaSum = 0.0
        var lSum = 0.0
        var lSqSum = 0.0
        var chromaSum = 0.0
        var darkMass = 0.0
        var lightMass = 0.0
        var edgeSum = 0.0
        var edgeWeight = 0.0

        for (y in 0 until height step step) {
            val ny = (y - halfH) / halfH
            val rowOffset = y * width
            for (x in 0 until width step step) {
                val w: Double
                if (useMask) {
                    val mp = sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x, y, width, height)
                    if (mp < 0.45f) continue
                    w = mp.toDouble()
                } else {
                    val nx = (x - halfW) / halfW
                    val r2 = nx * nx + ny * ny
                    if (r2 > 1.05f) continue
                    w = exp((-r2 * 2.2).coerceAtLeast(-10.0))
                }
                val px = argbPixels[rowOffset + x]
                val r8 = (px shr 16) and 0xFF
                val g8 = (px shr 8) and 0xFF
                val b8 = px and 0xFF
                rgb8ToLab(r8, g8, b8, lab, gR = gR, gG = gG, gB = gB)
                val lNorm = (lab[0] / 100f).coerceIn(0f, 1f)
                val aVal = lab[1]
                val bVal = lab[2]
                val chroma = (sqrt((aVal * aVal + bVal * bVal).toDouble()) / 90.0).toFloat().coerceIn(0f, 1f)
                val lPos = lNorm * 11f
                val aPos = ((aVal + 20f) / 60f) * 11f
                val bPos = ((bVal + 20f) / 75f) * 11f
                val wf = w.toFloat()
                val isPureWhiteFur = lNorm > 0.76f && chroma < 0.08f
                val pigmentWf = if (isPureWhiteFur) wf * 0.35f else wf
                addSoftBin(out, 0, 12, lPos, wf)
                addSoftBin(out, 12, 12, aPos, pigmentWf)
                addSoftBin(out, 24, 12, bPos, pigmentWf)
                weightSum += w
                pigmentWeightSum += pigmentWf.toDouble()
                lSum += w * lNorm
                lSqSum += w * lNorm * lNorm
                chromaSum += w * chroma
                if (lNorm <= 0.74f) {
                    nonWhiteWeightSum += w
                    nonWhiteChromaSum += w * chroma
                }
                if (lNorm < 0.18f) darkMass += w
                if (lNorm > 0.72f) lightMass += w
                if (x + step < width) {
                    val nextIsFg = !useMask ||
                        sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x + step, y, width, height) >= 0.45f
                    if (nextIsFg) {
                        val pxN = argbPixels[rowOffset + x + step]
                        val lumCur = (0.299f * r8 + 0.587f * g8 + 0.114f * b8) * (1f / 255f)
                        val lumNext = (0.299f * ((pxN shr 16) and 0xFF) + 0.587f * ((pxN shr 8) and 0xFF) + 0.114f * (pxN and 0xFF)) * (1f / 255f)
                        edgeSum += w * abs(lumCur - lumNext)
                        edgeWeight += w
                    }
                }
            }
        }
        if (weightSum > 1e-6) {
            smoothHistogramRange(out, 0, 12, sideWeight = 0.14f)
            smoothHistogramRange(out, 12, 12, sideWeight = 0.22f)
            smoothHistogramRange(out, 24, 12, sideWeight = 0.22f)
            val invW = (1.0 / weightSum).toFloat()
            val invPigmentW = if (pigmentWeightSum > 1e-6) (1.0 / pigmentWeightSum).toFloat() else invW
            for (i in 0 until 12) out[i] = sqrt((out[i] * invW).coerceAtLeast(0f))
            for (i in 12 until 36) out[i] = sqrt((out[i] * invPigmentW).coerceAtLeast(0f))
            val meanL = (lSum / weightSum).toFloat()
            val varL = ((lSqSum / weightSum) - meanL * meanL).coerceAtLeast(0.0)
            val useNonWhiteStats = nonWhiteWeightSum >= weightSum * 0.25
            out[36] = meanL
            out[37] = sqrt(varL).toFloat() * 2f
            out[38] = if (useNonWhiteStats) (nonWhiteChromaSum / nonWhiteWeightSum).toFloat() else (chromaSum / weightSum).toFloat()
            out[39] = if (useNonWhiteStats) (darkMass / nonWhiteWeightSum).toFloat().coerceIn(0f, 1f) else (darkMass / weightSum).toFloat()
            out[40] = (lightMass / weightSum).toFloat()
            out[41] = if (edgeWeight > 1e-6) ((edgeSum / edgeWeight) * 4.0).toFloat().coerceIn(0f, 1f) else 0f
        }
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun computeMaskedSpatialCoatDescriptorInternal(
        argbPixels: IntArray,
        width: Int,
        height: Int,
        foregroundMask: FloatArray?,
        maskWidth: Int,
        maskHeight: Int,
        cropAspectRatio: Float,
        step: Int,
        useMask: Boolean,
        initFgMinX: Int,
        initFgMaxX: Int,
        initFgMinY: Int,
        initFgMaxY: Int,
        gains: FloatArray
    ): FloatArray {
        val out = FloatArray(PET_SPATIAL_SLOTS)
        var fgMinX = initFgMinX
        var fgMaxX = initFgMaxX
        var fgMinY = initFgMinY
        var fgMaxY = initFgMaxY
        if (!useMask) {
            fgMinX = (width * 0.12f).toInt()
            fgMaxX = (width * 0.88f).toInt().coerceAtLeast(fgMinX + 1)
            fgMinY = (height * 0.08f).toInt()
            fgMaxY = (height * 0.95f).toInt().coerceAtLeast(fgMinY + 1)
        }
        val gR = gains[0]
        val gG = gains[1]
        val gB = gains[2]
        val zoneWeights = DoubleArray(3)
        val zoneLumSum = DoubleArray(3)
        val zoneChromaSum = DoubleArray(3)
        val zoneDarkSum = DoubleArray(3)
        val zoneLightSum = DoubleArray(3)
        val zoneEdgeSum = DoubleArray(3)
        val zoneEdgeW = DoubleArray(3)
        var leftLumSum = 0.0
        var rightLumSum = 0.0
        var leftChromaSum = 0.0
        var rightChromaSum = 0.0
        var leftW = 0.0
        var rightW = 0.0
        val spanX = (fgMaxX - fgMinX).coerceAtLeast(1).toFloat()
        val spanY = (fgMaxY - fgMinY).coerceAtLeast(1).toFloat()
        val physAspect = when {
            cropAspectRatio > 0.1f -> cropAspectRatio
            useMask && maskWidth > 0 && maskHeight > 0 -> maskWidth.toFloat() / maskHeight.toFloat()
            else -> width.toFloat() / height.coerceAtLeast(1).toFloat()
        }
        val physSpanX = (spanX / width.coerceAtLeast(1).toFloat()) * physAspect
        val physSpanY = spanY / height.coerceAtLeast(1).toFloat()
        val useHorizontalAxis = physSpanX > physSpanY * 1.25f
        val lab = FloatArray(3)
        for (y in fgMinY..min(height - 1, fgMaxY) step step) {
            val fy = ((y - fgMinY) / spanY).coerceIn(0f, 1f)
            val rowOffset = y * width
            for (x in fgMinX..min(width - 1, fgMaxX) step step) {
                val fx = ((x - fgMinX) / spanX).coerceIn(0f, 1f)
                val axisCoord = if (useHorizontalAxis) fx else fy
                val zone = when {
                    axisCoord < 0.34f -> 0
                    axisCoord < 0.67f -> 1
                    else -> 2
                }
                val zoneBase = zone * 16
                val w: Double
                if (useMask) {
                    val mp = sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x, y, width, height)
                    if (mp < 0.45f) continue
                    w = mp.toDouble()
                } else {
                    val crossCoord = if (useHorizontalAxis) fy else fx
                    val nx = (crossCoord - 0.5f) / 0.5f
                    w = exp((-nx * nx * 1.4).coerceAtLeast(-8.0))
                }
                val px = argbPixels[rowOffset + x]
                val r8 = (px shr 16) and 0xFF
                val g8 = (px shr 8) and 0xFF
                val b8 = px and 0xFF
                rgb8ToLab(r8, g8, b8, lab, gR = gR, gG = gG, gB = gB)
                val lNorm = (lab[0] / 100f).coerceIn(0f, 1f)
                val aVal = lab[1]
                val bVal = lab[2]
                val chroma = (sqrt((aVal * aVal + bVal * bVal).toDouble()) / 90.0).toFloat().coerceIn(0f, 1f)
                val wf = w.toFloat()
                addSoftBin(out, zoneBase, 4, ((aVal + 20f) / 60f) * 3f, wf)
                addSoftBin(out, zoneBase + 4, 4, ((bVal + 20f) / 75f) * 3f, wf)
                addSoftBin(out, zoneBase + 8, 6, lNorm * 5f, wf)
                zoneWeights[zone] += w
                zoneLumSum[zone] += w * lNorm
                zoneChromaSum[zone] += w * chroma
                if (lNorm < 0.26f) zoneDarkSum[zone] += w
                if (lNorm > 0.72f) zoneLightSum[zone] += w
                if (fx < 0.5f) {
                    leftLumSum += w * lNorm; leftChromaSum += w * chroma; leftW += w
                } else {
                    rightLumSum += w * lNorm; rightChromaSum += w * chroma; rightW += w
                }
                if (x + step < width) {
                    val nextFg = !useMask ||
                        sampleForegroundMaskProb(foregroundMask, maskWidth, maskHeight, x + step, y, width, height) >= 0.45f
                    if (nextFg) {
                        val pxN = argbPixels[rowOffset + x + step]
                        val lumCur = (0.299f * r8 + 0.587f * g8 + 0.114f * b8) * (1f / 255f)
                        val lumNext = (0.299f * ((pxN shr 16) and 0xFF) + 0.587f * ((pxN shr 8) and 0xFF) + 0.114f * (pxN and 0xFF)) * (1f / 255f)
                        zoneEdgeSum[zone] += w * abs(lumCur - lumNext)
                        zoneEdgeW[zone] += w
                    }
                }
            }
        }
        val zLum = FloatArray(3)
        val zChroma = FloatArray(3)
        val zDark = FloatArray(3)
        val zLight = FloatArray(3)
        val zEdge = FloatArray(3)
        for (z in 0 until 3) {
            val base = z * 16
            val wz = zoneWeights[z]
            if (wz > 1e-6) {
                val inv = (1.0 / wz).toFloat()
                for (i in 0 until 14) out[base + i] = sqrt((out[base + i] * inv).coerceAtLeast(0f))
                zLum[z] = (zoneLumSum[z] / wz).toFloat()
                zChroma[z] = (zoneChromaSum[z] / wz).toFloat()
                zDark[z] = (zoneDarkSum[z] / wz).toFloat()
                zLight[z] = (zoneLightSum[z] / wz).toFloat()
                zEdge[z] = if (zoneEdgeW[z] > 1e-6) ((zoneEdgeSum[z] / zoneEdgeW[z]) * 4.0).toFloat().coerceIn(0f, 1f) else 0f
                out[base + 14] = zDark[z]
                out[base + 15] = zLight[z]
            }
        }
        if (zLum[2] + 0.04f < zLum[0]) {
            for (k in 0 until 16) {
                val tmp = out[k]; out[k] = out[32 + k]; out[32 + k] = tmp
            }
            fun swap(arr: FloatArray) { val t = arr[0]; arr[0] = arr[2]; arr[2] = t }
            swap(zLum); swap(zChroma); swap(zDark); swap(zLight); swap(zEdge)
        }
        val totalDark = (zDark[0] + zDark[1] + zDark[2]) / 3f
        val totalLight = (zLight[0] + zLight[1] + zLight[2]) / 3f
        val leftLum = if (leftW > 1e-6) (leftLumSum / leftW).toFloat() else 0.5f
        val rightLum = if (rightW > 1e-6) (rightLumSum / rightW).toFloat() else 0.5f
        val leftChroma = if (leftW > 1e-6) (leftChromaSum / leftW).toFloat() else 0f
        val rightChroma = if (rightW > 1e-6) (rightChromaSum / rightW).toFloat() else 0f
        out[48] = zLum[0]; out[49] = zLum[1]; out[50] = zLum[2]
        out[51] = ((zLum[2] - zLum[0]) * 2.4f).coerceIn(0f, 1.4f)
        out[52] = ((zLum[1] - zLum[0]) * 2.4f).coerceIn(-1.4f, 1.4f)
        out[53] = ((zLum[2] - zLum[1]) * 2.0f).coerceIn(-1.2f, 1.2f)
        out[54] = zChroma[0] * 1.4f; out[55] = zChroma[1] * 1.4f; out[56] = zChroma[2] * 1.4f
        out[57] = ((zChroma[2] - zChroma[0]) * 2.4f).coerceIn(-1.4f, 1.4f)
        out[58] = zEdge[0]; out[59] = zEdge[1]; out[60] = zEdge[2]
        out[61] = (min(totalDark, totalLight) * 2.6f).coerceIn(0f, 1.3f)
        out[62] = (abs(leftLum - rightLum) * 2.6f).coerceIn(0f, 1.3f)
        out[63] = (abs(leftChroma - rightChroma) * 2.6f).coerceIn(0f, 1.3f)
        return FaceClusteringEngine.l2Normalize(out)
    }

    /**
     * Builds an L2-normalized 224-dim appearance embedding for an individual pet combining:
     *  - ImageNet fine-grained breed/species distribution (118 slots)
     *  - Center-weighted global fur/coat/plumage descriptor (42 slots)
     *  - Spatial head/face/chest & marking/spotting descriptor (64 slots)
     */
    fun buildPetEmbedding(
        species: PetSpecies,
        probs: FloatArray,
        coatDescriptor: FloatArray,
        spatialDescriptor: FloatArray = FloatArray(PET_SPATIAL_SLOTS)
    ): FloatArray {
        val breedRaw = FloatArray(PET_BREED_SLOTS)
        when (species) {
            PetSpecies.DOG -> {
                val end = minOf(DOG_INDEX_END, probs.lastIndex)
                for (idx in DOG_INDEX_START..end) {
                    breedRaw[idx - DOG_INDEX_START] = sqrt(probs[idx].coerceAtLeast(0f))
                }
            }
            PetSpecies.CAT -> {
                val end = minOf(CAT_INDEX_END, probs.lastIndex)
                for (idx in CAT_INDEX_START..end) {
                    breedRaw[idx - CAT_INDEX_START] = sqrt(probs[idx].coerceAtLeast(0f))
                }
            }
            PetSpecies.RABBIT -> {
                val end = minOf(RABBIT_INDEX_END, probs.lastIndex)
                for (idx in RABBIT_INDEX_START..end) {
                    breedRaw[idx - RABBIT_INDEX_START] = sqrt(probs[idx].coerceAtLeast(0f))
                }
            }
            PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> {
                for (i in SMALL_PET_INDICES.indices) {
                    val idx = SMALL_PET_INDICES[i]
                    if (idx <= probs.lastIndex) {
                        breedRaw[i] = sqrt(probs[idx].coerceAtLeast(0f))
                    }
                }
            }
            PetSpecies.BIRD -> {
                val end = minOf(PARROT_INDEX_END, probs.lastIndex)
                for (idx in PARROT_INDEX_START..end) {
                    breedRaw[idx - PARROT_INDEX_START] = sqrt(probs[idx].coerceAtLeast(0f))
                }
            }
            PetSpecies.HORSE -> {
                if (HORSE_INDEX <= probs.lastIndex) {
                    breedRaw[0] = sqrt(probs[HORSE_INDEX].coerceAtLeast(0f))
                }
            }
            PetSpecies.REPTILE -> {
                for (i in PET_REPTILE_INDICES.indices) {
                    val idx = PET_REPTILE_INDICES[i]
                    if (idx <= probs.lastIndex && i < PET_BREED_SLOTS) {
                        breedRaw[i] = sqrt(probs[idx].coerceAtLeast(0f))
                    }
                }
            }
        }
        val breedNorm = FaceClusteringEngine.l2Normalize(breedRaw)
        val coatNorm = if (coatDescriptor.size == PET_COAT_SLOTS) {
            FaceClusteringEngine.l2Normalize(coatDescriptor)
        } else {
            FloatArray(PET_COAT_SLOTS)
        }
        val hasSpatial = spatialDescriptor.size == PET_SPATIAL_SLOTS && spatialDescriptor.any { it != 0f }
        val spatialNorm = if (hasSpatial) {
            FaceClusteringEngine.l2Normalize(spatialDescriptor)
        } else {
            FloatArray(PET_SPATIAL_SLOTS)
        }

        // Dogs have 118 fine-grained ImageNet breeds; cats/bunnies/small pets have only 2–5 generic classes so spatial coat markings carry primary identity.
        val (breedWeight, coatWeight, spatialWeight) = if (hasSpatial) {
            when (species) {
                PetSpecies.DOG -> Triple(0.54f, 0.22f, 0.24f)
                PetSpecies.CAT -> Triple(0.22f, 0.32f, 0.46f)
                PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> Triple(0.15f, 0.30f, 0.50f)
                PetSpecies.BIRD -> Triple(0.34f, 0.34f, 0.32f)
                PetSpecies.HORSE -> Triple(0.12f, 0.34f, 0.54f)
                PetSpecies.REPTILE -> Triple(0.26f, 0.32f, 0.42f)
            }
        } else {
            when (species) {
                PetSpecies.DOG -> Triple(0.72f, 0.28f, 0f)
                PetSpecies.BIRD -> Triple(0.50f, 0.50f, 0f)
                else -> Triple(0.42f, 0.58f, 0f)
            }
        }

        val combined = FloatArray(PET_EMBEDDING_DIM)
        for (i in 0 until PET_BREED_SLOTS) {
            combined[i] = breedNorm[i] * breedWeight
        }
        for (i in 0 until PET_COAT_SLOTS) {
            combined[PET_BREED_SLOTS + i] = coatNorm[i] * coatWeight
        }
        if (hasSpatial) {
            val spatialOffset = PET_BREED_SLOTS + PET_COAT_SLOTS
            for (i in 0 until PET_SPATIAL_SLOTS) {
                combined[spatialOffset + i] = spatialNorm[i] * spatialWeight
            }
        }
        return FaceClusteringEngine.l2Normalize(combined)
    }

    /**
     * Zero-centers each independent histogram sub-block (`L*`, `a*`, `b*`, stats) separately so
     * unused color bins never create an artificial positive similarity floor between different coats,
     * while emphasizing `L*` lightness & jet-black vs mid-tone mass so a black tuxedo cat cleanly
     * separates from a cool grey/brown tabby!
     */
    private fun zeroCenterCoatBlocksAndNormalize(vec: FloatArray): FloatArray {
        if (vec.size != PET_COAT_SLOTS) return zeroCenterAndNormalizeHistogram(vec)
        val out = FloatArray(PET_COAT_SLOTS)
        fun centerRange(start: Int, endExclusive: Int, blockWeight: Float) {
            var any = false
            var sum = 0.0
            for (i in start until endExclusive) {
                val v = vec[i]
                if (v.isFinite()) {
                    sum += v.toDouble()
                    if (v != 0f) any = true
                }
            }
            if (!any) return
            val mean = (sum / (endExclusive - start).toDouble()).toFloat()
            for (i in start until endExclusive) {
                val v = vec[i]
                out[i] = if (v.isFinite()) (v - mean) * blockWeight else 0f
            }
        }
        centerRange(0, 12, 1.55f)
        centerRange(12, 24, 0.85f)
        centerRange(24, 36, 0.95f)
        centerRange(36, 42, 1.25f)
        return FaceClusteringEngine.l2Normalize(out)
    }

    private fun zeroCenterAndNormalizeHistogram(vec: FloatArray): FloatArray {
        if (vec.isEmpty()) return vec
        var anyNonZero = false
        var sum = 0.0
        for (v in vec) {
            if (v.isFinite()) {
                sum += v.toDouble()
                if (v != 0f) anyNonZero = true
            }
        }
        if (!anyNonZero) return FloatArray(vec.size)
        val mean = (sum / vec.size.toDouble()).toFloat()
        return FaceClusteringEngine.l2Normalize(FloatArray(vec.size) { i ->
            val v = vec[i]
            if (v.isFinite()) v - mean else 0f
        })
    }

    /**
     * Builds an L2-normalized background-free deep pet Re-ID embedding:
     *  - **608-dim (`PET_DINOV2_EMBEDDING_DIM`)** when full 384-dim DINOv2-Small-INT8 visual features
     *    are provided (`99.84%` DogFaceNet AUC & crisp individual cat separation!).
     *  - **480-dim (`PET_DEEP_EMBEDDING_DIM`)** when 256-dim MobileNetV3-Small + EfficientNet-Lite2
     *    features are provided.
     *
     * Crucially zero-centers both the CIE-LAB coat and spatial marking descriptors before weighting
     * so non-negative histograms NEVER create an artificial `+0.22` similarity floor between two
     * different household cats!
     */
    fun buildDeepPetEmbedding(
        species: PetSpecies,
        probs: FloatArray,
        coatDescriptor: FloatArray,
        spatialDescriptor: FloatArray,
        visualEmbedding: FloatArray?
    ): FloatArray {
        val isPetV2Hybrid = visualEmbedding != null &&
            visualEmbedding.size == PET_V2_HYBRID_VISUAL_SLOTS &&
            visualEmbedding.any { it != 0f }
        val isPetV2Dog = !isPetV2Hybrid && visualEmbedding != null &&
            visualEmbedding.size == PET_OPEN_NOODLE_VISUAL_SLOTS &&
            visualEmbedding.any { it != 0f }
        val isPetV2 = isPetV2Hybrid || isPetV2Dog
        val isHybrid = !isPetV2 && visualEmbedding != null &&
            visualEmbedding.size == PET_HYBRID_VISUAL_SLOTS &&
            visualEmbedding.any { it != 0f }
        val isDinoBase = !isPetV2 && !isHybrid && visualEmbedding != null &&
            visualEmbedding.size == PET_DINOV2_BASE_VISUAL_SLOTS &&
            visualEmbedding.any { it != 0f }
        val isDino = isPetV2 || isHybrid || isDinoBase || (visualEmbedding != null &&
            visualEmbedding.size == PET_DINOV2_VISUAL_SLOTS &&
            visualEmbedding.any { it != 0f })
        val isMv3 = !isDino && visualEmbedding != null &&
            visualEmbedding.size == PET_VISUAL_SLOTS &&
            visualEmbedding.any { it != 0f }
        val hasVisual = isDino || isMv3
        val visualSlots = when {
            isPetV2Hybrid -> PET_V2_HYBRID_VISUAL_SLOTS
            isPetV2Dog -> PET_OPEN_NOODLE_VISUAL_SLOTS
            isHybrid -> PET_HYBRID_VISUAL_SLOTS
            isDinoBase -> PET_DINOV2_BASE_VISUAL_SLOTS
            isDino -> PET_DINOV2_VISUAL_SLOTS
            else -> PET_VISUAL_SLOTS
        }
        val outDim = when {
            isPetV2Hybrid -> PET_V2_HYBRID_EMBEDDING_DIM
            isPetV2Dog -> PET_V2_DOG_EMBEDDING_DIM
            isHybrid -> PET_HYBRID_EMBEDDING_DIM
            isDinoBase -> PET_DINOV2_BASE_EMBEDDING_DIM
            isDino -> PET_DINOV2_EMBEDDING_DIM
            else -> PET_DEEP_EMBEDDING_DIM
        }

        val breedRaw = FloatArray(PET_BREED_SLOTS)
        when (species) {
            PetSpecies.DOG -> {
                val end = minOf(DOG_INDEX_END, probs.lastIndex)
                for (idx in DOG_INDEX_START..end) {
                    breedRaw[idx - DOG_INDEX_START] = sqrt(probs[idx].coerceAtLeast(0f))
                }
            }
            PetSpecies.CAT -> {
                val end = minOf(CAT_INDEX_END, probs.lastIndex)
                for (idx in CAT_INDEX_START..end) {
                    breedRaw[idx - CAT_INDEX_START] = sqrt(probs[idx].coerceAtLeast(0f))
                }
            }
            PetSpecies.RABBIT -> {
                val end = minOf(RABBIT_INDEX_END, probs.lastIndex)
                for (idx in RABBIT_INDEX_START..end) {
                    breedRaw[idx - RABBIT_INDEX_START] = sqrt(probs[idx].coerceAtLeast(0f))
                }
            }
            PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> {
                for (i in SMALL_PET_INDICES.indices) {
                    val idx = SMALL_PET_INDICES[i]
                    if (idx <= probs.lastIndex) breedRaw[i] = sqrt(probs[idx].coerceAtLeast(0f))
                }
            }
            PetSpecies.BIRD -> {
                val end = minOf(PARROT_INDEX_END, probs.lastIndex)
                for (idx in PARROT_INDEX_START..end) {
                    breedRaw[idx - PARROT_INDEX_START] = sqrt(probs[idx].coerceAtLeast(0f))
                }
            }
            PetSpecies.HORSE -> {
                if (HORSE_INDEX <= probs.lastIndex) {
                    breedRaw[0] = sqrt(probs[HORSE_INDEX].coerceAtLeast(0f))
                }
            }
            PetSpecies.REPTILE -> {
                for (i in PET_REPTILE_INDICES.indices) {
                    val idx = PET_REPTILE_INDICES[i]
                    if (idx <= probs.lastIndex && i < PET_BREED_SLOTS) {
                        breedRaw[i] = sqrt(probs[idx].coerceAtLeast(0f))
                    }
                }
            }
        }
        val breedNorm = FaceClusteringEngine.l2Normalize(breedRaw)
        val coatNorm = if (coatDescriptor.size == PET_COAT_SLOTS) {
            zeroCenterCoatBlocksAndNormalize(coatDescriptor)
        } else {
            FloatArray(PET_COAT_SLOTS)
        }
        val spatialNorm = if (spatialDescriptor.size == PET_SPATIAL_SLOTS) {
            zeroCenterAndNormalizeHistogram(spatialDescriptor)
        } else {
            FloatArray(PET_SPATIAL_SLOTS)
        }
        val visualNorm = if (hasVisual) {
            FaceClusteringEngine.l2Normalize(visualEmbedding)
        } else {
            FloatArray(visualSlots)
        }

        // Weights are sqrt(dot-product energy share). For cats, ImageNet has only 5 generic classes so
        // keep wBreed minimal (1% energy) and let deep visual + zero-centered fur/marking features carry
        // individual cat identity cleanly!
        val wBreed: Float
        val wCoat: Float
        val wSpatial: Float
        val wVisual: Float
        if (isPetV2) {
            // Flagship Pet Re-ID v2 (ArcFace metric space: OpenNoodle-B Q4 & MegaDescriptor-B Q4):
            // preserve sharp metric geometry (91-95% dot-product energy) while keeping normalized
            // CIE-LAB coat & spatial slots intact for independent coat/marking safety gates!
            when (species) {
                PetSpecies.DOG -> { wVisual = 0.975f; wBreed = 0.080f; wCoat = 0.155f; wSpatial = 0.140f }
                PetSpecies.CAT -> { wVisual = 0.955f; wBreed = 0.045f; wCoat = 0.215f; wSpatial = 0.200f }
                PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> { wVisual = 0.955f; wBreed = 0.045f; wCoat = 0.215f; wSpatial = 0.200f }
                PetSpecies.BIRD -> { wVisual = 0.940f; wBreed = 0.120f; wCoat = 0.235f; wSpatial = 0.215f }
                PetSpecies.HORSE -> { wVisual = 0.955f; wBreed = 0.045f; wCoat = 0.215f; wSpatial = 0.200f }
                PetSpecies.REPTILE -> { wVisual = 0.950f; wBreed = 0.080f; wCoat = 0.215f; wSpatial = 0.205f }
            }
        } else if (isDino) {
            when (species) {
                PetSpecies.DOG -> { wVisual = 0.955f; wBreed = 0.140f; wCoat = 0.195f; wSpatial = 0.180f }
                // Give masked CIELAB fur color + spatial face/body markings stronger weight (~23% energy)
                // for cats so two indoor cats sharing the same room/table (e.g. tuxedo vs tabby-white) separate cleanly!
                PetSpecies.CAT -> { wVisual = 0.875f; wBreed = 0.080f; wCoat = 0.325f; wSpatial = 0.350f }
                PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> { wVisual = 0.880f; wBreed = 0.080f; wCoat = 0.315f; wSpatial = 0.345f }
                PetSpecies.BIRD -> { wVisual = 0.894f; wBreed = 0.173f; wCoat = 0.300f; wSpatial = 0.283f }
                PetSpecies.HORSE -> { wVisual = 0.880f; wBreed = 0.070f; wCoat = 0.320f; wSpatial = 0.345f }
                PetSpecies.REPTILE -> { wVisual = 0.885f; wBreed = 0.100f; wCoat = 0.305f; wSpatial = 0.330f }
            }
        } else if (hasVisual) {
            when (species) {
                PetSpecies.DOG -> { wVisual = 0.860f; wBreed = 0.346f; wCoat = 0.265f; wSpatial = 0.265f }
                PetSpecies.CAT -> { wVisual = 0.883f; wBreed = 0.100f; wCoat = 0.300f; wSpatial = 0.346f }
                PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> { wVisual = 0.848f; wBreed = 0.120f; wCoat = 0.350f; wSpatial = 0.380f }
                PetSpecies.BIRD -> { wVisual = 0.825f; wBreed = 0.245f; wCoat = 0.360f; wSpatial = 0.360f }
                PetSpecies.HORSE -> { wVisual = 0.855f; wBreed = 0.100f; wCoat = 0.345f; wSpatial = 0.375f }
                PetSpecies.REPTILE -> { wVisual = 0.845f; wBreed = 0.160f; wCoat = 0.340f; wSpatial = 0.365f }
            }
        } else {
            when (species) {
                PetSpecies.DOG -> { wVisual = 0f; wBreed = 0.680f; wCoat = 0.460f; wSpatial = 0.570f }
                PetSpecies.CAT -> { wVisual = 0f; wBreed = 0.280f; wCoat = 0.590f; wSpatial = 0.757f }
                PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> { wVisual = 0f; wBreed = 0.280f; wCoat = 0.560f; wSpatial = 0.780f }
                PetSpecies.BIRD -> { wVisual = 0f; wBreed = 0.550f; wCoat = 0.590f; wSpatial = 0.590f }
                PetSpecies.HORSE -> { wVisual = 0f; wBreed = 0.240f; wCoat = 0.580f; wSpatial = 0.778f }
                PetSpecies.REPTILE -> { wVisual = 0f; wBreed = 0.360f; wCoat = 0.560f; wSpatial = 0.746f }
            }
        }

        val combined = FloatArray(outDim)
        for (i in 0 until PET_BREED_SLOTS) combined[i] = breedNorm[i] * wBreed
        for (i in 0 until PET_COAT_SLOTS) combined[PET_BREED_SLOTS + i] = coatNorm[i] * wCoat
        val spatialOff = PET_BREED_SLOTS + PET_COAT_SLOTS
        for (i in 0 until PET_SPATIAL_SLOTS) combined[spatialOff + i] = spatialNorm[i] * wSpatial
        if (hasVisual) {
            for (i in 0 until visualSlots) combined[PET_EMBEDDING_DIM + i] = visualNorm[i] * wVisual
        }
        return FaceClusteringEngine.l2Normalize(combined)
    }

    /**
     * Bounded context boost (`<= 0.055f`, capped at `0.025f` for cats so multi-cat households stay
     * cleanly separated per individual cat!) for pets photographed in the same camera burst, same
     * outing/home city, or alongside the same recognized human owner(s).
     */
    /** Exact 4-byte headers identifying pet head embeddings stored in `torsoBlob`:
     *  - `"PHD1"`: 388 bytes (384-d DINOv2-Small head)
     *  - `"PHD2"`: 516 bytes (512-d OpenNoodle-B Q4 head)
     */
    private val PET_HEAD_MAGIC = byteArrayOf('P'.code.toByte(), 'H'.code.toByte(), 'D'.code.toByte(), '1'.code.toByte())
    private val PET_HEAD_V2_MAGIC = byteArrayOf('P'.code.toByte(), 'H'.code.toByte(), 'D'.code.toByte(), '2'.code.toByte())

    internal fun isPetHeadBlob(blob: ByteArray?): Boolean =
        blob != null && blob.size >= 4 &&
            blob[0] == PET_HEAD_MAGIC[0] &&
            blob[1] == PET_HEAD_MAGIC[1] &&
            blob[2] == PET_HEAD_MAGIC[2] &&
            (blob[3] == PET_HEAD_MAGIC[3] || blob[3] == PET_HEAD_V2_MAGIC[3])

    /**
     * Quantizes a normalized pet head embedding (`384`-d `"PHD1"` or `512`-d `"PHD2"`) into signed
     * `int8` slots for zero-migration persistence inside `DetectedFaceEntity.torsoBlob`.
     */
    fun encodePetHeadEmbedding(headVec: FloatArray?): ByteArray {
        if (headVec == null || !isValidPetHeadDim(headVec.size)) return ByteArray(0)
        val dim = headVec.size
        var maxAbs = 0f
        for (v in headVec) {
            if (!v.isFinite()) return ByteArray(0)
            val a = abs(v)
            if (a > maxAbs) maxAbs = a
        }
        if (maxAbs <= 1e-6f) return ByteArray(0)
        val unit = FaceClusteringEngine.l2Normalize(headVec)
        val out = ByteArray(4 + dim)
        val magic = if (dim == PET_OPEN_NOODLE_VISUAL_SLOTS) PET_HEAD_V2_MAGIC else PET_HEAD_MAGIC
        magic.copyInto(out)
        val invScale = 127f / unit.maxOf { abs(it) }.coerceAtLeast(1e-4f)
        for (i in 0 until dim) {
            out[4 + i] = (unit[i] * invScale).toInt().coerceIn(-127, 127).toByte()
        }
        return out
    }

    fun decodePetHeadEmbedding(blob: ByteArray?): FloatArray? {
        if (!isPetHeadBlob(blob) || blob == null) return null
        val dim = when {
            blob[3] == PET_HEAD_MAGIC[3] && blob.size == 4 + PET_DINOV2_VISUAL_SLOTS -> PET_DINOV2_VISUAL_SLOTS
            blob[3] == PET_HEAD_V2_MAGIC[3] && blob.size == 4 + PET_OPEN_NOODLE_VISUAL_SLOTS -> PET_OPEN_NOODLE_VISUAL_SLOTS
            else -> return null
        }
        val out = FloatArray(dim)
        var sumSq = 0f
        for (i in 0 until dim) {
            val v = blob[4 + i].toFloat()
            out[i] = v
            sumSq += v * v
        }
        return if (sumSq > 1e-4f) FaceClusteringEngine.l2Normalize(out) else null
    }

    /**
     * Verifies whether two pet clusters share an unmistakable Dual-View head match (`>= 0.86` / `0.84`
     * for 384-d DINOv2-Small `"PHD1"`, or `>= 0.56` / `0.54` for 512-d OpenNoodle-B Q4 `"PHD2"`),
     * while confirming coat/appearance and whole-body compatibility never disagree.
     */
    internal fun isDualHeadMatchStrong(
        headA: FloatArray?,
        headB: FloatArray?,
        bodyA: FloatArray,
        bodyB: FloatArray,
        species: PetSpecies?,
        bodySim: Float
    ): Boolean {
        if (species == PetSpecies.BIRD || species == PetSpecies.REPTILE || headA == null || headB == null) return false
        if (!isValidPetHeadDim(headA.size) || headA.size != headB.size) return false
        val minBody = if (isPetV2Embedding(bodyA.size)) 0.30f else 0.50f
        if (bodyA.size != bodyB.size || bodySim < minBody) return false
        val headSim = FaceClusteringEngine.cosineSimilarity(headA, headB)
        return isDualHeadScoreStrong(
            headSim = headSim,
            comp = computePetAppearanceComponents(bodyA, bodyB),
            species = species,
            bodySim = bodySim,
            isV2Head = (headA.size == PET_OPEN_NOODLE_VISUAL_SLOTS)
        )
    }

    internal fun isDualHeadMatchStrong(
        a: FaceClusteringEngine.ClusterCandidate,
        b: FaceClusteringEngine.ClusterCandidate,
        species: PetSpecies?,
        bodySim: Float
    ): Boolean {
        if (species == PetSpecies.BIRD || species == PetSpecies.REPTILE) return false
        val minBody = if (isPetV2Embedding(a.centroid.size)) 0.30f else 0.50f
        if (a.centroid.size != b.centroid.size || bodySim < minBody) return false
        val headSim = evaluateDualPetHeadPair(a, b)
        if (headSim <= HEAD_SIM_UNAVAILABLE_GUARD) return false
        val headDim = a.petHeadCentroid?.size ?: a.petHeadPrototypes.firstOrNull()?.size ?: 0
        return isDualHeadScoreStrong(
            headSim = headSim,
            comp = computePetAppearanceComponents(a.centroid, b.centroid),
            species = species,
            bodySim = bodySim,
            isV2Head = (headDim == PET_OPEN_NOODLE_VISUAL_SLOTS)
        )
    }

    internal fun isDualHeadScoreStrong(
        headSim: Float,
        comp: PetAppearanceComponents,
        species: PetSpecies?,
        bodySim: Float,
        isV2Head: Boolean = false
    ): Boolean {
        val minBody = if (comp.isPetV2 || isV2Head) 0.30f else 0.50f
        if (species == PetSpecies.BIRD || species == PetSpecies.REPTILE || bodySim < minBody || headSim <= HEAD_SIM_UNAVAILABLE_GUARD) return false
        if (comp.coatSim != null && comp.coatSim < 0.35f) return false
        if (isV2Head || comp.isPetV2) {
            val reqHead = if (species == PetSpecies.CAT) 0.58f else 0.54f
            val strongCatCoatSpatialOverride = species == PetSpecies.CAT &&
                headSim >= 0.44f &&
                bodySim >= 0.48f &&
                comp.coatSim != null && comp.coatSim >= 0.80f &&
                comp.spatialSim != null && comp.spatialSim >= 0.85f
            if (headSim < reqHead && !strongCatCoatSpatialOverride) return false
            return passesCoatAndMarkingCompatibility(species, comp, bodySim)
        }
        val reqHead = if (species == PetSpecies.CAT) 0.86f else 0.84f
        val strongCatCoatSpatialOverride = species == PetSpecies.CAT &&
            headSim >= 0.72f &&
            bodySim >= 0.84f &&
            comp.coatSim != null && comp.coatSim >= 0.80f &&
            comp.spatialSim != null && comp.spatialSim >= 0.85f
        if (headSim < reqHead && !strongCatCoatSpatialOverride) return false
        return passesCoatAndMarkingCompatibility(species, comp, bodySim)
    }

    fun computePetContextBonus(
        context: FaceClusteringEngine.PhotoMatchContext,
        candidate: FaceClusteringEngine.ClusterCandidate,
        rawVisualSimilarity: Float,
        embeddingDim: Int = candidate.centroid.size,
        species: PetSpecies? = PetSpecies.fromEntityKind(candidate.entityKind),
        coatSimilarity: Float? = null,
        headSim: Float = HEAD_SIM_UNAVAILABLE
    ): Float {
        val isV2 = isPetV2Embedding(embeddingDim)
        val isV2Head = (context.petHeadEmbedding?.size == PET_OPEN_NOODLE_VISUAL_SLOTS) ||
            (candidate.petHeadCentroid?.size == PET_OPEN_NOODLE_VISUAL_SLOTS)
        // Multi-cat households photograph different cats seconds apart in the same room/home!
        // Never allow burst, same-room, owner, or home-geofence priors to rescue a cat whose
        // localized head embedding visibly disagrees with the candidate cat (strictly above the
        // 0.432 empirical Muis-vs-Oreo cross-cat OpenNoodle-B ceiling!).
        val catHeadMinForContext = if (isV2Head) 0.44f else 0.68f
        if (species == PetSpecies.CAT && headSim > HEAD_SIM_UNAVAILABLE_GUARD && headSim < catHeadMinForContext) return 0f

        val baseFloor = when {
            isV2 -> PET_V2_CONTEXT_VISUAL_FLOOR
            isHybridPetEmbedding(embeddingDim) -> PET_HYBRID_CONTEXT_VISUAL_FLOOR
            isDinoPetEmbedding(embeddingDim) -> PET_DINOV2_CONTEXT_VISUAL_FLOOR
            isDeepPetEmbedding(embeddingDim) -> PET_DEEP_CONTEXT_VISUAL_FLOOR
            else -> PET_CONTEXT_VISUAL_FLOOR
        }
        val coatVerifiedWithinBurst = coatSimilarity != null && coatSimilarity >= 0.52f && species != PetSpecies.BIRD
        val catHeadVerified = species == PetSpecies.CAT && headSim >= (if (isV2Head) 0.48f else 0.70f)
        val visualFloor = when {
            species == PetSpecies.BIRD -> (baseFloor - 0.10f).coerceAtLeast(if (isV2) 0.28f else 0.42f)
            species == PetSpecies.CAT && catHeadVerified && coatVerifiedWithinBurst && coatSimilarity >= 0.56f -> baseFloor + 0.03f
            species == PetSpecies.CAT -> baseFloor + 0.06f
            coatVerifiedWithinBurst -> (baseFloor - 0.04f).coerceAtLeast(if (isV2) 0.32f else 0.50f)
            else -> baseFloor
        }
        if (rawVisualSimilarity < visualFloor) return 0f

        var burstBonus = 0f
        var sameHomeBurstBridge = false
        val queryFileName = context.fileName
        val queryScene = context.sceneEmbedding
        if (candidate.recentMoments.isNotEmpty()) {
            val cleanAlbum = context.albumId?.takeIf { it.isNotBlank() }
            val cleanCity = context.city?.trim()?.lowercase(Locale.US)?.takeIf { it.isNotBlank() }
            for (moment in candidate.recentMoments) {
                val hasValidTimes = context.photoEpochMs > 0L && moment.epochMs > 0L
                val dt = if (hasValidTimes) abs(context.photoEpochMs - moment.epochMs) else Long.MAX_VALUE
                val sameAlbum = cleanAlbum != null && moment.albumId == cleanAlbum
                val sameCity = cleanCity != null && moment.city?.trim()?.lowercase(Locale.US) == cleanCity
                val sameVenue = FaceClusteringEngine.isSameGpsVenue(context, moment)
                val seqFilename = FaceClusteringEngine.areSequentialCameraFilenames(queryFileName, moment.fileName) &&
                    (!hasValidTimes || dt <= 30L * 60_000L)
                val sceneSim = FaceClusteringEngine.computeSceneSimilarity(queryScene, moment.sceneEmbedding)
                val sameRoomFast = sceneSim >= 0.78f && hasValidTimes && dt <= 12L * 3_600_000L
                val sameRoomMultiDay = sceneSim >= 0.84f && hasValidTimes && dt <= 3L * FaceClusteringEngine.SAME_DAY_WINDOW_MS
                val sameRoomHomeMonth = sceneSim >= 0.88f && hasValidTimes && dt <= 30L * FaceClusteringEngine.SAME_DAY_WINDOW_MS
                val b = when {
                    dt <= FaceClusteringEngine.BURST_WINDOW_MS && (sameAlbum || sameCity || sameVenue || seqFilename || sceneSim >= 0.78f) -> {
                        if (coatVerifiedWithinBurst) sameHomeBurstBridge = true
                        0.045f
                    }
                    seqFilename -> {
                        if (coatVerifiedWithinBurst) sameHomeBurstBridge = true
                        0.042f
                    }
                    dt <= FaceClusteringEngine.BURST_WINDOW_MS -> 0.032f
                    sameRoomFast && coatVerifiedWithinBurst -> {
                        sameHomeBurstBridge = true
                        0.038f
                    }
                    sameRoomMultiDay && coatVerifiedWithinBurst -> 0.028f
                    sameRoomHomeMonth && coatVerifiedWithinBurst -> {
                        sameHomeBurstBridge = true
                        0.025f
                    }
                    dt <= FaceClusteringEngine.OUTING_WINDOW_MS && (sameAlbum || sameCity || sameVenue) -> 0.025f
                    dt <= FaceClusteringEngine.SAME_DAY_WINDOW_MS && sameVenue -> 0.022f
                    dt <= FaceClusteringEngine.SAME_DAY_WINDOW_MS && sameAlbum && sameCity -> 0.018f
                    else -> 0f
                }
                if (b > burstBonus) burstBonus = b
            }
        }

        // Recurring Home-Geofence Pet Prior: when photographed at this pet's own confirmed home
        // GPS (`>= 5` photos across `>= 2` days) and coat agrees (and not suppressed by a lookalike
        // same-species housemate!), recovers curled-up/dim indoor shots across weeks!
        if (!context.suppressHomeResidentBonus &&
            FaceClusteringEngine.isAtRecurringHomeLocation(context, candidate) &&
            (coatVerifiedWithinBurst || species == PetSpecies.BIRD)
        ) {
            sameHomeBurstBridge = true
            if (0.030f > burstBonus) burstBonus = 0.030f
        }

        var ownerBonus = 0f
        if (context.coOccurringAdultIds.isNotEmpty() && candidate.companionAdultCounts.isNotEmpty()) {
            val minCo = if (candidate.sampleCount <= 2) 1 else 2
            var sharedOwners = 0
            for (ownerId in context.coOccurringAdultIds) {
                if ((candidate.companionAdultCounts[ownerId] ?: 0) >= minCo) sharedOwners++
            }
            ownerBonus = when {
                sharedOwners >= 2 -> 0.030f
                sharedOwners == 1 -> 0.020f
                else -> 0f
            }
        }
        // Household Pet-to-Pet Co-Occurrence: two established household pets regularly pictured together
        var companionPetBonus = 0f
        if (context.coOccurringPetIds.isNotEmpty() && candidate.companionPetCounts.isNotEmpty()) {
            val minCo = if (candidate.sampleCount <= 2) 1 else 2
            for (petId in context.coOccurringPetIds) {
                if (petId != candidate.personId && (candidate.companionPetCounts[petId] ?: 0) >= minCo) {
                    companionPetBonus = 0.020f
                    break
                }
            }
        }

        val maxCap = when {
            species == PetSpecies.CAT && catHeadVerified && sameHomeBurstBridge && (coatSimilarity ?: 0f) >= 0.56f -> 0.038f
            species == PetSpecies.CAT -> MAX_CAT_CONTEXT_BONUS
            sameHomeBurstBridge -> 0.065f
            else -> MAX_PET_CONTEXT_BONUS
        }
        return (burstBonus + maxOf(ownerBonus, companionPetBonus)).coerceAtMost(maxCap)
    }

    /**
     * Component-wise normalized cosine similarities across a pet embedding's independent subspaces:
     *  - `coatSim`: masked CIELAB fur palette (`[118..159]`, separates jet-black tuxedo vs brown tabby)
     *  - `spatialSim`: masked spatial head/face/body marking layout (`[160..223]`)
     *  - `visualSim`: deep DINOv2 / MobileNetV3 visual embedding (`[224..end]`)
     */
    data class PetAppearanceComponents(
        val coatSim: Float?,
        val spatialSim: Float?,
        val visualSim: Float?,
        val isPetV2: Boolean = false,
        val openNoodleSim: Float? = null,
        val megaBSim: Float? = null
    ) {
        val appearanceSim: Float?
            get() = when {
                coatSim != null && spatialSim != null -> coatSim * 0.52f + spatialSim * 0.48f
                coatSim != null -> coatSim
                spatialSim != null -> spatialSim
                else -> null
            }
    }

    private fun sliceNormSq(v: FloatArray, start: Int, endExclusive: Int): Float {
        var s0 = 0f; var s1 = 0f; var s2 = 0f; var s3 = 0f
        var i = start
        val lim = start + ((endExclusive - start) and 3.inv())
        while (i < lim) {
            val v0 = v[i]; val v1 = v[i + 1]; val v2 = v[i + 2]; val v3 = v[i + 3]
            s0 += v0 * v0; s1 += v1 * v1; s2 += v2 * v2; s3 += v3 * v3
            i += 4
        }
        var sum = (s0 + s1) + (s2 + s3)
        while (i < endExclusive) { val x = v[i]; sum += x * x; i++ }
        return sum
    }

    private fun sliceDot(a: FloatArray, b: FloatArray, start: Int, endExclusive: Int): Float {
        var d0 = 0f; var d1 = 0f; var d2 = 0f; var d3 = 0f
        var i = start
        val lim = start + ((endExclusive - start) and 3.inv())
        while (i < lim) {
            d0 += a[i] * b[i]
            d1 += a[i + 1] * b[i + 1]
            d2 += a[i + 2] * b[i + 2]
            d3 += a[i + 3] * b[i + 3]
            i += 4
        }
        var sum = (d0 + d1) + (d2 + d3)
        while (i < endExclusive) { sum += a[i] * b[i]; i++ }
        return sum
    }

    /**
     * Precomputes `[coatInv, spatialInv, visualInv, openNoodleInv, megaBInv, prefixNonZero]` for
     * O(1) zero-slice short-circuiting and zero redundant norm loops across O(N^2) pet comparisons.
     */
    internal fun computePetSliceInvNorms(v: FloatArray): FloatArray? {
        if (!isValidPetEmbeddingDim(v.size)) return null
        val coatStart = PET_BREED_SLOTS
        val spatialStart = PET_BREED_SLOTS + PET_COAT_SLOTS
        val visualStart = PET_EMBEDDING_DIM
        val breedNormSq = sliceNormSq(v, 0, coatStart)
        val coatNormSq = sliceNormSq(v, coatStart, spatialStart)
        val spatialNormSq = sliceNormSq(v, spatialStart, visualStart)
        val visNormSq = if (v.size > visualStart) sliceNormSq(v, visualStart, v.size) else 0f
        val isV2Hybrid = isPetV2HybridEmbedding(v.size)
        val isV1Hybrid = isHybridPetEmbedding(v.size)
        val onNormSq = if (isV2Hybrid) sliceNormSq(v, visualStart, visualStart + PET_OPEN_NOODLE_VISUAL_SLOTS) else 0f
        val mbNormSq = when {
            isV2Hybrid -> sliceNormSq(v, visualStart + PET_OPEN_NOODLE_VISUAL_SLOTS, v.size)
            isV1Hybrid -> sliceNormSq(v, PET_DINOV2_EMBEDDING_DIM, v.size)
            else -> 0f
        }
        return floatArrayOf(
            if (coatNormSq >= 1e-6f) 1f / sqrt(coatNormSq) else 0f,
            if (spatialNormSq >= 1e-6f) 1f / sqrt(spatialNormSq) else 0f,
            if (visNormSq >= 1e-6f) 1f / sqrt(visNormSq) else 0f,
            if (onNormSq >= 1e-6f) 1f / sqrt(onNormSq) else 0f,
            if (mbNormSq >= 1e-6f) 1f / sqrt(mbNormSq) else 0f,
            if (breedNormSq >= 1e-6f || coatNormSq >= 1e-6f || spatialNormSq >= 1e-6f) 1f else 0f
        )
    }

    /**
     * Computes cosine similarity between two same-dim pet embeddings while gracefully handling
     * hybrid vectors (`1,760-d` Pet v2 or `1,376-d` Legacy Hybrid) where one side was zero-padded
     * from a non-MegaDescriptor species (e.g. `DOG -> CAT` species correction via [padOrAlignToTargetDim]).
     * When one side's MegaDescriptor tail is all-zero and the other's is populated, full-vector
     * cosine collapses by `sqrt(1 - megaWeight)` (`~0.707x`), so we score over the shared active
     * prefix `[0..prefixEnd)` instead.
     */
    internal fun petAwareCosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.size != b.size || a.isEmpty()) return -1f
        var na2 = 0f
        var nb2 = 0f
        for (i in a.indices) {
            val xa = a[i]
            val xb = b[i]
            na2 += xa * xa
            nb2 += xb * xb
        }
        if (na2 <= 1e-12f || nb2 <= 1e-12f) return -1f
        return petAwareCosineSimilarity(a, 1f / sqrt(na2), b, 1f / sqrt(nb2))
    }

    internal fun petAwareCosineSimilarity(
        a: FloatArray,
        aInvNorm: Float,
        b: FloatArray,
        bInvNorm: Float,
        aSliceInv: FloatArray? = null,
        bSliceInv: FloatArray? = null
    ): Float {
        if (a.size != b.size || a.isEmpty() || aInvNorm <= 0f || bInvNorm <= 0f) return -1f
        val prefixEnd = when (a.size) {
            PET_V2_HYBRID_EMBEDDING_DIM -> PET_V2_DOG_EMBEDDING_DIM
            PET_HYBRID_EMBEDDING_DIM -> PET_DINOV2_EMBEDDING_DIM
            else -> 0
        }
        if (prefixEnd > 0) {
            val aZeroTail = if (aSliceInv != null && aSliceInv.size >= 5) aSliceInv[4] == 0f
                else sliceNormSq(a, prefixEnd, a.size) <= 1e-8f
            val bZeroTail = if (bSliceInv != null && bSliceInv.size >= 5) bSliceInv[4] == 0f
                else sliceNormSq(b, prefixEnd, b.size) <= 1e-8f
            if (aZeroTail != bZeroTail) {
                val nA = sliceNormSq(a, 0, prefixEnd)
                val nB = sliceNormSq(b, 0, prefixEnd)
                if (nA <= 1e-12f || nB <= 1e-12f) return -1f
                return (sliceDot(a, b, 0, prefixEnd) / sqrt(nA * nB)).coerceIn(-1f, 1f)
            }
        }
        return FaceClusteringEngine.fastCosineSimilarity(a, aInvNorm, b, bInvNorm)
    }

    private fun sliceCosineOrNull(a: FloatArray, b: FloatArray, start: Int, endExclusive: Int): Float? {
        if (a.size < endExclusive || b.size < endExclusive || endExclusive <= start) return null
        val na = sliceNormSq(a, start, endExclusive)
        if (na < 1e-6f) return null
        val nb = sliceNormSq(b, start, endExclusive)
        if (nb < 1e-6f) return null
        return (sliceDot(a, b, start, endExclusive) / sqrt(na * nb)).coerceIn(-1f, 1f)
    }

    internal fun computePetAppearanceComponentsFast(
        a: FloatArray,
        aInv: FloatArray?,
        b: FloatArray,
        bInv: FloatArray?,
        precomputedOverallSim: Float = Float.NaN
    ): PetAppearanceComponents {
        if (aInv == null || bInv == null || a.size != b.size || !isValidPetEmbeddingDim(a.size)) {
            return computePetAppearanceComponents(a, b)
        }
        val coatStart = PET_BREED_SLOTS
        val spatialStart = PET_BREED_SLOTS + PET_COAT_SLOTS
        val visualStart = PET_EMBEDDING_DIM
        val coatSim = if (aInv[0] > 0f && bInv[0] > 0f) {
            (sliceDot(a, b, coatStart, spatialStart) * aInv[0] * bInv[0]).coerceIn(-1f, 1f)
        } else null
        val spatialSim = if (aInv[1] > 0f && bInv[1] > 0f) {
            (sliceDot(a, b, spatialStart, visualStart) * aInv[1] * bInv[1]).coerceIn(-1f, 1f)
        } else null
        val visualSim = if (aInv[2] > 0f && bInv[2] > 0f) {
            if (aInv[5] == 0f && bInv[5] == 0f && precomputedOverallSim.isFinite()) {
                precomputedOverallSim.coerceIn(-1f, 1f)
            } else {
                (sliceDot(a, b, visualStart, a.size) * aInv[2] * bInv[2]).coerceIn(-1f, 1f)
            }
        } else null
        val isV2Hybrid = isPetV2HybridEmbedding(a.size)
        val onSim = if (isV2Hybrid && aInv[3] > 0f && bInv[3] > 0f) {
            (sliceDot(a, b, visualStart, visualStart + PET_OPEN_NOODLE_VISUAL_SLOTS) * aInv[3] * bInv[3]).coerceIn(-1f, 1f)
        } else null
        val mbSim = if (isV2Hybrid && aInv[4] > 0f && bInv[4] > 0f) {
            (sliceDot(a, b, visualStart + PET_OPEN_NOODLE_VISUAL_SLOTS, a.size) * aInv[4] * bInv[4]).coerceIn(-1f, 1f)
        } else null
        return PetAppearanceComponents(
            coatSim = coatSim,
            spatialSim = spatialSim,
            visualSim = visualSim,
            isPetV2 = isPetV2Embedding(a.size),
            openNoodleSim = onSim,
            megaBSim = mbSim
        )
    }

    fun computePetAppearanceComponents(a: FloatArray, b: FloatArray): PetAppearanceComponents {
        if (a.size != b.size || !isValidPetEmbeddingDim(a.size)) {
            return PetAppearanceComponents(null, null, null, false)
        }
        val coatStart = PET_BREED_SLOTS
        val spatialStart = PET_BREED_SLOTS + PET_COAT_SLOTS
        val visualStart = PET_EMBEDDING_DIM
        val coatSim = sliceCosineOrNull(a, b, coatStart, spatialStart)
        val spatialSim = sliceCosineOrNull(a, b, spatialStart, visualStart)
        val visualSim = if (a.size > visualStart) sliceCosineOrNull(a, b, visualStart, a.size) else null
        val isV2Hybrid = isPetV2HybridEmbedding(a.size)
        val onSim = if (isV2Hybrid) sliceCosineOrNull(a, b, visualStart, visualStart + PET_OPEN_NOODLE_VISUAL_SLOTS) else null
        val mbSim = if (isV2Hybrid) sliceCosineOrNull(a, b, visualStart + PET_OPEN_NOODLE_VISUAL_SLOTS, a.size) else null
        return PetAppearanceComponents(
            coatSim = coatSim,
            spatialSim = spatialSim,
            visualSim = visualSim,
            isPetV2 = isPetV2Embedding(a.size),
            openNoodleSim = onSim,
            megaBSim = mbSim
        )
    }

    /**
     * Hard coat-color & facial/body marking compatibility gate preventing two different household
     * pets photographed on the same furniture/lighting (e.g. a black-and-white tuxedo cat vs a
     * brown-tabby-and-white cat on the same kitchen table) from collapsing into one cluster!
     */
    fun passesCoatAndMarkingCompatibility(
        species: PetSpecies?,
        a: FloatArray,
        b: FloatArray,
        overallSim: Float = 0f
    ): Boolean {
        if (species == null || species == PetSpecies.BIRD) return true
        return passesCoatAndMarkingCompatibility(species, computePetAppearanceComponents(a, b), overallSim)
    }

    internal fun passesCoatAndMarkingCompatibility(
        species: PetSpecies?,
        comp: PetAppearanceComponents,
        overallSim: Float
    ): Boolean {
        if (species == null || species == PetSpecies.BIRD) return true
        val coat = comp.coatSim
        val spatial = comp.spatialSim
        val app = comp.appearanceSim
        if (coat == null && spatial == null) return true
        val vis = comp.visualSim ?: overallSim
        val v2 = comp.isPetV2

        return when (species) {
            PetSpecies.CAT -> {
                // Dual-Backbone Cat Breed-Collapse Veto (`1,760`-d OpenNoodle-B + MegaDescriptor-B):
                // Purebred lookalike cats (e.g. two different Birmans, Ragdolls, or Russian Blues) can
                // score >= 0.68 on OpenNoodle-B purely from breed appearance while MegaDescriptor-B Q4
                // cleanly separates individual facial/coat markings (< 0.43)! Keeping the trigger at
                // 0.68 preserves genuine domestic cross-pose matches (on ~ 0.55–0.64, mb ~ 0.24–0.36)
                // while rejecting purebred breed-collapse impostors unless coat+spatial lock strongly.
                val onSim = comp.openNoodleSim
                val mbSim = comp.megaBSim
                if (onSim != null && mbSim != null && onSim >= 0.68f && mbSim < 0.43f) {
                    val extremeCoatLock = (coat != null && coat >= 0.90f) &&
                        (spatial != null && spatial >= 0.88f) &&
                        mbSim >= 0.36f
                    if (!extremeCoatLock) return false
                }
                val strongVis = if (v2) 0.50f else 0.80f
                val extremeVis = if (v2) 0.64f else 0.89f
                val highVis = if (v2) 0.58f else 0.88f
                if (vis >= strongVis && (coat == null || coat >= 0.14f) && (app == null || app >= 0.22f)) return true
                if (coat != null && coat < 0.24f && !(vis >= extremeVis && coat >= 0.12f)) return false
                if (app != null && app < 0.28f && vis < extremeVis) return false
                if (coat != null && spatial != null && coat < 0.36f && spatial < 0.32f && vis < highVis) return false
                true
            }
            PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> {
                val v2Hybrid = v2 && comp.openNoodleSim != null
                val strongVis = when {
                    v2Hybrid -> 0.52f
                    v2 -> 0.58f
                    else -> 0.84f
                }
                val extremeVis = when {
                    v2Hybrid -> 0.66f
                    v2 -> 0.70f
                    else -> 0.90f
                }
                val highVis = when {
                    v2Hybrid -> 0.60f
                    v2 -> 0.66f
                    else -> 0.89f
                }
                if (vis >= strongVis && (coat == null || coat >= 0.10f) && (app == null || app >= 0.18f)) return true
                // Like cats, ImageNet has only 1–3 classes for bunnies/guinea pigs so fur markings carry identity.
                if (coat != null && coat < 0.20f && !(vis >= extremeVis && coat >= 0.10f)) return false
                if (app != null && app < 0.24f && vis < highVis) return false
                true
            }
            PetSpecies.DOG, PetSpecies.HORSE, PetSpecies.REPTILE -> {
                val v2Hybrid = v2 && species != PetSpecies.DOG && comp.openNoodleSim != null
                val strongVis = when {
                    v2Hybrid -> 0.52f
                    v2 -> 0.62f
                    else -> 0.84f
                }
                val extremeVis = when {
                    v2Hybrid -> 0.66f
                    v2 -> 0.74f
                    else -> 0.89f
                }
                val highVis = when {
                    v2Hybrid -> 0.60f
                    v2 -> 0.70f
                    else -> 0.88f
                }
                if (vis >= strongVis && (coat == null || coat >= 0.12f) && (app == null || app >= 0.18f)) return true
                if (coat != null && coat < 0.16f && vis < extremeVis) return false
                if (app != null && app < 0.22f && vis < highVis) return false
                true
            }
            PetSpecies.BIRD -> true
        }
    }

    /**
     * Zeros the ImageNet breed slice (`[0 .. PET_BREED_SLOTS - 1]`) and re-normalizes when a pet
     * cluster's species is corrected (e.g. a tabby cat previously stored with 118 dog-breed slots
     * flipped to `PET_CAT`), keeping the species-agnostic CIE-LAB coat, spatial marking, and
     * DINOv2 visual slices 100% intact so the repaired cluster matches its true species cleanly!
     */
    fun zeroMismatchedBreedSlice(embedding: FloatArray): FloatArray {
        if (!isValidPetEmbeddingDim(embedding.size) || embedding.size <= PET_BREED_SLOTS) {
            return embedding
        }
        val copy = embedding.copyOf()
        for (i in 0 until PET_BREED_SLOTS) {
            copy[i] = 0f
        }
        return FaceClusteringEngine.l2Normalize(copy)
    }

    /**
     * Projects either a `608`-d DINOv2-Small or `1,376`-d Hybrid pet vector into their shared
     * `608`-d `[coat(42) + spatial(64) + DINOv2-Small(384)]` subspace with breed slots zeroed,
     * enabling accurate cross-species rescue/suggestions between Dogs (`608`-d) and Cats/SmallPets (`1,376`-d).
     */
    internal fun projectToCommonDino608Subspace(embedding: FloatArray): FloatArray {
        if (!isValidPetEmbeddingDim(embedding.size) || embedding.size < PET_DINOV2_EMBEDDING_DIM) {
            return zeroMismatchedBreedSlice(embedding)
        }
        if (embedding.size == PET_DINOV2_EMBEDDING_DIM) {
            return zeroMismatchedBreedSlice(embedding)
        }
        val out = FloatArray(PET_DINOV2_EMBEDDING_DIM)
        for (i in PET_BREED_SLOTS until PET_EMBEDDING_DIM) {
            out[i] = embedding[i]
        }
        val dinoScale = if (isHybridPetEmbedding(embedding.size)) {
            1f / sqrt(0.75f)
        } else {
            1f
        }
        for (i in PET_EMBEDDING_DIM until PET_DINOV2_EMBEDDING_DIM) {
            out[i] = embedding[i] * dinoScale
        }
        return FaceClusteringEngine.l2Normalize(out)
    }

    /**
     * Projects either a `736`-d OpenNoodle-B Dog or `1,760`-d OpenNoodle-B + MegaDescriptor-B
     * Cat/SmallPet vector into their exact shared `736`-d `[coat(42) + spatial(64) + OpenNoodle-B(512)]`
     * subspace with breed slots zeroed!
     */
    internal fun projectToCommonPetV2Subspace(embedding: FloatArray): FloatArray {
        if (!isPetV2Embedding(embedding.size)) return zeroMismatchedBreedSlice(embedding)
        if (embedding.size == PET_V2_DOG_EMBEDDING_DIM) return zeroMismatchedBreedSlice(embedding)
        val out = FloatArray(PET_V2_DOG_EMBEDDING_DIM)
        for (i in PET_BREED_SLOTS until PET_EMBEDDING_DIM) {
            out[i] = embedding[i]
        }
        val onScale = 1f / sqrt(1f - PetVisualEmbeddingEngine.PET_V2_MEGA_B_ENERGY_WEIGHT)
        for (i in PET_EMBEDDING_DIM until PET_V2_DOG_EMBEDDING_DIM) {
            out[i] = embedding[i] * onScale
        }
        return FaceClusteringEngine.l2Normalize(out)
    }

    internal fun projectToCommonCrossSpeciesSubspace(embedding: FloatArray): FloatArray =
        if (isPetV2Embedding(embedding.size)) projectToCommonPetV2Subspace(embedding)
        else projectToCommonDino608Subspace(embedding)

    internal fun padOrAlignToTargetDim(embedding: FloatArray, targetDim: Int): FloatArray {
        if (embedding.size == targetDim) return zeroMismatchedBreedSlice(embedding)
        if (!isValidPetEmbeddingDim(targetDim) || !isValidPetEmbeddingDim(embedding.size)) {
            return zeroMismatchedBreedSlice(embedding)
        }
        if (isPetV2Embedding(embedding.size) && isPetV2Embedding(targetDim)) {
            if (targetDim == PET_V2_DOG_EMBEDDING_DIM && isPetV2HybridEmbedding(embedding.size)) {
                return projectToCommonPetV2Subspace(embedding)
            }
            val common736 = projectToCommonPetV2Subspace(embedding)
            if (targetDim == PET_V2_HYBRID_EMBEDDING_DIM && common736.size == PET_V2_DOG_EMBEDDING_DIM) {
                val out = FloatArray(PET_V2_HYBRID_EMBEDDING_DIM)
                val onScale = sqrt(1f - PetVisualEmbeddingEngine.PET_V2_MEGA_B_ENERGY_WEIGHT)
                for (i in PET_BREED_SLOTS until PET_EMBEDDING_DIM) out[i] = common736[i]
                for (i in PET_EMBEDDING_DIM until PET_V2_DOG_EMBEDDING_DIM) out[i] = common736[i] * onScale
                return FaceClusteringEngine.l2Normalize(out)
            }
        }
        if (targetDim == PET_DINOV2_EMBEDDING_DIM && isHybridPetEmbedding(embedding.size)) {
            return projectToCommonDino608Subspace(embedding)
        }
        val common608 = projectToCommonDino608Subspace(embedding)
        if (targetDim == PET_HYBRID_EMBEDDING_DIM && common608.size == PET_DINOV2_EMBEDDING_DIM) {
            val out = FloatArray(PET_HYBRID_EMBEDDING_DIM)
            val dinoScale = sqrt(0.75f)
            for (i in PET_BREED_SLOTS until PET_EMBEDDING_DIM) out[i] = common608[i]
            for (i in PET_EMBEDDING_DIM until PET_DINOV2_EMBEDDING_DIM) out[i] = common608[i] * dinoScale
            return FaceClusteringEngine.l2Normalize(out)
        }
        return zeroMismatchedBreedSlice(embedding)
    }

    internal fun isCrossDimMammalPair(aDim: Int, bDim: Int): Boolean =
        (aDim == PET_DINOV2_EMBEDDING_DIM && isHybridPetEmbedding(bDim)) ||
            (bDim == PET_DINOV2_EMBEDDING_DIM && isHybridPetEmbedding(aDim)) ||
            (aDim == PET_V2_DOG_EMBEDDING_DIM && isPetV2HybridEmbedding(bDim)) ||
            (bDim == PET_V2_DOG_EMBEDDING_DIM && isPetV2HybridEmbedding(aDim))

    /**
     * Self-healing outlier detector for established pet clusters (`>= 5` photos): identifies
     * unambiguous wrong-pet intrusions (e.g. 2–4 photos of a brown tabby cat merged into a 20-photo
     * black tuxedo cat cluster) by building a **robust majority core** (top 60% of faces ranked by
     * median peer similarity) and flagging faces that either fail coat/marking compatibility against
     * the majority core or diverge severely from every compatible core peer.
     *
     * Strictly caps ejection at `<= 30%` of the cluster per pass so cohesive single-pet clusters
     * with diverse poses/lighting are never falsely split.
     */
    fun findOutlierPetFaceIds(
        faces: List<Pair<String, FloatArray>>,
        species: PetSpecies?,
        headEmbeddings: Map<String, FloatArray> = emptyMap()
    ): List<String> {
        val valid = faces.filter { isValidPetEmbeddingDim(it.second.size) }
        if (valid.size < 5) return emptyList()
        val dim = valid.groupingBy { it.second.size }.eachCount().maxByOrNull { it.value }?.key ?: return emptyList()
        val sameDim = valid.filter { it.second.size == dim }
        if (sameDim.size < 5) return emptyList()

        val unitVecs = ArrayList<Pair<String, FloatArray>>(sameDim.size)
        for ((faceId, raw) in sameDim) {
            val u = FaceClusteringEngine.l2Normalize(raw)
            if (u.size == dim) unitVecs.add(faceId to u)
        }
        val n = unitVecs.size
        if (n < 5) return emptyList()

        // Sample up to 80 reference peers so even 1,000+ photo pet clusters complete in < 20 ms
        val refIndices = if (n <= 80) {
            IntArray(n) { it }
        } else {
            val step = n.toFloat() / 80f
            IntArray(80) { k -> (k * step).toInt().coerceIn(0, n - 1) }
        }

        val medianPeerSim = FloatArray(n)
        val scratch = FloatArray(refIndices.size)
        for (i in 0 until n) {
            val vi = unitVecs[i].second
            var count = 0
            for (rIdx in refIndices) {
                if (rIdx == i) continue
                scratch[count++] = FaceClusteringEngine.cosineSimilarity(vi, unitVecs[rIdx].second)
            }
            if (count > 0) {
                java.util.Arrays.sort(scratch, 0, count)
                medianPeerSim[i] = scratch[count / 2]
            } else {
                medianPeerSim[i] = 1f
            }
        }

        // Top 60% highest-agreement faces define the robust majority pet identity core
        val coreCount = (n * 0.60f).toInt().coerceIn(3, n)
        val rankedByCore = (0 until n).sortedByDescending { medianPeerSim[it] }
        val coreIndices = rankedByCore.take(coreCount)
        val coreCentroid = FaceClusteringEngine.averageNormalizedEmbeddings(
            coreIndices.map { unitVecs[it].second }
        )
        if (coreCentroid.size != dim) return emptyList()

        // Build majority core head centroid when >= 3 core faces have localized heads (`384`-d or `512`-d)
        // so two different household cats merged into one cluster cleanly separate by facial identity!
        val expectedHeadDim = if (isPetV2Embedding(dim)) PET_OPEN_NOODLE_VISUAL_SLOTS else PET_DINOV2_VISUAL_SLOTS
        val coreHeadVecs = if (species != PetSpecies.BIRD && species != PetSpecies.REPTILE && headEmbeddings.isNotEmpty()) {
            coreIndices.mapNotNull { idx ->
                headEmbeddings[unitVecs[idx].first]?.takeIf { it.size == expectedHeadDim }
            }
        } else emptyList()
        val coreHeadCentroid = if (coreHeadVecs.size >= 3) {
            FaceClusteringEngine.averageNormalizedEmbeddings(coreHeadVecs)
                .takeIf { it.size == expectedHeadDim }
        } else null

        val clusterTh = clusterThresholdFor(dim, species)
        val (coreMeanFloor, coreBestFloor) = when (species) {
            PetSpecies.BIRD -> if (isPetV2Embedding(dim)) 0.25f to 0.32f else 0.44f to 0.52f
            PetSpecies.CAT -> when {
                isPetV2HybridEmbedding(dim) -> 0.33f to 0.40f
                isPetV2DogEmbedding(dim) -> 0.35f to 0.42f
                isHybridPetEmbedding(dim) -> 0.61f to 0.67f
                isDinoBasePetEmbedding(dim) -> 0.69f to 0.75f
                isDinoPetEmbedding(dim) -> 0.63f to 0.69f
                isDeepPetEmbedding(dim) -> 0.55f to 0.61f
                else -> 0.62f to 0.69f
            }
            else -> when {
                isPetV2HybridEmbedding(dim) -> 0.31f to 0.38f
                isPetV2DogEmbedding(dim) -> 0.36f to 0.43f
                isHybridPetEmbedding(dim) -> 0.53f to 0.60f
                isDinoBasePetEmbedding(dim) -> 0.61f to 0.68f
                isDinoPetEmbedding(dim) -> 0.58f to 0.65f
                isDeepPetEmbedding(dim) -> 0.49f to 0.56f
                else -> 0.60f to 0.68f
            }
        }

        val flagged = ArrayList<Pair<String, Float>>()
        var anyHeadConflict = false
        val isV2Head = expectedHeadDim == PET_OPEN_NOODLE_VISUAL_SLOTS
        for (i in 0 until n) {
            val (faceId, vec) = unitVecs[i]
            val simToCore = petAwareCosineSimilarity(vec, coreCentroid)
            val coreComp = computePetAppearanceComponents(vec, coreCentroid)
            val coreCoatOk = passesCoatAndMarkingCompatibility(species, coreComp, simToCore)

            var coreSum = 0f
            var corePeers = 0
            var bestCompatibleCorePeer = -1f
            for (cIdx in coreIndices) {
                if (cIdx == i) continue
                val cVec = unitVecs[cIdx].second
                val s = petAwareCosineSimilarity(vec, cVec)
                coreSum += s
                corePeers++
                if (s > bestCompatibleCorePeer &&
                    passesCoatAndMarkingCompatibility(species, vec, cVec, s)
                ) {
                    bestCompatibleCorePeer = s
                }
            }
            if (corePeers == 0) continue
            val meanCorePeer = coreSum / corePeers.toFloat()

            val headVec = headEmbeddings[faceId]?.takeIf { it.size == expectedHeadDim }
            val headSimToCore = if (coreHeadCentroid != null && headVec != null) {
                FaceClusteringEngine.cosineSimilarity(headVec, coreHeadCentroid)
            } else -1f
            val strongCoreHeadMatch = coreHeadCentroid != null && headVec != null &&
                headSimToCore >= (if (isV2Head) 0.54f else 0.82f)
            val strongCurledCoat = species == PetSpecies.CAT &&
                (headVec == null || headSimToCore <= (if (isV2Head) 0.24f else 0.499f)) &&
                (coreComp.coatSim ?: 0f) >= (if (isV2Head) 0.89f else 0.86f) &&
                (coreComp.spatialSim ?: 0f) >= (if (isV2Head) 0.84f else 0.82f)

            val isCoatConflictOutlier = species != PetSpecies.BIRD &&
                !strongCoreHeadMatch &&
                !coreCoatOk &&
                simToCore < (clusterTh + 0.04f) &&
                bestCompatibleCorePeer < (coreBestFloor + 0.04f)
            val isHeadConflictOutlier = species == PetSpecies.CAT &&
                coreHeadCentroid != null &&
                headSimToCore in (if (isV2Head) 0.14f..0.32f else 0.44f..0.645f) &&
                !strongCurledCoat &&
                meanCorePeer < (coreMeanFloor + 0.03f) &&
                bestCompatibleCorePeer < (coreBestFloor + 0.01f)
            val isSevereDriftOutlier = !strongCurledCoat &&
                !strongCoreHeadMatch &&
                meanCorePeer < coreMeanFloor &&
                bestCompatibleCorePeer < coreBestFloor

            if (isCoatConflictOutlier || isHeadConflictOutlier || isSevereDriftOutlier) {
                if (isHeadConflictOutlier) anyHeadConflict = true
                flagged.add(faceId to simToCore)
            }
        }
        if (flagged.isEmpty()) return emptyList()
        val maxEjectFrac = if (anyHeadConflict) 0.45f else 0.30f
        val maxEject = ((n - 1) * maxEjectFrac).toInt().coerceAtLeast(1)
        return flagged
            .sortedBy { it.second }
            .take(maxEject)
            .map { it.first }
    }

    /** Require local agreement across separate coat regions as well as a visual match.
     * The outer zones are already ordered by luminance in computeMaskedSpatialCoatDescriptor.
     * Missing or occluded zones never vote, and similar coats alone earn no credit. */
    internal fun regionalMarkingSupport(query: FloatArray, reference: FloatArray): Float {
        if (query.size != reference.size || !isDinoPetEmbedding(query.size)) return 0f
        val components = computePetAppearanceComponents(query, reference)
        val visual = components.visualSim ?: return 0f
        val palette = components.coatSim ?: return 0f
        val minVis = if (components.isPetV2) 0.40f else 0.63f
        if (visual < minVis || palette < 0.60f) return 0f
        val offset = PET_BREED_SLOTS + PET_COAT_SLOTS
        var matches = 0
        var support = 0f
        for (z in 0..2) {
            val start = offset + 16 * z
            val score = sliceCosineOrNull(query, reference, start, start + 16) ?: continue
            if (score >= 0.66f) {
                matches++
                support += (score - 0.66f) / 0.34f
            }
        }
        return if (matches >= 2) (support / 3f).coerceIn(0f, 1f) else 0f
    }

    // A single similar pose can outscore a better overall match. Discount the
    // natural similarity gain from averaging views and cap any score change.
    internal fun dogProfileAdjustment(best: Float, center: Float): Float {
        if (best !in PET_DINOV2_CONTEXT_VISUAL_FLOOR..1f || center !in 0f..1f) return 0f
        return ((center - best - .015f) * .75f).coerceIn(-.04f, .04f)
    }

    /** Sentinel returned by [evaluateDualPetHeadPair] when head comparison is unavailable or dim-mismatched (distinct from valid negative OpenNoodle-B cosines in `[-1..0)`). */
    internal const val HEAD_SIM_UNAVAILABLE: Float = -2f
    internal const val HEAD_SIM_UNAVAILABLE_GUARD: Float = -1.5f

    /** Best cosine across two pet clusters' `"PHD1"`/`"PHD2"` head centroids & head prototypes ([HEAD_SIM_UNAVAILABLE] when unavailable or mixed v1/v2 dims). */
    internal fun evaluateDualPetHeadPair(
        a: FaceClusteringEngine.ClusterCandidate,
        b: FaceClusteringEngine.ClusterCandidate
    ): Float {
        if ((a.petHeadCentroid == null && a.petHeadPrototypes.isEmpty()) ||
            (b.petHeadCentroid == null && b.petHeadPrototypes.isEmpty())) return HEAD_SIM_UNAVAILABLE
        val listA = buildList(1 + a.petHeadPrototypes.size) {
            a.petHeadCentroid?.takeIf { isValidPetHeadDim(it.size) }?.let(::add)
            for (p in a.petHeadPrototypes) {
                if (isValidPetHeadDim(p.size)) add(p)
            }
        }
        val listB = buildList(1 + b.petHeadPrototypes.size) {
            b.petHeadCentroid?.takeIf { isValidPetHeadDim(it.size) }?.let(::add)
            for (p in b.petHeadPrototypes) {
                if (isValidPetHeadDim(p.size)) add(p)
            }
        }
        if (listA.isEmpty() || listB.isEmpty()) return HEAD_SIM_UNAVAILABLE
        var best = HEAD_SIM_UNAVAILABLE
        for (ha in listA) {
            for (hb in listB) {
                if (ha.size != hb.size) continue
                val s = FaceClusteringEngine.cosineSimilarity(ha, hb)
                if (s > best) best = s
            }
        }
        return best
    }

    internal fun dualHeadConsolidationAdjustment(
        bodySim: Float,
        headSim: Float,
        coatCompatible: Boolean,
        strongCoatAndSpatial: Boolean = false,
        isHybrid: Boolean = false,
        species: PetSpecies? = null,
        isPetV2: Boolean = false
    ): Float {
        if (headSim <= HEAD_SIM_UNAVAILABLE_GUARD || !headSim.isFinite()) return 0f
        if (isPetV2) {
            if (headSim >= 0.52f && coatCompatible) {
                return ((headSim - 0.48f) * 0.26f).coerceIn(0.02f, 0.065f)
            }
            val coatHeadMin = if (species == PetSpecies.CAT) 0.48f else 0.40f
            val coatBodyMin = if (species == PetSpecies.CAT) 0.38f else 0.36f
            if (strongCoatAndSpatial && coatCompatible && headSim >= coatHeadMin && bodySim >= coatBodyMin) {
                return (((headSim - coatHeadMin) / (0.56f - coatHeadMin)).coerceIn(0.45f, 1f) * 0.045f)
            }
            // With RTMPose-AP10K skipping curled/back-only views cleanly, a valid Pet V2 cat headSim
            // means BOTH cats showed a visible face — never excuse a facial mismatch via bicolor coat!
            if (species == PetSpecies.CAT && headSim <= 0.40f && bodySim < 0.50f) {
                return -0.060f
            }
            if (headSim < 0.20f && bodySim < 0.56f) {
                return if (species != PetSpecies.CAT && strongCoatAndSpatial && coatCompatible) 0f else -0.075f
            }
            return 0f
        }
        if (headSim >= 0.86f && coatCompatible) {
            return ((headSim - 0.84f) * 0.35f).coerceIn(0.02f, 0.065f)
        }
        val minBodyForCoatHead = if (isHybrid) 0.62f else 0.70f
        if (strongCoatAndSpatial && coatCompatible && headSim >= 0.72f && bodySim >= minBodyForCoatHead) {
            return (((headSim - 0.72f) / (0.86f - 0.72f)).coerceIn(0.45f, 1f) * 0.045f)
        }
        // Multi-cat visible-head disagreement penalty on Hybrid cats: when both cats show their
        // face/head and DINOv2-Small head similarity lands in the cross-cat band (0.44..0.645)
        // without strong whole-body agreement (nor extreme >=0.90/0.88 overhead coat+spatial lock),
        // actively separate them so bicolor coats never bridge!
        if (isHybrid && species == PetSpecies.CAT && headSim in 0.44f..0.645f && bodySim < 0.695f &&
            !(strongCoatAndSpatial && coatCompatible && bodySim >= 0.650f)
        ) {
            return -0.045f
        }
        if (headSim < 0.52f && bodySim < 0.90f) {
            // Curled-up / sleeping / overhead pets hide their upright head while keeping strong coat+spatial identity.
            return if (strongCoatAndSpatial && coatCompatible) 0f else -0.08f
        }
        return 0f
    }

    /**
     * Household Closed-World Bayesian Pet Prior: when a photo is taken at a recurring household
     * pet's home location (`<= 250 m`) or with its established co-occurring adult owner, apply a
     * small bounded tie-break (`+0.022f` dog/small-pet, `+0.012f` cat) ONLY when coat passes,
     * zero negative-prototype conflict exists, and raw similarity clears the visual floor.
     */
    internal fun computeHouseholdPetPriorBonus(
        species: PetSpecies?,
        context: FaceClusteringEngine.PhotoMatchContext,
        candidate: FaceClusteringEngine.ClusterCandidate,
        rawSim: Float,
        embeddingDim: Int,
        coatCompatible: Boolean
    ): Float {
        if (!coatCompatible || candidate.negativePrototypes.isNotEmpty() || candidate.sampleCount < 4) {
            return 0f
        }
        val floor = when {
            isPetV2HybridEmbedding(embeddingDim) -> if (species == PetSpecies.CAT) 0.39f else 0.40f
            isPetV2DogEmbedding(embeddingDim) -> if (species == PetSpecies.CAT) 0.45f else 0.50f
            isHybridPetEmbedding(embeddingDim) -> if (species == PetSpecies.CAT) 0.65f else 0.58f
            isDinoPetEmbedding(embeddingDim) -> PET_DINOV2_CONTEXT_VISUAL_FLOOR
            isDeepPetEmbedding(embeddingDim) -> PET_DEEP_CONTEXT_VISUAL_FLOOR
            else -> PET_CONTEXT_VISUAL_FLOOR
        }
        if (rawSim < floor) return 0f
        val hasOwnerCoOccur = context.coOccurringAdultIds.any { aid ->
            (candidate.companionAdultCounts[aid] ?: 0) >= 2
        }
        val hasHomeGps = context.hasValidGps && (
            FaceClusteringEngine.isPointNearRecurringHome(
                context.latitude, context.longitude, candidate
            ) || candidate.recentMoments.count { m ->
                FaceClusteringEngine.isSameGpsVenue(context, m)
            } >= 3
        )
        if (!hasOwnerCoOccur && !hasHomeGps) return 0f
        return when (species) {
            PetSpecies.CAT -> 0.012f
            PetSpecies.DOG, PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET -> 0.022f
            else -> 0.010f
        }
    }

    internal fun evaluatePetAgainstCandidate(
        embedding: FloatArray,
        context: FaceClusteringEngine.PhotoMatchContext,
        candidate: FaceClusteringEngine.ClusterCandidate,
        calibrations: ((FaceClusteringEngine.ClusterCandidate) -> FaceClusteringEngine.ClusterCalibration?)? = null,
        queryInvNorm: Float = FaceClusteringEngine.computeInvNorm(embedding),
        querySliceInv: FloatArray? = null,
        queryDogProjProvider: (() -> DogProfileMetric.VectorProjection)? = null
    ): FaceClusteringEngine.CandidateEval {
        val qInv = queryInvNorm
        if (qInv <= 0f) {
            return FaceClusteringEngine.CandidateEval(false, -1f, -1f, FaceClusteringEngine.FaceAgeBand.STANDARD, -1f)
        }
        val species = PetSpecies.fromEntityKind(candidate.entityKind)
        val protos = candidate.prototypes
        val protoSims = FloatArray(protos.size)
        var protoCount = 0
        var bestCandRaw = -1f
        var bestMatchingProto: FloatArray? = null
        var bestMatchingProtoObj: FaceClusteringEngine.FacePrototype? = null
        var bestProtoIsConfirmed = false
        var compatibleProtoMatches = 0
        var hasDistinctViews = false
        val qSlice = querySliceInv ?: computePetSliceInvNorms(embedding)
        val centroidSim = if (candidate.centroid.size == embedding.size) {
            petAwareCosineSimilarity(embedding, qInv, candidate.centroid, candidate.centroidInvNorm, qSlice, candidate.petSliceInvNorms)
        } else -1f

        for (p in protos) {
            if (p.embedding.size != embedding.size) continue
            val s = petAwareCosineSimilarity(embedding, qInv, p.embedding, p.invNorm, qSlice, p.petSliceInvNorms)
            protoSims[protoCount++] = s
            if (s > bestCandRaw) {
                bestCandRaw = s
                bestMatchingProto = p.embedding
                bestMatchingProtoObj = p
                bestProtoIsConfirmed = p.isUserConfirmed
            }
        }
        if (protoCount == 0 && centroidSim >= 0f) {
            bestCandRaw = centroidSim
            bestMatchingProto = candidate.centroid
            bestMatchingProtoObj = null
        }
        if (bestCandRaw < 0f) {
            return FaceClusteringEngine.CandidateEval(false, -1f, -1f, FaceClusteringEngine.FaceAgeBand.STANDARD, -1f)
        }

        // Coat & facial-marking conflict guard: compute centroid appearance ONCE using cached slice
        // inverse norms and reuse across centroidCoatOk, maxCentroidDrop, and bodyCoatComp!
        val centroidAppearance = if (candidate.centroid.size == embedding.size) {
            computePetAppearanceComponentsFast(embedding, qSlice, candidate.centroid, candidate.petSliceInvNorms, centroidSim)
        } else null
        val centroidCoatOk = centroidAppearance == null ||
            passesCoatAndMarkingCompatibility(species, centroidAppearance, centroidSim)
        val protoCoatOk = when {
            bestMatchingProto == null -> true
            bestMatchingProto === candidate.centroid -> centroidCoatOk
            else -> passesCoatAndMarkingCompatibility(
                species,
                computePetAppearanceComponentsFast(embedding, qSlice, bestMatchingProto, bestMatchingProtoObj?.petSliceInvNorms, bestCandRaw),
                bestCandRaw
            )
        }
        if (!protoCoatOk) {
            return FaceClusteringEngine.CandidateEval(false, bestCandRaw, bestCandRaw, FaceClusteringEngine.FaceAgeBand.STANDARD, bestCandRaw)
        }
        if (!bestProtoIsConfirmed && species != PetSpecies.BIRD && candidate.sampleCount >= 3) {
            val baseProtoReq = clusterThresholdFor(embedding.size, species) - 0.02f
            var compatibleProtoSamples = 0
            var index = 0
            for (p in protos) {
                if (p.embedding.size != embedding.size) continue
                val ps = protoSims[index++]
                if (ps >= baseProtoReq && passesCoatAndMarkingCompatibility(
                        species,
                        computePetAppearanceComponentsFast(embedding, qSlice, p.embedding, p.petSliceInvNorms, ps),
                        ps
                    )
                ) {
                    compatibleProtoMatches++
                    compatibleProtoSamples += p.sampleCount.coerceAtLeast(1)
                    if (bestCandRaw < baseProtoReq + 0.02f && !hasDistinctViews && bestMatchingProto != null &&
                        p.embedding !== bestMatchingProto && FaceClusteringEngine.cosineSimilarity(p.embedding, bestMatchingProto) < 0.98f
                    ) hasDistinctViews = true
                }
            }
            val multiSamplePoseSupported = compatibleProtoMatches >= 2 ||
                (compatibleProtoSamples >= 2 && bestCandRaw >= baseProtoReq + 0.02f)
            if (!centroidCoatOk && !multiSamplePoseSupported) {
                return FaceClusteringEngine.CandidateEval(false, bestCandRaw, bestCandRaw, FaceClusteringEngine.FaceAgeBand.STANDARD, bestCandRaw)
            }
            // Anti-chaining anchor: a single outlier prototype inside a multi-photo mammal cluster
            // (cat, dog, rabbit, guinea pig) cannot pull in photos diverging sharply from the core centroid!
            val maxCentroidDrop = if (species == PetSpecies.CAT && candidate.sampleCount >= 3 && compatibleProtoMatches >= 1) {
                val coatSimVal = centroidAppearance?.coatSim
                val appSimVal = centroidAppearance?.appearanceSim
                if ((coatSimVal == null || coatSimVal >= 0.36f) && (appSimVal == null || appSimVal >= 0.42f)) {
                    0.15f
                } else {
                    0.11f
                }
            } else {
                0.11f
            }
            if (centroidSim >= 0f && centroidSim < bestCandRaw - maxCentroidDrop && !multiSamplePoseSupported) {
                return FaceClusteringEngine.CandidateEval(false, bestCandRaw, bestCandRaw, FaceClusteringEngine.FaceAgeBand.STANDARD, bestCandRaw)
            }
        } else if (!bestProtoIsConfirmed && !centroidCoatOk && candidate.sampleCount >= 2) {
            return FaceClusteringEngine.CandidateEval(false, bestCandRaw, bestCandRaw, FaceClusteringEngine.FaceAgeBand.STANDARD, bestCandRaw)
        }

        val repulsion = FaceClusteringEngine.evaluateNegativeRepulsionFast(
            embedding = embedding,
            queryInvNorm = queryInvNorm,
            positiveRawSim = bestCandRaw,
            negativePrototypes = candidate.negativePrototypes,
            negativeInvNorms = candidate.negativeInvNorms,
            isPet = true
        )
        if (repulsion.isHardVeto) {
            return FaceClusteringEngine.CandidateEval(
                eligible = false,
                effectiveSim = (bestCandRaw - repulsion.penalty).coerceAtLeast(-1f),
                rawSim = bestCandRaw,
                matchedBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                strongestCompatibleRaw = bestCandRaw,
                wasNegativeVeto = true
            )
        }

        val bodyCoatComp = centroidAppearance
        val isPetV2 = isPetV2Embedding(embedding.size)
        val qHeadVec = context.petHeadEmbedding
        val headDim = qHeadVec?.size ?: 0
        val isV2Head = headDim == PET_OPEN_NOODLE_VISUAL_SLOTS
        var headSim = HEAD_SIM_UNAVAILABLE
        var headSimToCentroid = HEAD_SIM_UNAVAILABLE
        if (species != PetSpecies.BIRD &&
            species != PetSpecies.REPTILE &&
            qHeadVec != null &&
            isValidPetHeadDim(headDim) &&
            (candidate.petHeadCentroid != null || candidate.petHeadPrototypes.isNotEmpty())
        ) {
            candidate.petHeadCentroid?.takeIf { it.size == headDim }?.let { hc ->
                val hs = FaceClusteringEngine.cosineSimilarity(qHeadVec, hc)
                headSimToCentroid = hs
                headSim = maxOf(headSim, hs)
            }
            for (hp in candidate.petHeadPrototypes) {
                if (hp.size == headDim) {
                    headSim = maxOf(headSim, FaceClusteringEngine.cosineSimilarity(qHeadVec, hp))
                }
            }
        }
        // Multi-cat household safety guards:
        // 1) Visible-head mismatch veto: when both photos show a localized cat head and headSim
        //    disagrees (including negative OpenNoodle-B ArcFace cosines in [-1..0.26]!) without
        //    high whole-body match, reject!
        // 2) Centroid-head anti-chaining anchor: on established multi-photo cat clusters, an outlier
        //    prototype cannot chain a different cat whose head diverges sharply from the cluster core.
        val hasValidHeadSim = headSim > HEAD_SIM_UNAVAILABLE_GUARD
        val hasValidHeadCentroidSim = headSimToCentroid > HEAD_SIM_UNAVAILABLE_GUARD
        val isHybridCat = species == PetSpecies.CAT && isHybridPetEmbedding(embedding.size)
        val isPetV2Cat = species == PetSpecies.CAT && isPetV2
        val catHeadMismatch = when {
            isPetV2Cat && isV2Head -> hasValidHeadSim && headSim <= 0.38f && bestCandRaw < 0.465f
            isHybridCat -> headSim in 0.44f..0.645f && bestCandRaw < 0.695f
            else -> false
        }
        val catCurledHeadless = (isHybridCat || isPetV2Cat) &&
            hasValidHeadCentroidSim &&
            headSimToCentroid <= (if (isV2Head) 0.22f else 0.439f) &&
            !isPetV2Cat &&
            (bodyCoatComp?.coatSim ?: 0f) >= 0.875f &&
            (bodyCoatComp?.spatialSim ?: 0f) >= 0.795f
        val catCentroidHeadConflict = !bestProtoIsConfirmed &&
            (isHybridCat || isPetV2Cat) &&
            candidate.sampleCount >= 2 &&
            hasValidHeadCentroidSim &&
            headSimToCentroid <= (if (isV2Head) 0.34f else 0.559f) &&
            headSim < (if (isV2Head) 0.52f else 0.80f) &&
            !catCurledHeadless &&
            bestCandRaw < singletonThresholdFor(embedding.size, species) + 0.03f
        if (catHeadMismatch || catCentroidHeadConflict) {
            return FaceClusteringEngine.CandidateEval(
                eligible = false,
                effectiveSim = (bestCandRaw - 0.045f - repulsion.penalty).coerceIn(-1f, 1f),
                rawSim = bestCandRaw,
                matchedBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                strongestCompatibleRaw = bestCandRaw
            )
        }

        val contextBonus = computePetContextBonus(
            context = context,
            candidate = candidate,
            rawVisualSimilarity = bestCandRaw,
            embeddingDim = embedding.size,
            species = species,
            coatSimilarity = bodyCoatComp?.coatSim,
            headSim = headSim
        )
        // Dual-View Head-to-Head bridge: supports both `"PHD2"` (`512-d` OpenNoodle-B Q4) and
        // legacy `"PHD1"` (`384-d` DINOv2-Small) head embeddings without coat conflicts.
        val dualHeadBonus = if (species != PetSpecies.BIRD &&
            species != PetSpecies.REPTILE &&
            hasValidHeadSim &&
            centroidCoatOk &&
            bestCandRaw >= clusterThresholdFor(embedding.size, species) - 0.14f &&
            (bodyCoatComp?.coatSim == null || bodyCoatComp.coatSim >= 0.35f)
        ) {
            val minHead = if (isV2Head) {
                if (species == PetSpecies.CAT) 0.58f else 0.54f
            } else {
                if (species == PetSpecies.CAT) 0.86f else 0.84f
            }
            if (headSim >= minHead) {
                val ceilHead = if (isV2Head) 0.82f else 0.97f
                (((headSim - minHead) / (ceilHead - minHead)).coerceIn(0.25f, 1f) * 0.14f)
            } else {
                val crossPhotoMinHead = if (isV2Head) {
                    if (species == PetSpecies.CAT) 0.48f else 0.42f
                } else {
                    if (species == PetSpecies.CAT) 0.72f else 0.70f
                }
                val clusterTh = clusterThresholdFor(embedding.size, species)
                val coatVal = bodyCoatComp?.coatSim ?: 0f
                val spatVal = bodyCoatComp?.spatialSim ?: 0f
                val coatStrong = coatVal >= 0.78f && spatVal >= 0.78f
                when {
                    isPetV2Cat && isV2Head &&
                        headSim >= 0.48f &&
                        coatVal >= 0.48f &&
                        bestCandRaw >= clusterTh - 0.02f ->
                        (((headSim - 0.46f) / 0.14f).coerceIn(0.35f, 1f) * 0.060f)
                    isHybridCat && !isV2Head &&
                        headSim >= 0.70f &&
                        coatVal >= 0.55f &&
                        bestCandRaw >= clusterTh - 0.02f ->
                        (((headSim - 0.68f) / 0.22f).coerceIn(0.35f, 1f) * 0.065f)
                    coatStrong && bestCandRaw >= clusterTh - 0.08f && headSim >= crossPhotoMinHead ->
                        (((headSim - crossPhotoMinHead) / (minHead - crossPhotoMinHead)).coerceIn(0.35f, 1f) * 0.055f)
                    else -> 0f
                }
            }
        } else 0f
        val catWeakHeadSuppress = species == PetSpecies.CAT && hasValidHeadSim && headSim < (if (isV2Head) 0.44f else 0.67f)
        val consensusBonus = if (catWeakHeadSuppress) 0f else FaceClusteringEngine.computeMultiPrototypeConsensusBonusFromArray(
            sims = protoSims,
            count = protoCount,
            sampleCount = candidate.sampleCount,
            embeddingDim = embedding.size,
            isYouth = false,
            isPet = true
        )
        val coatAgreedBonus = if (!catWeakHeadSuppress &&
            species == PetSpecies.CAT &&
            candidate.sampleCount >= 3 &&
            bodyCoatComp != null &&
            (!isPetV2 || (hasValidHeadSim && headSim >= 0.48f) || bestCandRaw >= clusterThresholdFor(embedding.size, species))
        ) {
            val coatSimVal = bodyCoatComp.coatSim
            val appSimVal = bodyCoatComp.appearanceSim
            if (coatSimVal != null && appSimVal != null && coatSimVal >= 0.66f && appSimVal >= 0.64f) {
                (((coatSimVal - 0.66f) * 0.08f) + ((appSimVal - 0.64f) * 0.04f))
                    .coerceIn(0f, 0.025f)
            } else {
                0f
            }
        } else {
            0f
        }
        // Never stack weak context, consensus and fur bonuses to rescue a low raw score.
        // Require independent support from the profile core and its best matching view.
        val markingBonus = if (!catWeakHeadSuppress &&
            (species == PetSpecies.DOG || species == PetSpecies.CAT) &&
            bestMatchingProto != null && isDinoPetEmbedding(embedding.size) &&
            bestCandRaw >= clusterThresholdFor(embedding.size, species) - 0.025f &&
            centroidSim >= bestCandRaw - 0.06f && centroidCoatOk
        ) {
            val best = regionalMarkingSupport(embedding, bestMatchingProto)
            val core = if (bestMatchingProto === candidate.centroid) best
                else regionalMarkingSupport(embedding, candidate.centroid)
            minOf(best, core) * 0.024f
        } else 0f
        // A new angle can sit between two familiar views. Only bridge the last 0.02
        // when both views agree on markings and the full profile independently clears
        // the stricter merge threshold. Keep the actual raw score for rivalry checks.
        val coreSupportMinHead = if (isV2Head) 0.34f else 0.62f
        val coreSupport = if (hasDistinctViews && compatibleProtoMatches >= 2 && centroidCoatOk &&
            (species == PetSpecies.DOG || species == PetSpecies.CAT) && isDinoPetEmbedding(embedding.size) &&
            centroidSim >= autoConsolidateThresholdFor(embedding.size, species) &&
            (qHeadVec == null || (!hasValidHeadSim) || headSim >= coreSupportMinHead) &&
            candidate.negativePrototypes.isEmpty()
        ) (centroidSim - bestCandRaw).coerceIn(0f, 0.02f) else 0f
        val sameViewpointBonus = if (!catWeakHeadSuppress &&
            centroidCoatOk &&
            context.petViewpointCode > 0 &&
            bestMatchingProtoObj?.viewpointCode == context.petViewpointCode &&
            bestCandRaw >= clusterThresholdFor(embedding.size, species) - 0.03f
        ) 0.015f else 0f
        val householdPriorBonus = computeHouseholdPetPriorBonus(
            species = species,
            context = context,
            candidate = candidate,
            rawSim = bestCandRaw,
            embeddingDim = embedding.size,
            coatCompatible = centroidCoatOk && !catWeakHeadSuppress
        )
        val support = maxOf(
            contextBonus + consensusBonus + coatAgreedBonus + householdPriorBonus,
            markingBonus + sameViewpointBonus,
            maxOf(dualHeadBonus, coreSupport)
        )
        val profileAdjustment = if (species == PetSpecies.DOG && embedding.size == PET_DINOV2_EMBEDDING_DIM &&
            centroidCoatOk && bestMatchingProto != null
        ) {
            if (candidate.sampleCount >= 3 && protoCount >= 3) {
                if (bestCandRaw in .60f..1f && centroidSim in 0f..1f) {
                    val qProj = queryDogProjProvider?.invoke() ?: DogProfileMetric.projectVector(embedding)
                    val bestProj = bestMatchingProtoObj?.dogProjection
                        ?: if (bestMatchingProto === candidate.centroid) candidate.dogProjection
                        else DogProfileMetric.projectVector(bestMatchingProto)
                    dogProfileAdjustment(bestCandRaw, centroidSim) + DogProfileMetric.adjustmentFast(
                        embedding, qProj, bestMatchingProto, bestProj,
                        candidate.centroid, candidate.dogProjection, bestCandRaw, centroidSim
                    )
                } else {
                    dogProfileAdjustment(bestCandRaw, centroidSim)
                }
            } else if (bestCandRaw in 0.56f..1f) {
                val qProj = queryDogProjProvider?.invoke() ?: DogProfileMetric.projectVector(embedding)
                val bestProj = bestMatchingProtoObj?.dogProjection
                    ?: if (bestMatchingProto === candidate.centroid) candidate.dogProjection
                    else DogProfileMetric.projectVector(bestMatchingProto)
                DogProfileMetric.pairAdjustmentFast(embedding, qProj, bestMatchingProto, bestProj, bestCandRaw)
            } else 0f
        } else if (species == PetSpecies.DOG && embedding.size == PET_V2_DOG_EMBEDDING_DIM &&
            centroidCoatOk && bestMatchingProto != null && DogProfileMetric.isV2Available &&
            bestCandRaw in 0.30f..1f
        ) {
            DogProfileMetric.v2PairAdjustment(embedding, bestMatchingProto, bestCandRaw)
        } else 0f
        // Never stack positive profile evidence on top of existing bonuses.
        val adjustedSupport = if (profileAdjustment < 0f) support + profileAdjustment else maxOf(support, profileAdjustment)
        val effSim = (bestCandRaw + adjustedSupport - repulsion.penalty).coerceIn(-1f, 1f)
        val baseRequired = if (candidate.sampleCount <= 1) {
            singletonThresholdFor(embedding.size, species)
        } else {
            clusterThresholdFor(embedding.size, species)
        }
        val minAllowed = when {
            isPetV2HybridEmbedding(embedding.size) -> when (species) {
                PetSpecies.CAT -> 0.37f
                PetSpecies.BIRD -> 0.30f
                else -> 0.37f
            }
            isPetV2DogEmbedding(embedding.size) -> when (species) {
                PetSpecies.CAT -> 0.42f
                PetSpecies.BIRD -> 0.33f
                else -> 0.46f
            }
            isHybridPetEmbedding(embedding.size) -> when (species) {
                PetSpecies.CAT -> 0.63f
                PetSpecies.BIRD -> 0.51f
                else -> 0.58f
            }
            isDinoBasePetEmbedding(embedding.size) -> when (species) {
                PetSpecies.CAT -> 0.76f
                PetSpecies.BIRD -> 0.58f
                else -> 0.70f
            }
            isDinoPetEmbedding(embedding.size) -> when (species) {
                PetSpecies.CAT -> 0.70f
                PetSpecies.BIRD -> 0.55f
                else -> 0.63f
            }
            isDeepPetEmbedding(embedding.size) -> when (species) {
                PetSpecies.CAT -> 0.61f
                PetSpecies.BIRD -> 0.50f
                else -> 0.56f
            }
            else -> 0.71f
        }
        val lowestRequired = (baseRequired - FaceClusteringEngine.MAX_CALIBRATION_RELAXATION).coerceIn(minAllowed, 0.90f)
        val calibration = if (effSim >= lowestRequired) calibrations?.invoke(candidate) else null
        val adjustedRequired = (baseRequired + (calibration?.thresholdDelta ?: 0f)).coerceIn(minAllowed, 0.90f)
        // Early guesses change the profile used for every later photo. If there is
        // no independent confirmation, let the reciprocal graph reconsider the
        // fragment after more photos arrive. Keep its score as a competing match.
        val hasMarkings = if (species == PetSpecies.CAT) {
            val markHeadMin = if (isV2Head) 0.38f else 0.68f
            val curledHeadMax = if (isV2Head) 0.22f else 0.44f
            (bodyCoatComp?.coatSim ?: 0f) >= 0.84f &&
                (bodyCoatComp?.spatialSim ?: 0f) >= 0.80f &&
                (!hasValidHeadSim || headSim >= markHeadMin || (headSim < curledHeadMax && (bodyCoatComp?.coatSim ?: 0f) >= 0.875f))
        } else {
            (bodyCoatComp?.coatSim ?: 0f) >= 0.78f &&
                (bodyCoatComp?.spatialSim ?: 0f) >= 0.78f
        }
        val defer = !bestProtoIsConfirmed && !candidate.isNamed && !candidate.isUserMerged && !hasMarkings &&
            isDinoPetEmbedding(embedding.size) && when (species) {
                PetSpecies.CAT -> when {
                    isPetV2 -> hasValidHeadSim && headSim < (if (isV2Head) 0.44f else 0.70f) && bestCandRaw < 0.475f
                    isHybridPetEmbedding(embedding.size) ->
                        // Hybrid DINOv2+MegaDescriptor separates real cats strongly when head agrees (>= 0.70);
                        // defer weak-head low-visual guesses so reciprocal consolidation decides cleanly!
                        hasValidHeadSim && headSim < 0.70f && bestCandRaw < 0.715f
                    else -> hasValidHeadSim && headSim < 0.95f &&
                        (headSim < 0.90f || minOf(bestCandRaw, centroidSim) < 0.92f)
                }
                PetSpecies.DOG -> when {
                    isPetV2HybridEmbedding(embedding.size) ->
                        (!hasValidHeadSim || headSim < 0.56f) && bestCandRaw < 0.48f && centroidSim < 0.45f
                    isPetV2DogEmbedding(embedding.size) ->
                        (!hasValidHeadSim || headSim < 0.56f) && bestCandRaw < 0.65f && centroidSim < 0.62f
                    embedding.size == PET_DINOV2_EMBEDDING_DIM -> headSim < 0.84f &&
                        (bestCandRaw < 0.87f || centroidSim < 0.84f)
                    else -> false
                }
                else -> false
            }
        return FaceClusteringEngine.CandidateEval(
            eligible = !defer && effSim >= adjustedRequired,
            effectiveSim = effSim,
            rawSim = bestCandRaw,
            matchedBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            strongestCompatibleRaw = bestCandRaw
        )
    }

    /**
     * Per-pair Diagonal-LDA Fisher Discriminant tie-breaker for confirmed multi-pet households:
     * when two confirmed distinct pets of the same species (both named, co-occurring in a photo,
     * or user-rejected) collide within the ambiguity margin, projects the query onto the exact
     * separating axis `w_d = (muA_d - muB_d) / (varA_d + varB_d + eps)` so dimensions shared by
     * both cats are ignored and only the features that differentiate Pet A from Pet B vote!
     *
     * Returns normalized signed margin in `[-1..+1]` (`> +0.55f` decisively confirms `winner`).
     */
    internal fun computeRivalFisherPreference(
        query: FloatArray,
        winner: FaceClusteringEngine.ClusterCandidate,
        runnerUp: FaceClusteringEngine.ClusterCandidate
    ): Float {
        val dim = query.size
        if (dim < 64) return 0f
        val protosA = winner.prototypes.map { it.embedding }.filter { it.size == dim }
        val protosB = runnerUp.prototypes.map { it.embedding }.filter { it.size == dim }
        if (protosA.size < 3 || protosB.size < 3) return 0f

        val muA = FloatArray(dim)
        val muB = FloatArray(dim)
        for (v in protosA) for (d in 0 until dim) muA[d] += v[d]
        for (v in protosB) for (d in 0 until dim) muB[d] += v[d]
        val invA = 1f / protosA.size.toFloat()
        val invB = 1f / protosB.size.toFloat()
        for (d in 0 until dim) {
            muA[d] *= invA
            muB[d] *= invB
        }

        val varA = FloatArray(dim)
        val varB = FloatArray(dim)
        for (v in protosA) for (d in 0 until dim) {
            val diff = v[d] - muA[d]
            varA[d] += diff * diff
        }
        for (v in protosB) for (d in 0 until dim) {
            val diff = v[d] - muB[d]
            varB[d] += diff * diff
        }
        var meanVarSum = 0.0
        for (d in 0 until dim) meanVarSum += (varA[d] * invA) + (varB[d] * invB)
        val epsShrink = maxOf((meanVarSum / dim.toDouble()).toFloat() * 0.5f, 0.25f / dim.toFloat())
        val w = FloatArray(dim)
        for (d in 0 until dim) {
            val denom = (varA[d] * invA) + (varB[d] * invB) + epsShrink
            w[d] = (muA[d] - muB[d]) / denom
        }
        val wUnit = FaceClusteringEngine.l2Normalize(w)
        var qProj = 0f
        var halfSep = 0f
        for (d in 0 until dim) {
            val mid = 0.5f * (muA[d] + muB[d])
            qProj += (query[d] - mid) * wUnit[d]
            halfSep += (muA[d] - mid) * wUnit[d]
        }
        if (halfSep <= 0.03f) return 0f
        return (qProj / halfSep).coerceIn(-1.5f, 1.5f)
    }

    /**
     * Finds the best matching existing pet cluster of the exact same [species], evaluating every
     * multi-prototype template (up to 16 pose/lighting prototypes) alongside Top-K consensus,
     * per-pet adaptive rival calibration, hard-negative repulsion, burst/owner context,
     * Rival Fisher discriminant tie-breaking, and ambiguity margin protection!
     */
    fun findBestMatchingPetCluster(
        species: PetSpecies,
        embedding: FloatArray,
        candidates: List<FaceClusteringEngine.ClusterCandidate>,
        forbiddenPersonIds: Set<String> = emptySet(),
        context: FaceClusteringEngine.PhotoMatchContext = FaceClusteringEngine.PhotoMatchContext(),
        requireAmbiguityMargin: Boolean = true,
        calibrations: ((FaceClusteringEngine.ClusterCandidate) -> FaceClusteringEngine.ClusterCalibration?)? = null,
        rejectedPairs: Set<String> = emptySet()
    ): FaceClusteringEngine.MatchResult? {
        if (!isValidPetEmbeddingDim(embedding.size) || candidates.isEmpty()) return null
        val queryInvNorm = FaceClusteringEngine.computeInvNorm(embedding)
        if (queryInvNorm <= 0f) return null
        val effectiveCalibrations = calibrations ?: if (candidates.size >= 2 ||
            candidates.any { it.sampleCount >= 8 && it.prototypes.size >= 3 }
        ) {
            FaceClusteringEngine.onDemandClusterCalibrations(candidates, rejectedPairs)
        } else {
            null
        }

        var bestCandidate: FaceClusteringEngine.ClusterCandidate? = null
        var runnerUpCandidate: FaceClusteringEngine.ClusterCandidate? = null
        var bestEffSim = -1f
        var bestRawSim = -1f
        var runnerUpEffSim = -1f
        var runnerUpRawSim = -1f
        var runnerUpEligible = false

        // Same-species home-resident distinctiveness guard: if >= 2 same-species pets with
        // compatible coat both live at this exact home GPS, suppress the home prior so two
        // lookalike household pets (e.g. two black labs) NEVER cross-merge via home GPS!
        val effectiveContext = if (context.hasValidGps && !context.suppressHomeResidentBonus) {
            var coatCompatHomePets = 0
            for (cand in candidates) {
                if (cand.entityKind != species.entityKind || cand.personId in forbiddenPersonIds) continue
                if (!FaceClusteringEngine.isAtRecurringHomeLocation(context, cand)) continue
                if (cand.centroid.size == embedding.size &&
                    passesCoatAndMarkingCompatibility(species, embedding, cand.centroid, 0.70f)
                ) {
                    coatCompatHomePets++
                    if (coatCompatHomePets >= 2) break
                }
            }
            if (coatCompatHomePets >= 2) context.copy(suppressHomeResidentBonus = true) else context
        } else {
            context
        }

        val querySliceInv = computePetSliceInvNorms(embedding)
        var cachedQueryDogProj: DogProfileMetric.VectorProjection? = null
        val queryDogProjProvider: (() -> DogProfileMetric.VectorProjection)? =
            if (species == PetSpecies.DOG && embedding.size == PET_DINOV2_EMBEDDING_DIM) {
                { cachedQueryDogProj ?: DogProfileMetric.projectVector(embedding).also { cachedQueryDogProj = it } }
            } else null

        for (candidate in candidates) {
            if (candidate.entityKind != species.entityKind) continue
            if (candidate.personId in forbiddenPersonIds) continue

            val eval = evaluatePetAgainstCandidate(
                embedding = embedding,
                context = effectiveContext,
                candidate = candidate,
                calibrations = effectiveCalibrations,
                queryInvNorm = queryInvNorm,
                querySliceInv = querySliceInv,
                queryDogProjProvider = queryDogProjProvider
            )
            if (eval.rawSim < 0f) continue

            if (eval.eligible) {
                if (eval.effectiveSim > bestEffSim) {
                    if (bestEffSim > runnerUpEffSim) {
                        runnerUpEffSim = bestEffSim
                        runnerUpRawSim = bestRawSim
                        runnerUpEligible = true
                        runnerUpCandidate = bestCandidate
                    }
                    bestEffSim = eval.effectiveSim
                    bestRawSim = eval.rawSim
                    bestCandidate = candidate
                } else if (eval.effectiveSim > runnerUpEffSim) {
                    runnerUpEffSim = eval.effectiveSim
                    runnerUpRawSim = eval.rawSim
                    runnerUpEligible = true
                    runnerUpCandidate = candidate
                }
            } else if (!eval.wasNegativeVeto && eval.effectiveSim > runnerUpEffSim) {
                runnerUpEffSim = eval.effectiveSim
                runnerUpRawSim = eval.rawSim
                runnerUpEligible = false
                runnerUpCandidate = candidate
            }
        }

        var winner = bestCandidate ?: return null
        var resolvedByDualHeadTieBreak = false
        val qHead = context.petHeadEmbedding
        val initialRunner = runnerUpCandidate
        if (qHead != null &&
            initialRunner != null &&
            bestEffSim - runnerUpEffSim < 0.055f &&
            (winner.petHeadCentroid != null || winner.petHeadPrototypes.isNotEmpty()) &&
            (initialRunner.petHeadCentroid != null || initialRunner.petHeadPrototypes.isNotEmpty())
        ) {
            fun bestHeadCosine(cand: FaceClusteringEngine.ClusterCandidate): Float {
                var bestH = -1f
                cand.petHeadCentroid?.takeIf { it.size == qHead.size }?.let {
                    bestH = maxOf(bestH, FaceClusteringEngine.cosineSimilarity(qHead, it))
                }
                for (hp in cand.petHeadPrototypes) {
                    if (hp.size == qHead.size) bestH = maxOf(bestH, FaceClusteringEngine.cosineSimilarity(qHead, hp))
                }
                return bestH
            }
            val headBest = bestHeadCosine(winner)
            val headRunner = bestHeadCosine(initialRunner)
            val bothHeadsComparable = headBest > HEAD_SIM_UNAVAILABLE_GUARD && headRunner > HEAD_SIM_UNAVAILABLE_GUARD
            val minHeadRunner = if (qHead.size == PET_OPEN_NOODLE_VISUAL_SLOTS) 0.44f else 0.72f
            if (bothHeadsComparable &&
                headRunner >= minHeadRunner &&
                headRunner >= headBest + 0.06f &&
                runnerUpEligible
            ) {
                val prevWin = winner
                val prevEff = bestEffSim
                val prevRaw = bestRawSim
                winner = initialRunner
                bestEffSim = runnerUpEffSim
                bestRawSim = runnerUpRawSim
                runnerUpCandidate = prevWin
                runnerUpEffSim = prevEff
                runnerUpRawSim = prevRaw
                resolvedByDualHeadTieBreak = true
            } else if (bothHeadsComparable && headBest >= minHeadRunner && headBest >= headRunner + 0.06f) {
                resolvedByDualHeadTieBreak = true
            }
        }
        // Lazy Personal Multi-Class Ridge calibrator: only fit O(N^2 D + N^3) Cholesky head when
        // a confirmed household rival actually triggers the safety veto or ambiguity tie-breaker!
        var personalPetModelLoaded = false
        var cachedPersonalPetModel: PersonalLibraryCalibrator.CalibratedModel? = null
        fun getPersonalPetModel(): PersonalLibraryCalibrator.CalibratedModel? {
            if (!personalPetModelLoaded) {
                personalPetModelLoaded = true
                if ((isDinoPetEmbedding(embedding.size) || isHybridPetEmbedding(embedding.size)) &&
                    candidates.size >= 3
                ) {
                    cachedPersonalPetModel = PersonalLibraryCalibrator.getOrFit(
                        candidates = candidates,
                        rejectedPairs = rejectedPairs,
                        targetEntityKind = species.entityKind,
                        targetDim = embedding.size
                    )
                }
            }
            return cachedPersonalPetModel
        }
        fun areConfirmedPetRivals(a: FaceClusteringEngine.ClusterCandidate, b: FaceClusteringEngine.ClusterCandidate): Boolean {
            if (a.isNamed && b.isNamed) return true
            if (b.personId in a.cannotLinkPersonIds || a.personId in b.cannotLinkPersonIds) return true
            if (FaceClusteringEngine.isRejectedPair(a, b, rejectedPairs)) return true
            if (a.photoIds.isNotEmpty() && b.photoIds.isNotEmpty()) {
                val ignA = a.multiFrameVideoItemIds
                val ignB = b.multiFrameVideoItemIds
                if (b.photoIds.any { it !in ignA && it !in ignB && it in a.photoIds }) return true
            }
            return false
        }
        // Fisher Linear Discriminant + Personal Multi-Class Ridge safety veto against close confirmed household rivals
        val rivalForSafety = runnerUpCandidate
        val rivalSafetyFloor = if (isPetV2Embedding(embedding.size)) 0.36f else 0.65f
        if (rivalForSafety != null && runnerUpEffSim >= rivalSafetyFloor) {
            val confirmedRivals = areConfirmedPetRivals(winner, rivalForSafety)
            if (confirmedRivals) {
                if (computeRivalFisherPreference(embedding, winner, rivalForSafety) < -0.25f) return null
                val personalPetModel = getPersonalPetModel()
                if (personalPetModel != null) {
                    val pW = personalPetModel.score(embedding, winner.personId)
                    val pR = personalPetModel.score(embedding, rivalForSafety.personId)
                    if (pW != null && pR != null && pR - pW >= PersonalLibraryCalibrator.RIVAL_VETO_MARGIN) {
                        return null
                    }
                }
            }
        }
        if (requireAmbiguityMargin && runnerUpEffSim > 0f) {
            val bypassRaw = when {
                species == PetSpecies.BIRD && isPetV2Embedding(embedding.size) -> 0.56f
                species == PetSpecies.BIRD && isHybridPetEmbedding(embedding.size) -> 0.74f
                species == PetSpecies.BIRD && isDinoPetEmbedding(embedding.size) -> 0.78f
                species == PetSpecies.BIRD && isDeepPetEmbedding(embedding.size) -> 0.72f
                isPetV2Embedding(embedding.size) -> PET_V2_AMBIGUITY_BYPASS_RAW_SIM
                isHybridPetEmbedding(embedding.size) -> PET_HYBRID_AMBIGUITY_BYPASS_RAW_SIM
                isDinoPetEmbedding(embedding.size) -> PET_DINOV2_AMBIGUITY_BYPASS_RAW_SIM
                isDeepPetEmbedding(embedding.size) -> PET_DEEP_AMBIGUITY_BYPASS_RAW_SIM
                else -> PET_AMBIGUITY_BYPASS_RAW_SIM
            }
            val baseMargin = when {
                isPetV2Embedding(embedding.size) -> PET_V2_AMBIGUITY_MARGIN
                isHybridPetEmbedding(embedding.size) -> PET_HYBRID_AMBIGUITY_MARGIN
                isDinoPetEmbedding(embedding.size) -> PET_DINOV2_AMBIGUITY_MARGIN
                isDeepPetEmbedding(embedding.size) -> PET_DEEP_AMBIGUITY_MARGIN
                else -> PET_AMBIGUITY_MARGIN
            }
            val extraMargin = effectiveCalibrations?.invoke(winner)?.extraAmbiguityMargin ?: 0f
            val runnerUpIsSameSplit = runnerUpCandidate != null &&
                runnerUpEffSim < bestEffSim - 1e-4f &&
                FaceClusteringEngine.areLikelySameIdentitySplitFragments(winner, runnerUpCandidate, rejectedPairs)
            if (runnerUpIsSameSplit) {
                // Verify no distinct *third* non-split pet rival violates the ambiguity margin
                var thirdRival: FaceClusteringEngine.ClusterCandidate? = null
                var thirdEff = -1f
                for (other in candidates) {
                    if (other.entityKind != species.entityKind) continue
                    if (other.personId in forbiddenPersonIds) continue
                    if (other.personId == winner.personId || other.personId == runnerUpCandidate.personId) continue
                    if (FaceClusteringEngine.areLikelySameIdentitySplitFragments(winner, other, rejectedPairs)) continue
                    val oEval = evaluatePetAgainstCandidate(embedding, effectiveContext, other, effectiveCalibrations, queryInvNorm, querySliceInv, queryDogProjProvider)
                    if (!oEval.wasNegativeVeto && oEval.effectiveSim > thirdEff) {
                        thirdEff = oEval.effectiveSim
                        thirdRival = other
                    }
                }
                if (thirdEff >= bestEffSim) return null
                if (thirdEff > 0f && (bestRawSim < bypassRaw || extraMargin > 0f) &&
                    (bestEffSim - thirdEff) < baseMargin + extraMargin
                ) {
                    val rival3 = thirdRival
                    val confirmed3 = rival3 != null && areConfirmedPetRivals(winner, rival3)
                    val fisherPref = if (confirmed3) computeRivalFisherPreference(embedding, winner, rival3) else 0f
                    val personalRescue = fisherPref < 0.60f && confirmed3 && run {
                        val personalPetModel = getPersonalPetModel() ?: return@run false
                        val pW = personalPetModel.score(embedding, winner.personId) ?: return@run false
                        if (pW < PersonalLibraryCalibrator.RESCUE_MIN_WINNER_SCORE) return@run false
                        val splitIds = candidates
                            .filter {
                                it.entityKind == species.entityKind &&
                                    it.personId != winner.personId &&
                                    FaceClusteringEngine.areLikelySameIdentitySplitFragments(winner, it, rejectedPairs)
                            }
                            .mapTo(HashSet()) { it.personId }
                        pW - personalPetModel.bestOtherScore(embedding, winner.personId, splitIds) >=
                            PersonalLibraryCalibrator.RESCUE_MIN_MARGIN
                    }
                    if (fisherPref < 0.60f && !personalRescue) return null
                }
            } else if (!resolvedByDualHeadTieBreak) {
                if (runnerUpEffSim >= bestEffSim) return null
                if ((bestRawSim < bypassRaw || extraMargin > 0f) && (bestEffSim - runnerUpEffSim) < baseMargin + extraMargin) {
                    // Confirmed multi-pet household rival Fisher + Personal Ridge discriminant tie-breaker!
                    val rival = runnerUpCandidate
                    val confirmedRivals = rival != null && areConfirmedPetRivals(winner, rival)
                    val fisherPref = if (confirmedRivals) {
                        computeRivalFisherPreference(embedding, winner, rival)
                    } else {
                        0f
                    }
                    val personalRescue = fisherPref < 0.60f && confirmedRivals && run {
                        val personalPetModel = getPersonalPetModel() ?: return@run false
                        val pW = personalPetModel.score(embedding, winner.personId) ?: return@run false
                        if (pW < PersonalLibraryCalibrator.RESCUE_MIN_WINNER_SCORE) return@run false
                        val splitIds = candidates
                            .filter {
                                it.entityKind == species.entityKind &&
                                    it.personId != winner.personId &&
                                    FaceClusteringEngine.areLikelySameIdentitySplitFragments(winner, it, rejectedPairs)
                            }
                            .mapTo(HashSet()) { it.personId }
                        pW - personalPetModel.bestOtherScore(embedding, winner.personId, splitIds) >=
                            PersonalLibraryCalibrator.RESCUE_MIN_MARGIN
                    }
                    if (fisherPref < 0.60f && !personalRescue) {
                        return null
                    }
                }
            }
        }
        return FaceClusteringEngine.MatchResult(
            personId = winner.personId,
            similarity = bestEffSim,
            rawVisualSimilarity = bestRawSim.coerceIn(0f, 1f)
        )
    }

    /**
     * Exact 1-to-1 per-photo pet matcher using Kuhn-Munkres / Hungarian maximum-weight bipartite
     * assignment so two similar pets in the same photo never greedily steal each other's cluster!
     */
    fun assignPhotoPetsToClusters(
        pets: List<PhotoPetForAssignment>,
        candidates: List<FaceClusteringEngine.ClusterCandidate>,
        alreadyUsedPersonIds: Set<String> = emptySet(),
        rejectedPairs: Set<String> = emptySet()
    ): Map<Int, FaceClusteringEngine.MatchResult> {
        if (pets.isEmpty() || candidates.isEmpty()) return emptyMap()
        val calibrations = FaceClusteringEngine.onDemandClusterCalibrations(candidates, rejectedPairs)
        if (pets.size == 1) {
            val pet = pets[0]
            val match = findBestMatchingPetCluster(
                species = pet.species,
                embedding = pet.embedding,
                candidates = candidates,
                forbiddenPersonIds = alreadyUsedPersonIds + pet.forbiddenPersonIds,
                context = pet.context,
                requireAmbiguityMargin = true,
                calibrations = calibrations,
                rejectedPairs = rejectedPairs
            ) ?: return emptyMap()
            return mapOf(pet.petIndex to match)
        }

        val candidatesById = candidates.associateBy { it.personId }
        val pCount = pets.size
        val colIds = ArrayList<String>()
        val colIndexById = HashMap<String, Int>()
        val evalMatrix = Array(pCount) { HashMap<String, FaceClusteringEngine.CandidateEval>() }
        val nonEligRunnerUp = FloatArray(pCount) { -1f }

        for (i in 0 until pCount) {
            val pet = pets[i]
            if (!isValidPetEmbeddingDim(pet.embedding.size)) continue
            val queryInvNorm = FaceClusteringEngine.computeInvNorm(pet.embedding)
            if (queryInvNorm <= 0f) continue
            val querySliceInv = computePetSliceInvNorms(pet.embedding)
            var cachedDogProj: DogProfileMetric.VectorProjection? = null
            val dogProjProvider: (() -> DogProfileMetric.VectorProjection)? =
                if (pet.species == PetSpecies.DOG && pet.embedding.size == PET_DINOV2_EMBEDDING_DIM) {
                    { cachedDogProj ?: DogProfileMetric.projectVector(pet.embedding).also { cachedDogProj = it } }
                } else null
            for (candidate in candidates) {
                if (candidate.entityKind != pet.species.entityKind) continue
                if (candidate.personId in alreadyUsedPersonIds) continue
                if (candidate.personId in pet.forbiddenPersonIds) continue
                val eval = evaluatePetAgainstCandidate(
                    embedding = pet.embedding,
                    context = pet.context,
                    candidate = candidate,
                    calibrations = calibrations,
                    queryInvNorm = queryInvNorm,
                    querySliceInv = querySliceInv,
                    queryDogProjProvider = dogProjProvider
                )
                if (eval.rawSim < 0f) continue
                if (eval.eligible) {
                    evalMatrix[i][candidate.personId] = eval
                    if (candidate.personId !in colIndexById) {
                        colIndexById[candidate.personId] = colIds.size
                        colIds.add(candidate.personId)
                    }
                } else if (!eval.wasNegativeVeto && eval.effectiveSim > nonEligRunnerUp[i]) {
                    nonEligRunnerUp[i] = eval.effectiveSim
                }
            }
        }
        val mCols = colIds.size
        if (mCols == 0) return emptyMap()

        val totalCols = mCols + pCount
        val negInf = -1e4
        // Use per-row minimum actual eligible required threshold (respecting calibration relaxation)
        // minus 0.01 as unmatched dummy baseline so calibrated pet matches (e.g. 0.37 hybrid cat)
        // are never beaten by a higher uncalibrated dummy floor, while preventing 2 weak matches
        // from hijacking a stronger 1-to-1 match by sheer cardinality!
        val dummyBaseline = DoubleArray(pCount) { r ->
            val pet = pets[r]
            val minEligEff = evalMatrix[r].values.minOfOrNull { it.effectiveSim.toDouble() }
            val minReq = minOf(
                clusterThresholdFor(pet.embedding.size, pet.species).toDouble(),
                minEligEff ?: Double.MAX_VALUE
            )
            (minReq - 0.01).coerceAtLeast(if (isPetV2Embedding(pet.embedding.size)) 0.25 else 0.34)
        }
        val profits = Array(pCount) { r ->
            DoubleArray(totalCols) { c ->
                when {
                    c < mCols -> {
                        val eval = evalMatrix[r][colIds[c]]
                        if (eval != null) eval.effectiveSim.toDouble().coerceAtLeast(1e-4) else negInf
                    }
                    c == mCols + r -> dummyBaseline[r]
                    else -> negInf
                }
            }
        }
        val rejectedRows = BooleanArray(pCount)
        val activeProfits = Array(pCount) { profits[it].copyOf() }
        // Keep unmatched pets in the alternative solves as competing explanations. If a
        // winner fails the margin, its rival hasn't gained any new identity evidence.
        val initialAssignment = FaceClusteringEngine.solveMaxWeightBipartiteAssignment(activeProfits)
        var finalAssignment = initialAssignment
        while (true) {
            val bestWeight = finalAssignment.indices.sumOf { r -> activeProfits[r][finalAssignment[r]] }
            val newlyRejected = ArrayList<Int>()
            for (r in 0 until pCount) {
                val col = finalAssignment[r]
                if (rejectedRows[r] || col !in 0 until mCols) continue
                val pid = colIds[col]
                val eval = evalMatrix[r].getValue(pid)
                val pet = pets[r]
                val baseMargin = when {
                    isPetV2Embedding(pet.embedding.size) -> PET_V2_AMBIGUITY_MARGIN
                    isHybridPetEmbedding(pet.embedding.size) -> PET_HYBRID_AMBIGUITY_MARGIN
                    isDinoPetEmbedding(pet.embedding.size) -> PET_DINOV2_AMBIGUITY_MARGIN
                    isDeepPetEmbedding(pet.embedding.size) -> PET_DEEP_AMBIGUITY_MARGIN
                    else -> PET_AMBIGUITY_MARGIN
                }
                val bypassRaw = when {
                    pet.species == PetSpecies.BIRD && isPetV2Embedding(pet.embedding.size) -> 0.56f
                    pet.species == PetSpecies.BIRD && isHybridPetEmbedding(pet.embedding.size) -> 0.74f
                    pet.species == PetSpecies.BIRD && isDinoPetEmbedding(pet.embedding.size) -> 0.78f
                    pet.species == PetSpecies.BIRD && isDeepPetEmbedding(pet.embedding.size) -> 0.72f
                    isPetV2Embedding(pet.embedding.size) -> PET_V2_AMBIGUITY_BYPASS_RAW_SIM
                    isHybridPetEmbedding(pet.embedding.size) -> PET_HYBRID_AMBIGUITY_BYPASS_RAW_SIM
                    isDinoPetEmbedding(pet.embedding.size) -> PET_DINOV2_AMBIGUITY_BYPASS_RAW_SIM
                    isDeepPetEmbedding(pet.embedding.size) -> PET_DEEP_AMBIGUITY_BYPASS_RAW_SIM
                    else -> PET_AMBIGUITY_BYPASS_RAW_SIM
                }
                val extraMargin = calibrations(candidatesById.getValue(pid)).extraAmbiguityMargin
                val reqMargin = baseMargin + extraMargin
                if (nonEligRunnerUp[r] >= eval.effectiveSim) {
                    newlyRejected.add(r)
                    continue
                }
                val colContended = (0 until pCount).any { k -> k != r && !rejectedRows[k] && pid in evalMatrix[k] }
                val pidCand = candidatesById.getValue(pid)
                // Fisher Linear Discriminant safety veto against close confirmed household rivals (parity with single-pet path)
                val rivalSafetyFloor = if (isPetV2Embedding(pet.embedding.size)) 0.36f else 0.65f
                val fisherVetoed = evalMatrix[r].entries.any { (otherId, otherEval) ->
                    if (otherId == pid || otherEval.effectiveSim < rivalSafetyFloor) return@any false
                    val otherCand = candidatesById[otherId] ?: return@any false
                    val confirmedRival = (pidCand.isNamed && otherCand.isNamed) ||
                        otherCand.personId in pidCand.cannotLinkPersonIds ||
                        pidCand.personId in otherCand.cannotLinkPersonIds ||
                        FaceClusteringEngine.isRejectedPair(pidCand, otherCand, rejectedPairs) ||
                        (pidCand.photoIds.isNotEmpty() && otherCand.photoIds.any {
                            it !in pidCand.multiFrameVideoItemIds && it !in otherCand.multiFrameVideoItemIds && it in pidCand.photoIds
                        })
                    confirmedRival && computeRivalFisherPreference(pet.embedding, pidCand, otherCand) < -0.25f
                }
                if (fisherVetoed) {
                    newlyRejected.add(r)
                    continue
                }
                val tiedProfile = evalMatrix[r].any { (otherId, other) ->
                    otherId != pid &&
                        other.effectiveSim >= eval.effectiveSim &&
                        !( !colContended &&
                            other.effectiveSim > eval.effectiveSim + 1e-4f &&
                            candidatesById[otherId]?.let { c ->
                                FaceClusteringEngine.areLikelySameIdentitySplitFragments(pidCand, c, rejectedPairs)
                            } == true )
                }
                if (!colContended && !tiedProfile && extraMargin <= 0f && eval.rawSim >= bypassRaw) continue
                if (nonEligRunnerUp[r] > 0f && eval.effectiveSim - nonEligRunnerUp[r] < reqMargin) {
                    newlyRejected.add(r)
                    continue
                }
                activeProfits[r][col] = negInf
                val alternate = FaceClusteringEngine.solveMaxWeightBipartiteAssignment(activeProfits)
                val alternateWeight = alternate.indices.sumOf { k -> activeProfits[k][alternate[k]] }
                activeProfits[r][col] = eval.effectiveSim.toDouble().coerceAtLeast(1e-4)
                val anotherFaceWantsCol = alternate.indices.any { k -> k != r && alternate[k] == col }
                val altCol = alternate[r]
                val altIsOwnSplit = !colContended && !anotherFaceWantsCol && altCol in 0 until mCols &&
                    (bestWeight - alternateWeight) > 1e-4 &&
                    FaceClusteringEngine.areLikelySameIdentitySplitFragments(pidCand, candidatesById.getValue(colIds[altCol]), rejectedPairs)
                val hasAlternative = (altCol in 0 until mCols && !altIsOwnSplit) || anotherFaceWantsCol
                if (hasAlternative && bestWeight - alternateWeight < reqMargin) newlyRejected.add(r)
            }
            if (newlyRejected.isEmpty()) break
            // A rejected pet must release its tentative claim before evaluating the others.
            for (r in newlyRejected) {
                rejectedRows[r] = true
                activeProfits[r].fill(negInf, toIndex = mCols)
            }
            finalAssignment = FaceClusteringEngine.solveMaxWeightBipartiteAssignment(activeProfits)
        }

        val assigned = LinkedHashMap<Int, FaceClusteringEngine.MatchResult>(pCount)
        for (r in 0 until pCount) {
            val col = finalAssignment[r]
            if (col != initialAssignment[r] || col !in 0 until mCols) continue
            val pid = colIds[col]
            val eval = evalMatrix[r][pid] ?: continue
            val pet = pets[r]
            assigned[pet.petIndex] = FaceClusteringEngine.MatchResult(
                personId = pid,
                similarity = eval.effectiveSim,
                rawVisualSimilarity = eval.rawSim.coerceIn(0f, 1f)
            )
        }
        return assigned
    }

    /**
     * Independent multi-cutout pet matcher for verified sticker / grid collages (e.g. a Picsart
     * wallpaper showing 4 cutouts of Muis and 2 cutouts of Oreo). Unlike [assignPhotoPetsToClusters]
     * (which enforces strict 1-to-1 bijection and rejects multiple cutouts of the same cat via
     * self-contention), each collage cutout matches independently against [candidates], allowing
     * multiple non-overlapping cutouts (`IoU < 0.08`) to attach to the same pet cluster while
     * keeping coat compatibility, hard-negative repulsion, and rival ambiguity margin intact!
     */
    fun assignCollagePetsIndependently(
        pets: List<PhotoPetForAssignment>,
        boxByPetIndex: Map<Int, PersonMemoryEngine.FaceBox>,
        candidates: List<FaceClusteringEngine.ClusterCandidate>,
        existingBoxesByPersonId: Map<String, List<PersonMemoryEngine.FaceBox>> = emptyMap(),
        rejectedPairs: Set<String> = emptySet()
    ): Map<Int, FaceClusteringEngine.MatchResult> {
        if (pets.isEmpty() || candidates.isEmpty()) return emptyMap()
        val calibrations = FaceClusteringEngine.onDemandClusterCalibrations(candidates, rejectedPairs)
        val assignedBoxesByPerson = HashMap<String, MutableList<PersonMemoryEngine.FaceBox>>().apply {
            for ((pid, boxes) in existingBoxesByPersonId) {
                put(pid, boxes.toMutableList())
            }
        }
        val assigned = LinkedHashMap<Int, FaceClusteringEngine.MatchResult>(pets.size)
        for (pet in pets.sortedByDescending { it.qualityScore }) {
            val box = boxByPetIndex[pet.petIndex]
            val overlappingSamePersonIds = if (box != null) {
                assignedBoxesByPerson.entries
                    .filter { (_, boxes) -> boxes.any { PersonMemoryEngine.computeIoU(it, box) >= 0.08f } }
                    .mapTo(HashSet()) { it.key }
            } else emptySet()
            val match = findBestMatchingPetCluster(
                species = pet.species,
                embedding = pet.embedding,
                candidates = candidates,
                forbiddenPersonIds = pet.forbiddenPersonIds + overlappingSamePersonIds,
                context = pet.context,
                requireAmbiguityMargin = true,
                calibrations = calibrations,
                rejectedPairs = rejectedPairs
            ) ?: continue
            assigned[pet.petIndex] = match
            if (box != null) {
                assignedBoxesByPerson.getOrPut(match.personId) { mutableListOf() }.add(box)
            }
        }
        return assigned
    }

    /**
     * Attach-only household pet rescue for confident YOLO `CAT`/`DOG` detections rejected solely
     * by `PERSON`/`NO_ANIMAL` clutter (e.g. a cat held right in front of the owner's face, curled
     * on a lap in a sticker collage, or backlit in a dim bedroom).
     *
     * Strictly gated:
     *  - ONLY considers already-established same-species household pet clusters (`isNamed || sampleCount >= 3`).
     *  - NEVER spawns a new cluster.
     *  - Enforces coat & marking compatibility, negative-prototype repulsion, strict visual floor
     *    (`clusterThreshold - 0.035f`, or `clusterThreshold - 0.01f` for backlit dark-crop rescues),
     *    and clear rival ambiguity margin (`>= baseMargin`) so bare feet, werewolf masks, plush toys,
     *    and embroidered towels NEVER attach (`~0.05..0.18` vs `>= 0.385` floor!).
     */
    fun findEstablishedHouseholdPetAttachRescue(
        species: PetSpecies,
        embedding: FloatArray,
        candidates: List<FaceClusteringEngine.ClusterCandidate>,
        forbiddenPersonIds: Set<String> = emptySet(),
        context: FaceClusteringEngine.PhotoMatchContext = FaceClusteringEngine.PhotoMatchContext(),
        isBacklitDarkCrop: Boolean = false,
        rejectedPairs: Set<String> = emptySet()
    ): FaceClusteringEngine.MatchResult? {
        if (species != PetSpecies.CAT && species != PetSpecies.DOG) return null
        if (!isValidPetEmbeddingDim(embedding.size) || candidates.isEmpty()) return null
        val sameSpecies = candidates.filter { cand ->
            cand.entityKind == species.entityKind && cand.personId !in forbiddenPersonIds
        }
        if (sameSpecies.none { it.isNamed || it.sampleCount >= 3 }) return null

        val queryInvNorm = FaceClusteringEngine.computeInvNorm(embedding)
        if (queryInvNorm <= 0f) return null
        val querySliceInv = computePetSliceInvNorms(embedding)
        val calibrations = FaceClusteringEngine.onDemandClusterCalibrations(sameSpecies, rejectedPairs)
        val dim = embedding.size
        val baseCluster = clusterThresholdFor(dim, species)
        val contextFloor = when {
            isPetV2Embedding(dim) -> PET_V2_CONTEXT_VISUAL_FLOOR
            isHybridPetEmbedding(dim) -> PET_HYBRID_CONTEXT_VISUAL_FLOOR
            isDinoPetEmbedding(dim) -> PET_DINOV2_CONTEXT_VISUAL_FLOOR
            isDeepPetEmbedding(dim) -> PET_DEEP_CONTEXT_VISUAL_FLOOR
            else -> PET_CONTEXT_VISUAL_FLOOR
        }
        val minVisualFloor = if (isBacklitDarkCrop) {
            (baseCluster - 0.010f).coerceAtLeast(contextFloor + 0.030f)
        } else {
            (baseCluster - 0.035f).coerceAtLeast(contextFloor + 0.020f)
        }
        val baseMargin = when {
            isPetV2Embedding(dim) -> PET_V2_AMBIGUITY_MARGIN
            isHybridPetEmbedding(dim) -> PET_HYBRID_AMBIGUITY_MARGIN
            isDinoPetEmbedding(dim) -> PET_DINOV2_AMBIGUITY_MARGIN
            isDeepPetEmbedding(dim) -> PET_DEEP_AMBIGUITY_MARGIN
            else -> PET_AMBIGUITY_MARGIN
        }

        val qHead = context.petHeadEmbedding
        val minHeadSim = if (qHead != null && qHead.size == PET_OPEN_NOODLE_VISUAL_SLOTS) 0.30f else 0.55f

        var bestCand: FaceClusteringEngine.ClusterCandidate? = null
        var runnerCand: FaceClusteringEngine.ClusterCandidate? = null
        var bestEff = -1f
        var bestRaw = -1f
        var runnerEff = -1f
        for (cand in sameSpecies) {
            val eval = evaluatePetAgainstCandidate(
                embedding = embedding,
                context = context,
                candidate = cand,
                calibrations = calibrations,
                queryInvNorm = queryInvNorm,
                querySliceInv = querySliceInv
            )
            if (eval.rawSim < 0f || eval.wasNegativeVeto) continue
            // Always run hard-negative repulsion explicitly even if evaluatePetAgainstCandidate
            // returned early before repulsion!
            val explicitRepulsion = FaceClusteringEngine.evaluateNegativeRepulsionFast(
                embedding = embedding,
                queryInvNorm = queryInvNorm,
                positiveRawSim = eval.rawSim,
                negativePrototypes = cand.negativePrototypes,
                negativeInvNorms = cand.negativeInvNorms,
                isPet = true
            )
            if (explicitRepulsion.isHardVeto) continue
            val adjEff = (eval.effectiveSim - if (eval.eligible) 0f else explicitRepulsion.penalty).coerceAtLeast(-1f)
            val isEstablished = cand.isNamed || cand.sampleCount >= 3
            val centroidSim = if (cand.centroid.size == dim) {
                petAwareCosineSimilarity(embedding, cand.centroid)
            } else -1f
            val antiChainOk = centroidSim < 0f || centroidSim >= eval.rawSim - 0.15f
            val coatOk = cand.centroid.size == dim &&
                passesCoatAndMarkingCompatibility(species, embedding, cand.centroid, eval.rawSim)
            val headOk = if (qHead == null || (cand.petHeadCentroid == null && cand.petHeadPrototypes.isEmpty())) {
                true
            } else {
                var bestH = -2f
                cand.petHeadCentroid?.takeIf { it.size == qHead.size }?.let {
                    bestH = maxOf(bestH, FaceClusteringEngine.cosineSimilarity(qHead, it))
                }
                for (hp in cand.petHeadPrototypes) {
                    if (hp.size == qHead.size) bestH = maxOf(bestH, FaceClusteringEngine.cosineSimilarity(qHead, hp))
                }
                bestH <= HEAD_SIM_UNAVAILABLE_GUARD || bestH >= minHeadSim
            }
            val canWin = isEstablished && coatOk && antiChainOk && headOk && eval.rawSim >= minVisualFloor

            if (canWin && adjEff > bestEff) {
                if (bestEff > runnerEff) {
                    runnerEff = bestEff
                    runnerCand = bestCand
                }
                bestEff = adjEff
                bestRaw = eval.rawSim
                bestCand = cand
            } else if (adjEff > runnerEff) {
                runnerEff = adjEff
                runnerCand = cand
            }
        }
        val winner = bestCand ?: return null
        if (bestRaw < minVisualFloor) return null
        val extraMargin = calibrations(winner).extraAmbiguityMargin
        if (runnerEff > 0f && (bestEff - runnerEff) < baseMargin + extraMargin) return null
        val rival = runnerCand
        val rivalSafetyFloor = if (isPetV2Embedding(dim)) 0.36f else 0.65f
        if (rival != null && runnerEff >= rivalSafetyFloor) {
            val confirmedRivals = (winner.isNamed && rival.isNamed) ||
                rival.personId in winner.cannotLinkPersonIds ||
                winner.personId in rival.cannotLinkPersonIds
            if (confirmedRivals && computeRivalFisherPreference(embedding, winner, rival) < -0.25f) {
                return null
            }
        }
        return FaceClusteringEngine.MatchResult(
            personId = winner.personId,
            similarity = bestEff,
            rawVisualSimilarity = bestRaw.coerceIn(0f, 1f)
        )
    }

    /**
     * High-confidence cross-species visual identity rescue result when an unmatched pet detection
     * (e.g. a curled/loafing cat misclassified as `GUINEA_PIG` or `DOG`) unmistakably matches an
     * already-established mammal pet cluster in the user's gallery using the species-agnostic
     * DINOv2 + CIE-LAB coat + spatial marking subspace (`[118..dim)`).
     */
    data class CrossSpeciesPetRescue(
        val personId: String,
        val targetSpecies: PetSpecies,
        val visualSimilarity: Float,
        val alignedEmbedding: FloatArray
    )

    /**
     * Minimum breed-zeroed visual cosine required before an unmatched pet (or orphan 1–3 photo
     * misclassified pet cluster) can be rescued across mammal species into an established pet cluster.
     */
    fun crossSpeciesRescueThresholdFor(dim: Int): Float = when {
        isPetV2HybridEmbedding(dim) -> 0.590f
        isPetV2DogEmbedding(dim) -> 0.610f
        isHybridPetEmbedding(dim) -> 0.805f
        isDinoBasePetEmbedding(dim) -> 0.875f
        isDinoPetEmbedding(dim) -> 0.855f
        isDeepPetEmbedding(dim) -> 0.780f
        else -> 0.860f
    }

    internal fun findCrossSpeciesEstablishedPetRescue(
        detectedSpecies: PetSpecies,
        embedding: FloatArray,
        candidates: List<FaceClusteringEngine.ClusterCandidate>,
        forbiddenPersonIds: Set<String> = emptySet(),
        juryVerdict: SubjectVerificationJury.PetVerdict? = null,
        minEstablishedSamples: Int = 2,
        thresholdBoost: Float = 0f
    ): CrossSpeciesPetRescue? {
        if (!detectedSpecies.isConfusableDomesticMammal) return null
        if (!isValidPetEmbeddingDim(embedding.size) || candidates.isEmpty()) return null
        val isV2 = isPetV2Embedding(embedding.size)
        val alignedProbe = zeroMismatchedBreedSlice(embedding)
        val minFloor = (crossSpeciesRescueThresholdFor(embedding.size) + thresholdBoost)
            .coerceIn(if (isV2) 0.52f else 0.75f, 0.96f)

        var bestCandidate: FaceClusteringEngine.ClusterCandidate? = null
        var bestSpecies: PetSpecies? = null
        var bestSim = -1f
        var bestCoatSim: Float? = null
        var runnerUpSim = -1f

        for (cand in candidates) {
            if (cand.personId in forbiddenPersonIds) continue
            val candSpecies = PetSpecies.fromEntityKind(cand.entityKind) ?: continue
            if (!candSpecies.isConfusableDomesticMammal) continue
            val exactDim = cand.centroid.size == embedding.size || cand.prototypes.any { it.embedding.size == embedding.size }
            val crossSubspace = !exactDim && (
                isCrossDimMammalPair(embedding.size, cand.centroid.size) ||
                    cand.prototypes.any { isCrossDimMammalPair(embedding.size, it.embedding.size) }
                )
            if (!exactDim && !crossSubspace) continue

            val activeProbe = if (crossSubspace) projectToCommonCrossSpeciesSubspace(embedding) else alignedProbe

            // Compute breed-zeroed max similarity over all prototypes + centroid (and keep winning vector)
            var candBestSim = -1f
            var candBestVec: FloatArray? = null
            if (cand.centroid.size == embedding.size || (crossSubspace && isCrossDimMammalPair(embedding.size, cand.centroid.size))) {
                val alignedCent = if (crossSubspace) projectToCommonCrossSpeciesSubspace(cand.centroid) else zeroMismatchedBreedSlice(cand.centroid)
                val s = FaceClusteringEngine.cosineSimilarity(activeProbe, alignedCent)
                if (s > candBestSim) {
                    candBestSim = s
                    candBestVec = alignedCent
                }
            }
            for (p in cand.prototypes) {
                if (p.embedding.size == embedding.size || (crossSubspace && isCrossDimMammalPair(embedding.size, p.embedding.size))) {
                    val alignedProto = if (crossSubspace) projectToCommonCrossSpeciesSubspace(p.embedding) else zeroMismatchedBreedSlice(p.embedding)
                    val s = FaceClusteringEngine.cosineSimilarity(activeProbe, alignedProto)
                    if (s > candBestSim) {
                        candBestSim = s
                        candBestVec = alignedProto
                    }
                }
            }
            if (candBestSim < 0f || candBestVec == null) continue

            val isDifferentSpecies = candSpecies != detectedSpecies
            val isEstablished = cand.isNamed || cand.sampleCount >= minEstablishedSamples

            // Negative repulsion check (breed-zeroed so cross-species hard negatives still repel!)
            val alignedNegs = if (cand.negativePrototypes.isNotEmpty()) {
                cand.negativePrototypes.mapNotNull { neg ->
                    when {
                        neg.size == activeProbe.size && isValidPetEmbeddingDim(neg.size) -> zeroMismatchedBreedSlice(neg)
                        crossSubspace && isCrossDimMammalPair(activeProbe.size, neg.size) -> projectToCommonCrossSpeciesSubspace(neg)
                        else -> null
                    }
                }
            } else emptyList()
            val negEval = FaceClusteringEngine.evaluateNegativeRepulsion(
                embedding = activeProbe,
                positiveRawSim = candBestSim,
                negativePrototypes = alignedNegs,
                isPet = true
            )
            if (negEval.isHardVeto) continue

            // Check coat & marking compatibility against the winning prototype/centroid
            val comp = computePetAppearanceComponents(activeProbe, candBestVec)
            val coatOk = passesCoatAndMarkingCompatibility(candSpecies, activeProbe, candBestVec, candBestSim) &&
                (comp.coatSim == null || comp.coatSim >= 0.40f)

            val candidateFloor = if (crossSubspace) {
                val commonDim = if (isV2) PET_V2_DOG_EMBEDDING_DIM else PET_DINOV2_EMBEDDING_DIM
                (crossSpeciesRescueThresholdFor(commonDim) + thresholdBoost)
                    .coerceIn(if (isV2) 0.52f else 0.75f, 0.96f)
            } else {
                minFloor
            }
            val eligibleTarget = isDifferentSpecies && isEstablished && candBestSim >= candidateFloor && coatOk
            if (eligibleTarget) {
                if (candBestSim > bestSim) {
                    if (bestSim > runnerUpSim) runnerUpSim = bestSim
                    bestSim = candBestSim
                    bestCandidate = cand
                    bestSpecies = candSpecies
                    bestCoatSim = comp.coatSim
                } else if (candBestSim > runnerUpSim) {
                    runnerUpSim = candBestSim
                }
            } else if (candBestSim > runnerUpSim) {
                // Any strong same-species or non-established pet cluster still competes in the ambiguity margin!
                runnerUpSim = candBestSim
            }
        }

        val winner = bestCandidate ?: return null
        val winnerSpecies = bestSpecies ?: return null

        // Unambiguous margin over any rival pet cluster (same or different species)
        if (runnerUpSim > 0f) {
            val margin = bestSim - runnerUpSim
            val bypass = if (isV2) (bestSim >= 0.74f && runnerUpSim < 0.68f) else (bestSim >= 0.915f && runnerUpSim < 0.875f)
            if (!bypass && margin < 0.045f) return null
        }

        // SigLIP 2 contradiction safety check: if SigLIP 2 overwhelmingly favors the detected species
        // AND sees near-zero probability for the target species, only allow rescue on an unmistakable
        // extraordinary visual match with strong coat agreement (>= 0.48).
        if (juryVerdict != null && !juryVerdict.reject && juryVerdict.domesticConceptProbs.isNotEmpty()) {
            val targetProb = juryVerdict.probOf(SubjectVerificationJury.petConceptFor(winnerSpecies)) ?: 0f
            val detectedProb = juryVerdict.probOf(SubjectVerificationJury.petConceptFor(detectedSpecies)) ?: 0f
            val strongVlmContradiction = targetProb < 0.02f && detectedProb >= 0.88f
            if (strongVlmContradiction) {
                val extraordinaryBar = if (isV2) 0.74f else 0.915f
                val extraordinaryVisual = bestSim >= extraordinaryBar && (bestCoatSim == null || bestCoatSim >= 0.48f)
                if (!extraordinaryVisual) return null
            }
        }

        val targetDim = winner.centroid.size
        val resolvedAligned = if (targetDim != embedding.size && isCrossDimMammalPair(embedding.size, targetDim)) {
            padOrAlignToTargetDim(embedding, targetDim)
        } else {
            alignedProbe
        }
        return CrossSpeciesPetRescue(
            personId = winner.personId,
            targetSpecies = winnerSpecies,
            visualSimilarity = bestSim.coerceIn(0f, 1f),
            alignedEmbedding = resolvedAligned
        )
    }

    /**
     * Breaks noisy/low-light single-pet tight-crop species misclassifications when whole-photo
     * EfficientNet-Lite2 already confidently classified the image as the true domestic pet species:
     *  - `DOG -> CAT` (ImageNet has 118 dog classes vs only 5 cat classes, so zoomed cat loaves leak into DOG),
     *  - `CAT -> DOG` (fluffy small dogs like Pomeranians/Chihuahuas misclaimed as CAT on tight crops),
     *  - `DOG/CAT -> RABBIT` or `DOG/CAT -> GUINEA_PIG` (COCO has no rabbit/guinea-pig class, so YOLO
     *    frequently guesses DOG or CAT on rabbits and guinea pigs).
     * Never overrides multi-pet photos, tiny background pets, or strong opposing confirmations.
     */
    internal fun resolveSinglePetWholePhotoSpeciesConsensus(
        detectedSpecies: PetSpecies,
        cropAnalysis: AnimalTaxonomy.Analysis,
        wholePhotoAnalysis: AnimalTaxonomy.Analysis?,
        juryVerdict: SubjectVerificationJury.PetVerdict?,
        singlePetInPhoto: Boolean,
        petAreaFraction: Float
    ): PetSpecies {
        if (!singlePetInPhoto || wholePhotoAnalysis == null || petAreaFraction < 0.08f) {
            return detectedSpecies
        }
        val wholeGroup = AnimalTaxonomy.confidentGroup(wholePhotoAnalysis) ?: return detectedSpecies
        val cropDog = cropAnalysis.massOf(AnimalTaxonomy.Group.DOG)
        val cropCat = cropAnalysis.massOf(AnimalTaxonomy.Group.CAT)

        // 1. DOG -> CAT when whole photo is confidently CAT
        if (detectedSpecies == PetSpecies.DOG && wholeGroup == AnimalTaxonomy.Group.CAT) {
            val wholeCat = wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.CAT)
            val wholeDog = wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.DOG)
            if (wholeCat < 0.42f || wholeCat < wholeDog * 2.0f) return detectedSpecies
            if (juryVerdict != null) {
                val catP = juryVerdict.probOf(SubjectVerificationJury.PetConcept.CAT) ?: 0f
                val dogP = juryVerdict.probOf(SubjectVerificationJury.PetConcept.DOG) ?: 0f
                if (dogP >= 0.65f && dogP >= catP * 4.0f) return detectedSpecies
                if (cropDog >= 0.78f && cropCat < 0.10f && dogP > catP) return detectedSpecies
            } else {
                if (cropDog >= 0.72f && cropCat < 0.15f) return detectedSpecies
            }
            return PetSpecies.CAT
        }

        // 2. CAT -> DOG when whole photo is unmistakably DOG
        if (detectedSpecies == PetSpecies.CAT && wholeGroup == AnimalTaxonomy.Group.DOG) {
            val wholeDog = wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.DOG)
            val wholeCat = wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.CAT)
            if (wholeDog < 0.50f || wholeDog < wholeCat * 2.5f) return detectedSpecies
            if (juryVerdict != null) {
                val catP = juryVerdict.probOf(SubjectVerificationJury.PetConcept.CAT) ?: 0f
                val dogP = juryVerdict.probOf(SubjectVerificationJury.PetConcept.DOG) ?: 0f
                if (catP >= 0.58f && catP >= dogP * 3.0f) return detectedSpecies
                if (cropCat >= 0.65f && cropDog < 0.12f && catP > dogP) return detectedSpecies
            } else {
                if (cropCat >= 0.60f && cropDog < 0.18f) return detectedSpecies
            }
            return PetSpecies.DOG
        }

        // 3. DOG/CAT -> RABBIT when whole photo is unmistakably RABBIT (COCO lacks a rabbit class)
        if ((detectedSpecies == PetSpecies.DOG || detectedSpecies == PetSpecies.CAT) &&
            wholeGroup == AnimalTaxonomy.Group.RABBIT
        ) {
            val wholeRabbit = wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.RABBIT)
            val wholeDom = max(wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.DOG), wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.CAT))
            if (wholeRabbit < 0.48f || wholeRabbit < wholeDom * 2.5f) return detectedSpecies
            val claimedCropMass = if (detectedSpecies == PetSpecies.DOG) cropDog else cropCat
            if (claimedCropMass >= 0.55f) return detectedSpecies
            if (juryVerdict != null) {
                val rabP = juryVerdict.probOf(SubjectVerificationJury.PetConcept.RABBIT) ?: 0f
                val claimedP = juryVerdict.probOf(SubjectVerificationJury.petConceptFor(detectedSpecies)) ?: 0f
                if (claimedP >= 0.55f && claimedP >= rabP * 2.5f) return detectedSpecies
                if (rabP < 0.15f) return detectedSpecies
            }
            return PetSpecies.RABBIT
        }

        // 4. DOG/CAT -> GUINEA_PIG when whole photo is unmistakably GUINEA_PIG (COCO lacks a guinea-pig class)
        if ((detectedSpecies == PetSpecies.DOG || detectedSpecies == PetSpecies.CAT) &&
            wholeGroup == AnimalTaxonomy.Group.RODENT &&
            wholePhotoAnalysis.dominantSubLabel == "Guinea Pig"
        ) {
            val wholeRodent = wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.RODENT)
            val wholeDom = max(wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.DOG), wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.CAT))
            if (wholeRodent < 0.48f || wholeRodent < wholeDom * 2.5f) return detectedSpecies
            val claimedCropMass = if (detectedSpecies == PetSpecies.DOG) cropDog else cropCat
            if (claimedCropMass >= 0.55f) return detectedSpecies
            if (juryVerdict != null) {
                val gpP = (juryVerdict.probOf(SubjectVerificationJury.PetConcept.GUINEA_PIG) ?: 0f) +
                    (juryVerdict.probOf(SubjectVerificationJury.PetConcept.SMALL_PET) ?: 0f)
                val claimedP = juryVerdict.probOf(SubjectVerificationJury.petConceptFor(detectedSpecies)) ?: 0f
                if (claimedP >= 0.55f && claimedP >= gpP * 2.5f) return detectedSpecies
                if (gpP < 0.18f) return detectedSpecies
            }
            return PetSpecies.GUINEA_PIG
        }

        // 5. RABBIT / GUINEA_PIG / SMALL_PET -> CAT/DOG when whole photo is unmistakably CAT or DOG
        //    (e.g. a fluffy Ragdoll/Persian cat or Pomeranian/Papillon dog cropped tightly onto its coat
        //    can spike Angora-rabbit / guinea-pig logits inside the crop while the full image is clearly a cat/dog).
        if (detectedSpecies in setOf(PetSpecies.RABBIT, PetSpecies.GUINEA_PIG, PetSpecies.SMALL_PET) &&
            (wholeGroup == AnimalTaxonomy.Group.CAT || wholeGroup == AnimalTaxonomy.Group.DOG)
        ) {
            val targetSpecies = if (wholeGroup == AnimalTaxonomy.Group.CAT) PetSpecies.CAT else PetSpecies.DOG
            val wholeTarget = wholePhotoAnalysis.massOf(wholeGroup)
            val wholeSmall = max(
                wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.RABBIT),
                wholePhotoAnalysis.massOf(AnimalTaxonomy.Group.RODENT)
            )
            if (wholeTarget < 0.55f || wholeTarget < wholeSmall * 3.0f) return detectedSpecies
            val cropSmall = max(
                cropAnalysis.massOf(AnimalTaxonomy.Group.RABBIT),
                cropAnalysis.massOf(AnimalTaxonomy.Group.RODENT)
            )
            if (cropSmall >= 0.65f) return detectedSpecies
            if (juryVerdict != null) {
                val targetP = juryVerdict.probOf(SubjectVerificationJury.petConceptFor(targetSpecies)) ?: 0f
                val smallP = (juryVerdict.probOf(SubjectVerificationJury.PetConcept.RABBIT) ?: 0f) +
                    (juryVerdict.probOf(SubjectVerificationJury.PetConcept.GUINEA_PIG) ?: 0f) +
                    (juryVerdict.probOf(SubjectVerificationJury.PetConcept.SMALL_PET) ?: 0f)
                if (smallP >= 0.55f && smallP >= targetP * 2.5f) return detectedSpecies
                if (targetP < 0.25f) return detectedSpecies
            }
            return targetSpecies
        }

        return detectedSpecies
    }

    private fun staleDisplayTagsForSpecies(species: PetSpecies, activeSpecies: Set<PetSpecies>): Set<String> =
        when (species) {
            PetSpecies.DOG -> setOf("dog")
            PetSpecies.CAT -> setOf("cat")
            PetSpecies.RABBIT -> setOf("rabbit")
            PetSpecies.GUINEA_PIG -> if (PetSpecies.SMALL_PET in activeSpecies) setOf("guinea pig") else setOf("guinea pig", "rodent")
            PetSpecies.SMALL_PET -> if (PetSpecies.GUINEA_PIG in activeSpecies) setOf("small pet", "hamster") else setOf("small pet", "hamster", "rodent")
            PetSpecies.BIRD -> setOf("pet bird", "bird", "parrot")
            PetSpecies.HORSE -> setOf("horse", "pony")
            PetSpecies.REPTILE -> setOf("reptile")
        }

    /**
     * Reconciles a photo's stored display labels after a pet species correction or merge:
     * removes stale species labels for any species in [removedSpecies] that no longer appears in
     * [activeSpecies], while preserving non-pet scene labels and ensuring every active pet species
     * (plus `"Pet"`) is present.
     */
    internal fun reconcilePhotoPetLabels(
        currentLabels: List<String>,
        activeSpecies: Set<PetSpecies>,
        removedSpecies: Set<PetSpecies>
    ): List<String> {
        val tagsToDrop = HashSet<String>()
        for (sp in removedSpecies) {
            if (sp !in activeSpecies) {
                tagsToDrop.addAll(staleDisplayTagsForSpecies(sp, activeSpecies))
            }
        }
        if (activeSpecies.isEmpty() && removedSpecies.isNotEmpty()) {
            tagsToDrop.add("pet")
            // Keep generic "bird" for purged outdoor wild birds while still stripping "pet bird" / "parrot"
            if (PetSpecies.BIRD in removedSpecies) {
                tagsToDrop.remove("bird")
            }
        }
        val kept = ArrayList<String>(currentLabels.size + activeSpecies.size + 1)
        val seen = HashSet<String>(currentLabels.size + activeSpecies.size + 1)
        var firstDroppedIdx = -1
        for (raw in currentLabels) {
            val trimmed = raw.trim()
            if (trimmed.isEmpty()) continue
            val lower = trimmed.lowercase(Locale.US)
            if (lower in tagsToDrop) {
                if (firstDroppedIdx < 0) firstDroppedIdx = kept.size
                continue
            }
            if (seen.add(lower)) {
                kept.add(trimmed)
            }
        }
        if (activeSpecies.isNotEmpty()) {
            val missingSpeciesLabels = activeSpecies
                .sortedBy { it.ordinal }
                .map { it.displayLabel }
                .filter { it.lowercase(Locale.US) !in seen }
            if (missingSpeciesLabels.isNotEmpty()) {
                val petIdx = kept.indexOfFirst { it.equals("Pet", ignoreCase = true) }
                val insertAt = when {
                    firstDroppedIdx in 0..kept.size -> firstDroppedIdx
                    petIdx >= 0 -> petIdx
                    else -> kept.size
                }
                kept.addAll(insertAt, missingSpeciesLabels)
                missingSpeciesLabels.forEach { seen.add(it.lowercase(Locale.US)) }
            }
            if ("pet" !in seen) {
                kept.add("Pet")
            }
        }
        return kept
    }

    /**
     * Multi-frame video pet track pooling: links unmatched same-species pet sightings across
     * `>= 2` distinct keyframes of a video clip (complete-linkage pairwise cosine >= `0.72` +
     * coat/marking agreement), pools their quality-weighted embedding, and matches against
     * established pet clusters with ambiguity, coat, and per-frame corroboration guards.
     */
    fun matchPooledVideoPetTracks(
        species: PetSpecies,
        observations: List<FaceClusteringEngine.VideoTrackObservation>,
        candidates: List<FaceClusteringEngine.ClusterCandidate>,
        alreadyUsedPersonIds: Set<String> = emptySet(),
        rejectedPairs: Set<String> = emptySet(),
        photoEpochMs: Long = 0L,
        albumId: String? = null,
        city: String? = null,
        latitude: Double? = null,
        longitude: Double? = null
    ): List<FaceClusteringEngine.PooledVideoTrackMatch> {
        if (observations.size < 2 || candidates.isEmpty()) return emptyList()
        val valid = observations.filter { isValidPetEmbeddingDim(it.embedding.size) }
            .sortedByDescending { it.qualityScore }
        if (valid.size < 2) return emptyList()

        val dim = valid.groupingBy { it.embedding.size }.eachCount().maxByOrNull { it.value }?.key ?: return emptyList()
        val sameDim = valid.filter { it.embedding.size == dim }
        if (sameDim.size < 2) return emptyList()

        val unitObs = Array(sameDim.size) { FaceClusteringEngine.l2Normalize(sameDim[it].embedding) }
        val consumed = BooleanArray(sameDim.size)
        val tracks = ArrayList<List<Int>>()
        val trackLinkFloor = when {
            isPetV2HybridEmbedding(dim) -> 0.44f
            isPetV2DogEmbedding(dim) -> 0.56f
            else -> 0.72f
        }
        for (i in sameDim.indices) {
            if (consumed[i]) continue
            val members = ArrayList<Int>(4)
            val usedFrames = HashSet<Int>(4)
            members.add(i)
            usedFrames.add(sameDim[i].frameIndex)
            for (j in (i + 1) until sameDim.size) {
                if (consumed[j] || sameDim[j].frameIndex in usedFrames) continue
                var allAgree = true
                for (m in members) {
                    val sim = FaceClusteringEngine.cosineSimilarity(unitObs[m], unitObs[j])
                    if (sim < trackLinkFloor || !passesCoatAndMarkingCompatibility(species, unitObs[m], unitObs[j], sim)) {
                        allAgree = false
                        break
                    }
                }
                if (allAgree) {
                    members.add(j)
                    usedFrames.add(sameDim[j].frameIndex)
                }
            }
            if (members.size >= 2) {
                for (m in members) consumed[m] = true
                tracks.add(members)
            }
        }
        if (tracks.isEmpty()) return emptyList()

        val sameSpeciesCands = candidates.filter { it.entityKind == species.entityKind }
        if (sameSpeciesCands.isEmpty()) return emptyList()
        val candById = sameSpeciesCands.associateBy { it.personId }
        val calibrations = FaceClusteringEngine.onDemandClusterCalibrations(sameSpeciesCands, rejectedPairs)
        val usedPids = HashSet<String>(alreadyUsedPersonIds)
        val results = ArrayList<FaceClusteringEngine.PooledVideoTrackMatch>(tracks.size)
        val memberFloor = (clusterThresholdFor(dim, species) - 0.14f)
            .coerceAtLeast(if (isPetV2Embedding(dim)) 0.28f else 0.54f)

        val rankedTracks = tracks.sortedWith(
            compareByDescending<List<Int>> { it.size }
                .thenByDescending { list -> list.maxOf { sameDim[it].qualityScore } }
        )
        for (track in rankedTracks) {
            val acc = FloatArray(dim)
            var bestRepIdx = track[0]
            var bestRepQ = -1f
            for (idx in track) {
                val o = sameDim[idx]
                val w = o.qualityScore.takeIf { it.isFinite() }?.coerceIn(0.25f, 1.0f) ?: 0.5f
                val u = unitObs[idx]
                for (d in 0 until dim) acc[d] += u[d] * w
                if (o.qualityScore > bestRepQ) {
                    bestRepQ = o.qualityScore
                    bestRepIdx = idx
                }
            }
            val pooled = FaceClusteringEngine.l2Normalize(acc)
            if (pooled.size != dim) continue
            val trackHeads = track.mapNotNull { sameDim[it].petHeadEmbedding }
                .filter { isValidPetHeadDim(it.size) }
            val pooledHead = if (trackHeads.isNotEmpty()) {
                val headDim = trackHeads[0].size
                FaceClusteringEngine.averageNormalizedEmbeddings(trackHeads.filter { it.size == headDim })
                    .takeIf { it.size == headDim }
            } else null

            val match = findBestMatchingPetCluster(
                species = species,
                embedding = pooled,
                candidates = sameSpeciesCands,
                forbiddenPersonIds = usedPids,
                context = FaceClusteringEngine.PhotoMatchContext(
                    photoEpochMs = photoEpochMs,
                    albumId = albumId,
                    city = city,
                    latitude = latitude,
                    longitude = longitude,
                    petHeadEmbedding = pooledHead
                ),
                requireAmbiguityMargin = true,
                calibrations = calibrations,
                rejectedPairs = rejectedPairs
            ) ?: continue

            val winner = candById[match.personId] ?: continue
            if (!winner.isNamed && winner.sampleCount < 2) continue

            var agreeingFrames = 0
            for (idx in track) {
                val u = unitObs[idx]
                val sim = if (winner.centroid.size == dim) {
                    petAwareCosineSimilarity(u, winner.centroid)
                } else -1f
                if (sim >= memberFloor && passesCoatAndMarkingCompatibility(species, u, winner.centroid, sim)) {
                    agreeingFrames++
                }
            }
            if (agreeingFrames < 2) continue

            usedPids.add(match.personId)
            val rep = sameDim[bestRepIdx]
            results.add(
                FaceClusteringEngine.PooledVideoTrackMatch(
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

    /**
     * Suppresses only tiny distant background animals (`area < 0.015f`) far behind foreground
     * humans (`sceneMaxDepth - aiDepth >= 0.35f`) with low saliency (`<= 0.15f`).
     */
    internal fun classifyPetSalience(
        box: PersonMemoryEngine.FaceBox,
        aiDepth: Float,
        aiSaliency: Float,
        sceneMaxDepth: Float,
        humanFaceBoxes: List<PersonMemoryEngine.FaceBox>,
        hasStrongDomesticSpeciesConfirm: Boolean
    ): Boolean {
        if (hasStrongDomesticSpeciesConfirm && box.area >= 0.030f) return true
        if (humanFaceBoxes.isEmpty()) return true
        val tinyDistantBackground = box.area < 0.015f &&
            aiDepth in 0f..1f &&
            sceneMaxDepth in 0f..1f &&
            (sceneMaxDepth - aiDepth) >= 0.35f &&
            aiSaliency in 0f..0.15f
        return !tinyDistantBackground
    }
}
