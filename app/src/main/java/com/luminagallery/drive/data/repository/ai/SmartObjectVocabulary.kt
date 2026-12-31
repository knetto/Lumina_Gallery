package com.luminagallery.drive.data.repository.ai

import java.util.Locale

/**
 * Unified object/scene vocabulary combining:
 *  - ML Kit Image Labeling (high-level scenes: Beach, Sunset, Wedding, Mountain, Food, Architecture)
 *  - EfficientNet-Lite2 ImageNet-1000 (specific animals & objects: Parrot/Macaw/Cockatoo/African Grey,
 *    120 dog breeds, cats, owls, flamingos, pizza, espresso, cars, guitars, laptops, sunglasses…)
 *  - Bilingual English + Dutch search synonym expansion (`parrot` / `papegaai`, `dog` / `hond`, etc.)
 *  - Strict non-human face-crop veto so parrots, pets, statues, plush toys, and pareidolia textures
 *    NEVER appear in the People section while remaining fully searchable as objects/animals!
 */
object SmartObjectVocabulary {

    /** High-level human-friendly categories surfaced with curated icons in Search & Details. */
    enum class ObjectCategory(val displayName: String, val key: String) {
        PETS("Pets & Animals", "pets"),
        FOOD("Food & Drink", "food"),
        BEACH("Beach & Water", "beach"),
        NATURE("Nature", "nature"),
        VEHICLES("Vehicles", "vehicles"),
        ARCHITECTURE("City & Buildings", "architecture"),
        FLOWERS("Flowers & Plants", "flowers"),
        SKY("Sky & Sunset", "sky"),
        SPORTS("Sports", "sports"),
        MUSIC("Music", "music"),
        TRAVEL("Travel", "travel"),
        CELEBRATION("Celebration", "celebration"),
        DOCUMENTS("Documents", "documents"),
        TECH("Tech", "tech")
    }

    data class MergedObjectResult(
        val displayLabels: List<String>,
        val searchTokens: String
    )

    private val NOISY_GENERIC_LABELS: Set<String> = setOf(
        "fun", "event", "leisure", "cool", "good", "snapshot", "photography", "photo",
        "flesh", "skin", "eyelash", "eyebrow", "forehead", "jaw", "chin", "cheek", "neck",
        "thumb", "nail", "finger", "wrist", "elbow", "shoulder", "arm", "leg", "hand", "mouth",
        "nose", "lip", "hair", "head", "ear", "eye", "face", "person", "human", "people",
        "smile", "gesture", "interaction", "happy", "happiness", "youth", "adult", "man", "woman",
        "tints and shades", "electric blue", "magenta", "pattern", "rectangle", "circle", "line",
        "font", "material property", "wood", "plastic", "metal", "paper product", "flooring",
        "wall", "ceiling", "room", "interior design", "space", "world", "art", "design",
        "monochrome", "black and white", "screenshot", "product", "brand", "advertising",
        "fashion", "style", "clothing", "outerwear", "sleeve", "collar", "jeans", "shirt",
        "t-shirt", "jersey", "textile", "fabric", "activewear", "footwear", "eyewear",
        "web site", "website", "envelope", "menu", "packet", "carton", "plastic bag", "wool",
        "velvet", "shower curtain", "window shade", "window screen", "screen", "monitor"
    )

    /** Keywords that definitively identify a non-human crop (animals, birds, toys, statues, art, objects). */
    private val NON_HUMAN_VETO_KEYWORDS: List<String> = listOf(
        // Birds & Parrots
        "parrot", "macaw", "cockatoo", "lorikeet", "african grey", "parakeet", "budgie",
        "bird", "beak", "feather", "owl", "eagle", "hawk", "falcon", "toucan", "flamingo",
        "peacock", "penguin", "swan", "duck", "goose", "hen", "rooster", "cock", "pigeon",
        "seagull", "pelican", "ostrich", "robin", "jay", "magpie", "vulture", "heron", "stork",
        "hummingbird", "albatross", "chickadee", "finch", "crane", "quail", "partridge",
        // Pets & Mammals
        "dog", "puppy", "retriever", "terrier", "spaniel", "poodle", "bulldog", "beagle",
        "chihuahua", "husky", "corgi", "shepherd", "collie", "hound", "pug", "boxer",
        "rottweiler", "dachshund", "dalmatian", "pomeranian", "malamute", "samoyed", "mastiff",
        "doberman", "schnauzer", "shih-tzu", "maltese", "whippet", "basenji", "chow", "dingo",
        "cat", "kitten", "tabby", "persian cat", "siamese cat", "egyptian cat", "feline", "canine",
        "pet", "animal", "wildlife", "mammal", "carnivore", "snout", "whiskers", "fur", "paw",
        "lion", "tiger", "leopard", "cheetah", "jaguar", "cougar", "lynx", "wolf", "fox",
        "bear", "panda", "koala", "kangaroo", "elephant", "zebra", "giraffe", "hippo", "rhino",
        "horse", "pony", "donkey", "cow", "ox", "bison", "sheep", "ram", "goat", "pig", "hog",
        "deer", "elk", "moose", "monkey", "ape", "gorilla", "chimpanzee", "orangutan", "baboon",
        "macaque", "gibbon", "lemur", "titi", "capuchin", "marmoset", "guenon", "patas", "langur",
        "colobus", "proboscis", "siamang", "indri", "madagascar cat", "howler", "primate",
        "squirrel", "rabbit", "hare", "hamster", "guinea pig",
        "mouse", "rat", "hedgehog", "otter", "ferret", "weasel", "badger", "skunk", "raccoon",
        "sloth", "bat", "camel", "llama",
        // Reptiles, Fish, Insects
        "reptile", "amphibian", "turtle", "tortoise", "frog", "toad", "lizard", "iguana",
        "chameleon", "gecko", "crocodile", "alligator", "snake", "cobra", "viper", "python",
        "fish", "shark", "whale", "dolphin", "seal", "sea lion", "goldfish", "jellyfish",
        "starfish", "crab", "lobster", "octopus", "insect", "butterfly", "moth", "bee", "wasp",
        "ant", "beetle", "ladybug", "dragonfly", "spider", "scorpion", "snail", "slug",
        // Toys, 3D Prints, Figurines, Statues, Cartoons, Masks & Inanimate Pareidolia Objects
        "teddy", "plush", "plushie", "stuffed", "toy", "action figure", "doll", "puppet", "marionette",
        "figurine", "statuette", "bobblehead", "miniature", "statue", "sculpture", "bust", "monument",
        "totem", "mannequin", "mask", "gasmask", "ski mask", "oxygen mask", "helmet", "armor",
        "breastplate", "cuirass", "pickelhaube", "comic", "comics", "cartoon", "anime", "manga",
        "fictional character", "animation", "illustration", "drawing", "painting", "sketch", "graffiti",
        "poster", "jack-o'-lantern", "piggy bank", "3d", "3d modeling", "3d print", "printer", "plastic",
        "vinyl", "resin", "ceramic", "porcelain", "pottery", "clay", "plaster", "bronze", "marble",
        "carving", "artifact", "ornament", "collectible", "souvenir", "robot", "lego",
        "visual arts", "craft", "origami", "vase", "teapot", "coffee mug", "pitcher", "goblet",
        "grille", "manhole cover", "pedestal", "stupa", "megalith", "obelisk", "lampshade",
        "table lamp", "book jacket", "book cover", "magazine", "newspaper", "brochure", "flyer",
        "jigsaw puzzle", "tableware", "kitchenware", "appliance",
        "computer graphics", "billboard", "signage", "street sign", "traffic sign", "neon sign",
        "marquee", "advertising", "scoreboard"
    )

    /**
     * Unmistakable figurine / toy / doll / collectible / statue labels that identify shelf
     * collectibles (e.g. Funko Pops, anime figures, statues, robots) rather than living people.
     */
    private val FIGURINE_OR_TOY_SCENE_KEYWORDS: List<String> = listOf(
        "action figure", "figurine", "statuette", "statue", "sculpture", "bust", "monument",
        "totem", "mannequin", "bobblehead", "collectible", "miniature", "doll", "puppet",
        "marionette", "toy", "stuffed toy", "plush", "plushie", "teddy", "robot", "lego",
        "3d print", "3d modeling", "anime", "fictional character", "cartoon", "vinyl", "resin"
    )

    /**
     * General inanimate ML Kit scene/material labels that NEVER describe a real human portrait on
     * their own (safe when human cues are also present, veto when zero human cues exist on crop).
     */
    private val INANIMATE_NO_HUMAN_MLKIT_LABELS: Set<String> = setOf(
        "product", "object", "material property", "metal", "wood", "stone", "rock", "paper",
        "paper product", "art", "gadget", "machine", "tool", "hardware", "furniture", "vehicle",
        "car", "wheel", "tire", "building", "architecture", "tower", "spire", "castle", "plant",
        "flower", "food", "drinkware", "mug", "cup", "bottle", "container", "display device",
        "television", "computer monitor", "screenshot", "font", "text", "sign", "symbol", "logo",
        "electronic device", "electronics", "clock", "candle", "balloon", "pot", "bowl", "plate",
        "shoe", "footwear", "bag", "luggage", "darkness", "light", "lighting", "lamp", "lantern",
        "flame", "fire", "neon", "laser", "brick", "building blocks", "black", "red", "shadow",
        "night", "stage", "spotlight", "silhouette", "toy", "sculpture", "statue", "billboard",
        "signage", "advertising", "street sign", "traffic sign", "neon sign", "marquee",
        "utility pole", "pole", "tree", "branch", "sky", "cloud", "wire", "facade", "window",
        "book cover", "magazine", "newspaper", "brochure", "flyer"
    )

    private val NON_HAIR_FACIAL_ANATOMY_LABELS: Set<String> = setOf(
        "person", "people", "human", "face", "selfie", "portrait",
        "man", "woman", "boy", "girl", "dude", "adult", "youth", "child", "baby", "infant",
        "newborn", "toddler", "skin", "flesh", "smile", "laugh", "mouth", "lip", "nose", "eye",
        "eyebrow", "eyelash", "forehead", "cheek", "chin", "jaw", "beard", "mustache", "moustache",
        "eyewear", "glasses", "sunglasses"
    )

    private val HAIR_ONLY_LABELS: Set<String> = setOf("hair", "hairstyle", "wig", "long hair", "bangs")

    /**
     * Returns `true` when ML Kit labeled a candidate crop with hair/wig cues (`>= 0.55`) but saw
     * ZERO facial anatomy (no skin, face, eyes, mouth, smile, forehead, glasses, or person) —
     * catching back-of-head cosplay wigs and hair-only cover crops.
     */
    internal fun isHairOnlyWithoutFaceAnatomy(cropMlKitLabels: List<Pair<String, Float>>): Boolean {
        if (cropMlKitLabels.isEmpty()) return false
        var hasHair = false
        for ((raw, score) in cropMlKitLabels) {
            val lower = raw.trim().lowercase(Locale.US)
            if (lower in NON_HAIR_FACIAL_ANATOMY_LABELS && score >= 0.42f) return false
            if (lower in HAIR_ONLY_LABELS && score >= 0.55f) hasHair = true
        }
        return hasHair
    }

    /**
     * Returns `true` when ML Kit explicitly detects real facial features (eyes, mouth, smile,
     * nose, face, portrait, beard, eyewear, etc.) rather than generic `"Person"` or neck `"Skin"`.
     */
    internal fun hasStrictFacialFeatureLabel(
        cropMlKitLabels: List<Pair<String, Float>>,
        minConfidence: Float = 0.42f
    ): Boolean = cropMlKitLabels.any { (raw, score) ->
        score >= minConfidence && raw.trim().lowercase(Locale.US) in STRICT_FACIAL_FEATURE_LABELS
    }

    /**
     * Returns `true` when ML Kit sees hair/wig (`>= 0.55`) with ZERO explicit facial features
     * (catches back-of-head crops where ML Kit also emits `"Person"` or neck `"Skin"`).
     */
    internal fun isHairWithoutStrictFacialFeatures(cropMlKitLabels: List<Pair<String, Float>>): Boolean {
        if (cropMlKitLabels.isEmpty()) return false
        var hasHair = false
        for ((raw, score) in cropMlKitLabels) {
            val lower = raw.trim().lowercase(Locale.US)
            if (lower in STRICT_FACIAL_FEATURE_LABELS && score >= 0.42f) return false
            if (lower in HAIR_ONLY_LABELS && score >= 0.55f) hasHair = true
        }
        return hasHair
    }

    private val NON_FACE_BODY_PART_LABELS: Set<String> = setOf(
        "hand", "finger", "thumb", "wrist", "nail", "fingernail", "arm", "elbow", "shoulder",
        "foot", "toe", "ankle", "leg", "knee", "thigh", "shoe", "footwear",
        "bracelet", "bangle", "wristwatch", "watch", "ring", "jewelry", "jewellery", "glove"
    )

    private val STRICT_FACIAL_FEATURE_LABELS: Set<String> = setOf(
        "face", "selfie", "portrait", "smile", "laugh", "mouth", "lip", "nose", "eye",
        "eyebrow", "eyelash", "forehead", "cheek", "chin", "jaw", "beard", "mustache", "moustache",
        "eyewear", "glasses", "sunglasses"
    )

    /**
     * Returns `true` when ML Kit labeled a candidate crop as a non-face body part (hand, wrist,
     * fingers, bracelets, arm, knee, foot) with ZERO facial-feature labels — preventing hands and
     * limbs inside a YOLO person box from being misclassified as faces!
     */
    internal fun isBodyPartOnlyWithoutFaceAnatomy(cropMlKitLabels: List<Pair<String, Float>>): Boolean {
        if (cropMlKitLabels.isEmpty()) return false
        var hasBodyPart = false
        for ((raw, score) in cropMlKitLabels) {
            val lower = raw.trim().lowercase(Locale.US)
            if (lower in STRICT_FACIAL_FEATURE_LABELS && score >= 0.40f) return false
            if (lower in NON_FACE_BODY_PART_LABELS && score >= 0.52f) hasBodyPart = true
        }
        return hasBodyPart
    }

    /** Strong positive cues confirming a crop contains a real human face/portrait. */
    private val HUMAN_FACE_CONFIRM_KEYWORDS: Set<String> = setOf(
        "person", "human", "face", "smile", "hair", "forehead", "cheek", "chin", "eyebrow",
        "eyelash", "jaw", "beard", "mustache", "moustache", "lip", "mouth", "nose", "skin", "flesh",
        "portrait", "selfie", "man", "woman", "boy", "girl", "dude", "child", "baby", "adult", "youth",
        "people", "eyewear", "glasses", "sunglasses", "sunglass", "wig", "neck", "collar",
        "hairstyle", "head", "ear", "eye", "laugh", "lipstick", "suit", "bow tie", "windsor tie",
        "sombrero", "cowboy hat", "sunhat", "beanie", "bonnet", "groom", "bride"
    )

    /**
     * Human-specific anatomy & identity cues (excluding animal-shared parts like "ear", "eye",
     * "nose", "mouth") used to prevent ML Kit's noisy generic "Dog"/"Cat"/"Helmet"/"Goggles" tags
     * from falsely vetoing real human faces with hair, beards, glasses, or fur-lined hoods.
     */
    private val STRONG_HUMAN_ANATOMY_OR_IDENTITY_LABELS: Set<String> = setOf(
        "person", "people", "human", "face", "selfie", "portrait",
        "man", "woman", "boy", "girl", "dude", "adult", "youth", "child", "baby", "infant", "newborn", "toddler",
        "skin", "flesh", "smile", "laugh", "hair", "hairstyle", "beard", "mustache", "moustache",
        "forehead", "cheek", "chin", "jaw", "eyebrow", "eyelash", "eyewear", "glasses", "sunglasses"
    )

    /**
     * Generic ML Kit ImageLabeler (`VisionIca`) tags that routinely misfire (45–87%) on tight
     * human face crops (hair/curls/glasses/beards/bald heads). Still veto crops that lack strong
     * human evidence, or when fine-grained EfficientNet-Lite2 corroborates animal probability.
     */
    private val MLKIT_NOISY_ON_HUMAN_FACE_LABELS: Set<String> = setOf(
        "dog", "cat", "pet", "mammal", "animal", "horse", "bird",
        "fur", "whiskers", "carnivore", "wildlife", "helmet", "goggles"
    )

    // These labels describe the contents of the candidate crop. A face-shaped drawing can
    // score highly on a face detector and can even be labeled "Eye", "Mouth" or "Smile".
    private val PRINT_OR_CONFECTION_LABELS = setOf(
        "flag", "flagpole", "banner", "poster", "sign", "street sign", "traffic sign", "neon sign",
        "signage", "billboard", "advertising", "marquee", "scoreboard", "text", "font", "logo",
        "newspaper", "book jacket", "food", "cake", "icing", "cookie", "chocolate",
        "chocolate sauce", "candy", "confectionery", "dessert", "toy", "stuffed toy", "cartoon"
    )
    private val BILLBOARD_OR_SIGN_SCENE_LABELS = setOf(
        "billboard", "signage", "sign", "street sign", "traffic sign", "neon sign",
        "advertising", "marquee", "banner", "poster", "scoreboard", "font", "text", "logo"
    )
    private val PORTRAIT_SUBJECT_LABELS = setOf(
        "person", "people", "human", "selfie", "portrait", "man", "woman", "adult",
        "baby", "infant", "newborn", "toddler", "child", "boy", "girl"
    )

    /** Living-person cues that exclude generic facial-part / "portrait" labels frequently fired on drawings. */
    internal val LIVING_HUMAN_SUBJECT_LABELS: Set<String> = setOf(
        "person", "people", "human", "selfie", "man", "woman", "adult", "dude",
        "baby", "infant", "newborn", "toddler", "child", "boy", "girl",
        "skin", "flesh", "beard", "mustache", "moustache"
    )

    internal fun mayContainPrintedFaces(labels: List<Pair<String, Float>>) = labels.any { (label, score) ->
        score >= 0.48f && label.lowercase(Locale.US) in PRINT_SURFACE_SCENE_LABELS
    }

    private val PRINT_SURFACE_SCENE_LABELS = setOf(
        "bus", "truck", "vehicle", "television", "screen", "computer", "laptop", "book", "magazine", "advertising",
        "bottle", "wine bottle", "beer", "liquor", "drink", "drinkware", "beverage", "alcohol", "bar", "cup", "mug",
        "phone", "smartphone", "mobile phone"
    )

    private val EXPLICIT_POSTER_OR_PRINT_MEDIA_SCENE_LABELS = setOf(
        "poster", "advertising", "billboard", "magazine", "book",
        "comics", "comic", "comic book", "painting", "portrait painting",
        "drawing", "illustration", "cartoon", "artwork", "visual arts"
    )

    internal fun hasExplicitPosterOrPrintMediaSceneCue(labels: List<Pair<String, Float>>): Boolean =
        labels.any { (label, score) ->
            score >= 0.50f && label.trim().lowercase(Locale.US) in EXPLICIT_POSTER_OR_PRINT_MEDIA_SCENE_LABELS
        }

    internal fun maxExplicitPosterOrPrintSceneLabelScore(labels: List<Pair<String, Float>>): Float =
        labels.asSequence()
            .filter { (label, _) -> label.trim().lowercase(Locale.US) in EXPLICIT_POSTER_OR_PRINT_MEDIA_SCENE_LABELS }
            .maxOfOrNull { (_, score) -> score } ?: 0f

    internal fun hasLocalizedToyEvidence(labels: List<Pair<String, Float>>): Boolean {
        val toy = labels.filter { matchesAnyKeyword(it.first.lowercase(Locale.US), FIGURINE_OR_TOY_SCENE_KEYWORDS) }
            .maxOfOrNull { it.second } ?: return false
        val living = labels.filter { it.first.lowercase(Locale.US) in LIVING_HUMAN_SUBJECT_LABELS }
            .maxOfOrNull { it.second } ?: 0f
        return (toy >= 0.60f && toy > living) || (toy >= 0.52f && living < 0.45f)
    }

    /** Style/portrait labels that routinely fire on real living human cosplayers or dramatic sunset portraits. */
    private val COSPLAY_PRONE_ART_LABELS: Set<String> = setOf(
        "anime", "manga", "fictional character", "cartoon", "animation", "animated cartoon",
        "painting", "portrait painting", "visual arts", "artwork", "illustration", "modern art",
        "watercolor", "oil paint"
    )

    /** Human winter clothing labels containing the token "fur" that must never be vetoed as animal fur. */
    private val HUMAN_FUR_CLOTHING_EXEMPTIONS: Set<String> = setOf(
        "bearskin", "fur coat", "fur clothing", "faux fur", "fake fur", "fur trim", "fur hood"
    )

    /** Explicit non-photographic art, drawing, illustration, stencil, graffiti, and cartoon labels. */
    private val ARTWORK_OR_DRAWING_LABELS: List<String> = listOf(
        "drawing", "illustration", "sketch", "line art", "cartoon", "anime", "manga",
        "comic", "comics", "comic book", "animation", "animated cartoon", "fictional character",
        "painting", "watercolor", "acrylic paint", "oil paint", "portrait painting",
        "graffiti", "mural", "street art", "stencil", "clip art", "printmaking", "calligraphy",
        "charcoal", "crayon", "coloring book", "doodle", "visual arts", "modern art", "artwork",
        "graphic design", "vector graphics", "sticker", "decal", "tattoo", "tapestry",
        "embroidery", "stained glass", "mosaic", "paper craft"
    )

    /** Print / paper / graphic media surfaces (excludes "wall" which appears behind normal indoor people). */
    private val ART_MEDIA_SURFACE_LABELS: Set<String> = setOf(
        "paper", "paper product", "poster", "font", "text", "symbol", "logo",
        "sign", "ink", "pencil", "frame", "picture frame"
    )

    private val ART_SUPPORTING_SURFACE_LABELS: Set<String> = ART_MEDIA_SURFACE_LABELS + setOf(
        "monochrome", "black and white"
    )

    private val ART_IMAGENET_LABELS: Set<String> = setOf(
        "comic book", "book jacket", "jigsaw puzzle", "crossword puzzle", "menu",
        "street sign", "envelope", "web site"
    )

    private fun isHumanClothingOrAccessoryImageNet(lower: String): Boolean =
        lower in HUMAN_FACE_CONFIRM_KEYWORDS ||
            lower.contains("sunglass") ||
            lower.contains("lipstick") ||
            lower.contains("wig") ||
            lower.contains("kimono") ||
            lower.contains("groom") ||
            lower.contains("bride") ||
            lower.contains("bow tie") ||
            lower.contains("windsor tie") ||
            lower.contains("neck brace") ||
            lower.contains("abaya") ||
            lower.contains("cloak") ||
            lower.contains("jersey") ||
            lower.contains("sweatshirt") ||
            lower.contains("cardigan")

    private val CONFECTION_OR_FOOD_LABELS = setOf(
        "food", "cake", "icing", "cookie", "chocolate",
        "chocolate sauce", "candy", "confectionery", "dessert"
    )

    internal fun isPrintedObjectOrConfectionCrop(
        cropMlKitLabels: List<Pair<String, Float>>,
        cropImageNetLabels: List<Pair<String, Float>>,
        wholePhotoMlKitLabels: List<Pair<String, Float>> = emptyList(),
        neuralFaceConfidence: Float = 0f,
        yoloPersonScore: Float = -1f
    ): Boolean {
        val yoloConfirmedLivingHuman = yoloPersonScore >= 0.58f && neuralFaceConfidence >= 0.72f
        var objectMl = 0f
        var nonFoodObjectMl = 0f
        var cropLivingHuman = 0f
        for ((label, score) in cropMlKitLabels) {
            val lower = label.trim().lowercase(Locale.US)
            if (lower in PORTRAIT_SUBJECT_LABELS && score >= 0.55f) return false
            if (lower in LIVING_HUMAN_SUBJECT_LABELS && score > cropLivingHuman) cropLivingHuman = score
            if (lower in PRINT_OR_CONFECTION_LABELS) {
                objectMl = maxOf(objectMl, score)
                if (lower !in CONFECTION_OR_FOOD_LABELS) {
                    nonFoodObjectMl = maxOf(nonFoodObjectMl, score)
                }
            }
        }
        var objectImageNet = 0f
        var nonFoodObjectImageNet = 0f
        for ((label, score) in cropImageNetLabels) {
            val lower = label.trim().lowercase(Locale.US)
            if (lower in PRINT_OR_CONFECTION_LABELS) {
                objectImageNet = maxOf(objectImageNet, score)
                if (lower !in CONFECTION_OR_FOOD_LABELS) {
                    nonFoodObjectImageNet = maxOf(nonFoodObjectImageNet, score)
                }
            }
        }
        // Real person eating birthday cake/chocolate/cookies (YOLO-confirmed living body + high neural
        // face, or living-human crop label like Person/Baby/Child/Face/Skin — NOT generic "Smile" or
        // "Eye" which smiley-face cookies & drawings trigger!): never veto on food labels alone!
        val confirmedHumanEating = yoloConfirmedLivingHuman || cropLivingHuman >= 0.52f
        val effObjectMl = if (confirmedHumanEating) nonFoodObjectMl else objectMl
        val effObjectImageNet = if (confirmedHumanEating) nonFoodObjectImageNet else objectImageNet
        if (effObjectMl >= 0.72f || effObjectImageNet >= 0.65f || (effObjectMl >= 0.48f && effObjectImageNet >= 0.25f)) {
            return true
        }
        // Whole-photo billboard / street-sign / typography scene with zero humans in the scene
        // and no living-human anatomy on the crop (stops letters like "FAIR PLAY" becoming faces!)
        if (wholePhotoMlKitLabels.isNotEmpty() && cropLivingHuman < 0.52f && !yoloConfirmedLivingHuman) {
            var wholeSign = 0f
            var wholeHuman = 0f
            for ((label, score) in wholePhotoMlKitLabels) {
                val lower = label.trim().lowercase(Locale.US)
                if (lower in BILLBOARD_OR_SIGN_SCENE_LABELS && score > wholeSign) wholeSign = score
                if (lower in LIVING_HUMAN_SUBJECT_LABELS && score > wholeHuman) wholeHuman = score
            }
            if (wholeSign >= 0.62f && wholeHuman < 0.45f) return true
        }
        return false
    }

    /**
     * Strictly vetoes drawn, sketched, painted, stenciled, stenciled-graffiti, comic, cartoon,
     * anime, or illustrated faces — EVEN WHEN BlazeFace scores high or ML Kit labels generic
     * facial geometry (`Face`, `Eye`, `Mouth`, `Hair`, `Portrait`) on the drawing.
     */
    internal fun isArtworkOrDrawingCrop(
        cropMlKitLabels: List<Pair<String, Float>>,
        cropImageNetLabels: List<Pair<String, Float>>,
        wholePhotoMlKitLabels: List<Pair<String, Float>> = emptyList(),
        neuralFaceConfidence: Float = 0f,
        yoloPersonScore: Float = -1f
    ): Boolean {
        val yoloConfirmedLivingHuman = yoloPersonScore >= 0.58f && neuralFaceConfidence >= 0.72f
        var strongLivingHuman = 0f
        var anyHumanCue = 0f
        var explicitArtMl = 0f
        var explicitArtCount = 0
        var genericArtMl = 0f
        var mediaSurfaceMl = 0f

        for ((raw, score) in cropMlKitLabels) {
            val lower = raw.trim().lowercase(Locale.US)
            if (lower in LIVING_HUMAN_SUBJECT_LABELS && score > strongLivingHuman) {
                strongLivingHuman = score
            }
            if (lower in HUMAN_FACE_CONFIRM_KEYWORDS && score > anyHumanCue) {
                anyHumanCue = score
            }
            if (lower == "art" && score > genericArtMl) {
                genericArtMl = score
            }
            if (lower in ART_MEDIA_SURFACE_LABELS && score > mediaSurfaceMl) {
                mediaSurfaceMl = score
            }
            // Real living cosplayers (confirmed standing human body by YOLO >= 0.58 + strong neural face >= 0.72)
            // routinely receive "Anime" / "Fictional character" / "Cartoon" tags on bright wigs — let the soft
            // cosplay branch handle those instead of hard-vetoing a real person! Shelf figurines have YOLO <= 0.44.
            val isCosplayStyleOnly = yoloConfirmedLivingHuman && lower in COSPLAY_PRONE_ART_LABELS
            if (!isCosplayStyleOnly && matchesAnyKeyword(lower, ARTWORK_OR_DRAWING_LABELS)) {
                if (score > explicitArtMl) explicitArtMl = score
                if (score >= 0.45f) explicitArtCount++
            }
        }

        var artImageNet = 0f
        var hasHumanClothingImageNet = false
        for ((raw, score) in cropImageNetLabels) {
            val lower = raw.trim().lowercase(Locale.US)
            if (lower in ART_IMAGENET_LABELS && score > artImageNet) {
                artImageNet = score
            }
            if (score >= 0.18f && isHumanClothingOrAccessoryImageNet(lower)) {
                hasHumanClothingImageNet = true
            }
        }

        // 1. Direct strong drawing / illustration / sketch / graffiti / painting / cartoon label on crop
        if (explicitArtMl >= 0.60f && !(strongLivingHuman >= 0.72f && strongLivingHuman > explicitArtMl + 0.10f)) {
            return true
        }
        // 2. Moderate explicit artwork label corroborated by a second art label, generic "Art", or absent living human
        if (explicitArtMl >= 0.45f && (
                explicitArtCount >= 2 ||
                    (strongLivingHuman < 0.62f && !hasHumanClothingImageNet && (anyHumanCue < 0.62f || genericArtMl >= 0.55f)) ||
                    (genericArtMl >= 0.55f && strongLivingHuman < 0.72f)
                )
        ) {
            return true
        }
        // 3. Generic "Art" alone is noisy on warm/sunset/indoor portraits — only veto when there
        //    are ZERO human cues, no clothing, AND BlazeFace didn't strongly confirm a real face.
        if (genericArtMl >= 0.72f && anyHumanCue < 0.48f && !hasHumanClothingImageNet && neuralFaceConfidence < 0.78f) {
            return true
        }
        // 4. Generic "Art" paired with paper/poster/ink/font/text/sign media surface without any human cues
        if (genericArtMl >= 0.50f && mediaSurfaceMl >= 0.55f && anyHumanCue < 0.48f && !hasHumanClothingImageNet) {
            return true
        }
        // 5. High-confidence ImageNet comic/book-jacket/illustration crop without living human
        if (artImageNet >= 0.45f && strongLivingHuman < 0.62f && anyHumanCue < 0.65f) {
            return true
        }
        // 6. Whole-photo EXPLICIT artwork/drawing scene where the crop itself lacks human evidence
        if (wholePhotoMlKitLabels.isNotEmpty() && strongLivingHuman < 0.62f && anyHumanCue < 0.55f && !hasHumanClothingImageNet) {
            var wholeExplicitArt = 0f
            var wholeLivingHuman = 0f
            for ((raw, score) in wholePhotoMlKitLabels) {
                val lower = raw.trim().lowercase(Locale.US)
                if (lower in LIVING_HUMAN_SUBJECT_LABELS && score > wholeLivingHuman) wholeLivingHuman = score
                if (matchesAnyKeyword(lower, ARTWORK_OR_DRAWING_LABELS) && score > wholeExplicitArt) {
                    wholeExplicitArt = score
                }
            }
            if (wholeExplicitArt >= 0.65f && wholeLivingHuman < 0.52f) return true
        }
        return false
    }

    internal fun hasStrongLivingHumanCropCue(cropMlKitLabels: List<Pair<String, Float>>): Boolean =
        cropMlKitLabels.any { (raw, score) ->
            score >= 0.58f && raw.trim().lowercase(Locale.US) in LIVING_HUMAN_SUBJECT_LABELS
        }

    internal fun hasArtworkOrMonochromeCropCue(
        cropMlKitLabels: List<Pair<String, Float>>,
        wholePhotoMlKitLabels: List<Pair<String, Float>> = emptyList()
    ): Boolean {
        val cropHit = cropMlKitLabels.any { (raw, score) ->
            val lower = raw.trim().lowercase(Locale.US)
            score >= 0.48f && (
                lower == "art" ||
                    lower in ART_SUPPORTING_SURFACE_LABELS ||
                    matchesAnyKeyword(lower, ARTWORK_OR_DRAWING_LABELS)
                )
        }
        if (cropHit) return true
        return wholePhotoMlKitLabels.any { (raw, score) ->
            val lower = raw.trim().lowercase(Locale.US)
            score >= 0.62f && matchesAnyKeyword(lower, ARTWORK_OR_DRAWING_LABELS)
        }
    }

    internal fun hasFigurineOrToyCue(
        cropMlKitLabels: List<Pair<String, Float>>,
        wholePhotoMlKitLabels: List<Pair<String, Float>> = emptyList()
    ): Boolean {
        val cropHit = cropMlKitLabels.any { (raw, score) ->
            score >= 0.44f && matchesAnyKeyword(raw.trim().lowercase(Locale.US), FIGURINE_OR_TOY_SCENE_KEYWORDS)
        }
        if (cropHit) return true
        val wholeHit = wholePhotoMlKitLabels.any { (raw, score) ->
            score >= 0.55f && matchesAnyKeyword(raw.trim().lowercase(Locale.US), FIGURINE_OR_TOY_SCENE_KEYWORDS)
        }
        if (!wholeHit) return false
        val wholeLivingHuman = wholePhotoMlKitLabels.any { (raw, score) ->
            score >= 0.55f && raw.trim().lowercase(Locale.US) in LIVING_HUMAN_SUBJECT_LABELS
        }
        return !wholeLivingHuman
    }

    /**
     * Background / cosplay / stylistic keywords that frequently bleed into a real human's face crop
     * when posing in front of printed banners/posters or wearing anime cosplay. Still veto weak or
     * zero-human-cue crops, but NEVER override a face strongly confirmed as human by ML Kit!
     *
     * Note: explicit figurine/toy/doll/plastic labels are intentionally NOT soft here so Funko Pops,
     * anime statues, and shelf collectibles are strictly vetoed even when BlazeFace sees 4 landmarks!
     */
    private val SOFT_BACKGROUND_OR_COSPLAY_VETO_KEYWORDS: Set<String> = setOf(
        "poster", "book jacket", "comic", "comics", "comic book", "cartoon", "animated cartoon",
        "anime", "manga", "fictional character", "animation", "illustration", "drawing", "painting",
        "portrait painting", "artwork", "modern art", "watercolor", "oil paint", "sketch",
        "graffiti", "visual arts", "craft", "balloon", "tableware",
        "kitchenware", "lampshade", "table lamp", "pot", "vase", "coffee mug"
    )
    private val SOFT_BACKGROUND_OR_COSPLAY_VETO_LIST: List<String> =
        SOFT_BACKGROUND_OR_COSPLAY_VETO_KEYWORDS.toList()
    private val MLKIT_NOISY_ON_HUMAN_FACE_LIST: List<String> =
        MLKIT_NOISY_ON_HUMAN_FACE_LABELS.toList()
    private val COSPLAY_DOLL_OR_TOY_SOFT_LIST: List<String> =
        listOf("doll", "toy", "mask", "plush", "puppet", "statue", "sculpture", "monument", "bust")
    private val SPORTS_HELMET_SOFT_FOR_LIVING: Set<String> = setOf("football helmet", "crash helmet")
    private val HARD_FACE_COVERING_MASKS: Set<String> = setOf("gasmask", "ski mask", "oxygen mask")

    /**
     * Checks ML Kit + EfficientNet-Lite2 classifications run directly on a `160x160` candidate
     * face crop (plus optional whole-photo ML Kit context and YOLOv8n-seg `person` confirmation)
     * and vetoes parrots, pets, animals, 3D prints, Funko Pops, anime figurines, toys, statues,
     * cartoons, and inanimate pareidolia noise.
     *
     * [yoloPersonScore]: `-1f` when segmentation was not run; `0f` when segmentation ran and saw no
     * person wrapping this face; `(0..1]` for the best overlapping YOLOv8n-seg `person` confidence.
     *
     * Returns `true` if the crop is non-human and MUST be excluded from People.
     */
    fun isNonHumanFaceCrop(
        cropMlKitLabels: List<Pair<String, Float>>,
        cropImageNetLabels: List<Pair<String, Float>>,
        wholePhotoMlKitLabels: List<Pair<String, Float>> = emptyList(),
        isConfirmedHumanGroupScene: Boolean = false,
        neuralFaceConfidence: Float = 0f,
        cropAnimalMass: Float = 0f,
        yoloPersonScore: Float = -1f,
        aiSubjectSaliency: Float = -1f
    ): Boolean {
        var maxHardVeto = 0f
        var maxSoftVeto = 0f
        var maxHumanConfirm = 0f
        var maxInanimateNoHumanConf = 0f
        var inanimateNoHumanCount = 0
        if (isPrintedObjectOrConfectionCrop(
                cropMlKitLabels = cropMlKitLabels,
                cropImageNetLabels = cropImageNetLabels,
                wholePhotoMlKitLabels = wholePhotoMlKitLabels,
                neuralFaceConfidence = neuralFaceConfidence,
                yoloPersonScore = yoloPersonScore
            )
        ) return true
        if (isArtworkOrDrawingCrop(cropMlKitLabels, cropImageNetLabels, wholePhotoMlKitLabels, neuralFaceConfidence, yoloPersonScore)) return true

        val yoloSawNoPerson = yoloPersonScore in 0f..0.44f
        val yoloConfirmedPerson = yoloPersonScore >= 0.58f
        val tripleConfirmedForegroundHuman = yoloPersonScore >= 0.65f &&
            neuralFaceConfidence >= 0.78f &&
            (aiSubjectSaliency < 0f || aiSubjectSaliency >= 0.65f) &&
            cropAnimalMass < 0.45f

        for ((raw, conf) in cropImageNetLabels) {
            val lower = raw.trim().lowercase(Locale.US)
            // Exempt human winter outerwear ("bearskin", "fur coat") so fur-trimmed coats/hoods never veto real people
            if (lower !in HUMAN_FUR_CLOTHING_EXEMPTIONS && matchesAnyKeyword(lower, NON_HUMAN_VETO_KEYWORDS)) {
                val sportsHelmetOnLivingHuman = (yoloConfirmedPerson || (isConfirmedHumanGroupScene && yoloPersonScore >= 0.45f)) &&
                    neuralFaceConfidence >= 0.58f &&
                    lower in SPORTS_HELMET_SOFT_FOR_LIVING
                if (lower in SOFT_BACKGROUND_OR_COSPLAY_VETO_KEYWORDS ||
                    matchesAnyKeyword(lower, SOFT_BACKGROUND_OR_COSPLAY_VETO_LIST) ||
                    sportsHelmetOnLivingHuman
                ) {
                    if (conf > maxSoftVeto) maxSoftVeto = conf
                } else {
                    if (conf > maxHardVeto) maxHardVeto = conf
                }
            }
            if (isHumanClothingOrAccessoryImageNet(lower) || lower in HUMAN_FUR_CLOTHING_EXEMPTIONS) {
                if (conf > maxHumanConfirm) maxHumanConfirm = conf
            }
        }

        // First scan ML Kit human cues so label ordering never affects noisy-label gating
        var mlKitHasAnyHuman = false
        var maxMlKitHumanConf = 0f
        var maxStrongHumanOnlyConf = 0f
        var maxLivingHumanConf = 0f
        for ((raw, conf) in cropMlKitLabels) {
            val lower = raw.trim().lowercase(Locale.US)
            if (lower in HUMAN_FACE_CONFIRM_KEYWORDS && conf >= 0.48f) {
                mlKitHasAnyHuman = true
                if (conf > maxMlKitHumanConf) maxMlKitHumanConf = conf
                if (conf > maxHumanConfirm) maxHumanConfirm = conf
            }
            if (lower in STRONG_HUMAN_ANATOMY_OR_IDENTITY_LABELS && conf > maxStrongHumanOnlyConf) {
                maxStrongHumanOnlyConf = conf
            }
            if (lower in LIVING_HUMAN_SUBJECT_LABELS && conf > maxLivingHumanConf) {
                maxLivingHumanConf = conf
            }
        }

        val hasStrongHumanFaceSignal = maxStrongHumanOnlyConf >= 0.52f ||
            (neuralFaceConfidence >= 0.72f && !yoloSawNoPerson)
        for ((raw, conf) in cropMlKitLabels) {
            val lower = raw.trim().lowercase(Locale.US)
            if (lower !in HUMAN_FACE_CONFIRM_KEYWORDS &&
                lower !in HUMAN_FUR_CLOTHING_EXEMPTIONS &&
                conf >= 0.45f &&
                matchesAnyKeyword(lower, NON_HUMAN_VETO_KEYWORDS)
            ) {
                val cosplayDollOrToyOnRealPerson = yoloConfirmedPerson &&
                    neuralFaceConfidence >= 0.74f &&
                    (mlKitHasAnyHuman || maxStrongHumanOnlyConf >= 0.45f || tripleConfirmedForegroundHuman) &&
                    lower !in HARD_FACE_COVERING_MASKS &&
                    matchesAnyKeyword(lower, COSPLAY_DOLL_OR_TOY_SOFT_LIST)
                if (lower in SOFT_BACKGROUND_OR_COSPLAY_VETO_KEYWORDS ||
                    matchesAnyKeyword(lower, SOFT_BACKGROUND_OR_COSPLAY_VETO_LIST) ||
                    cosplayDollOrToyOnRealPerson
                ) {
                    if (conf > maxSoftVeto) maxSoftVeto = conf
                } else if (lower in MLKIT_NOISY_ON_HUMAN_FACE_LABELS ||
                    matchesAnyKeyword(lower, MLKIT_NOISY_ON_HUMAN_FACE_LIST)
                ) {
                    // ML Kit VisionIca routinely emits "Dog"/"Cat"/"Fur"/"Helmet"/"Goggles" (0.45..0.87)
                    // on tight human face crops with curly hair, glasses, beards, or fur-trimmed hoods.
                    // When YOLO + SCRFD already confirmed a standing human body & face, require genuinely
                    // high EfficientNet animal probability (>= 0.48) before vetoing!
                    val animalCorroborationFloor = if (
                        (yoloPersonScore >= 0.62f && neuralFaceConfidence >= 0.78f) ||
                        (isConfirmedHumanGroupScene && maxLivingHumanConf >= 0.80f && maxStrongHumanOnlyConf >= 0.85f && !yoloSawNoPerson)
                    ) 0.48f else 0.30f
                    val corroboratedByImageNet = cropAnimalMass >= animalCorroborationFloor ||
                        (yoloSawNoPerson && cropAnimalMass >= 0.16f)
                    val overwhelmingWithWeakHuman = conf >= 0.90f && maxStrongHumanOnlyConf < 0.65f && neuralFaceConfidence < 0.72f
                    if (!hasStrongHumanFaceSignal || corroboratedByImageNet || overwhelmingWithWeakHuman) {
                        if (conf > maxHardVeto) maxHardVeto = conf
                    }
                } else {
                    if (conf > maxHardVeto) maxHardVeto = conf
                }
            }
            if (lower in INANIMATE_NO_HUMAN_MLKIT_LABELS && conf >= 0.45f) {
                inanimateNoHumanCount++
                if (conf > maxInanimateNoHumanConf) maxInanimateNoHumanConf = conf
            }
        }

        // 1A. Hard non-human veto (animals, birds, pets, monkeys, statues, masks, toys, dolls, figurines, plushies, 3D prints)
        if (maxHardVeto >= 0.20f) {
            if (maxHardVeto >= 0.35f || !mlKitHasAnyHuman || maxHardVeto >= maxHumanConfirm * 0.55f) {
                return true
            }
        }
        // 1B. Soft background/cosplay veto (posters, cartoons, comics, anime):
        //     vetoes non-human / weak crops (and shelf anime figurines lacking a real YOLOv8n person!),
        //     while NEVER killing a real human cosplayer confirmed by ML Kit living-human cues or YOLOv8n!
        val stronglyConfirmedHuman = maxLivingHumanConf >= 0.62f ||
            (maxMlKitHumanConf >= 0.65f && !yoloSawNoPerson) ||
            (neuralFaceConfidence >= 0.76f && !yoloSawNoPerson)
        if (maxSoftVeto >= 0.22f) {
            if (!stronglyConfirmedHuman && (maxSoftVeto >= 0.35f || !mlKitHasAnyHuman || maxSoftVeto >= maxHumanConfirm * 0.60f)) {
                return true
            }
            if (stronglyConfirmedHuman && maxSoftVeto >= 0.78f && maxSoftVeto > maxOf(maxMlKitHumanConf, neuralFaceConfidence)) {
                return true
            }
        }

        // 2. ML Kit ran on the tight upright face crop and saw ZERO human cues while confidently seeing
        //    inanimate materials/objects (e.g. Plastic, Product, Metal, Wood, Art, Toy, Tableware) or ImageNet objects!
        //    Skip when BlazeFace Full-Range strongly confirmed a real face (>= 0.76f) UNLESS YOLOv8n-seg
        //    explicitly ran on the photo and saw ZERO person wrapping this face (e.g. Funko Pop on shelf!).
        val topImageNetConf = cropImageNetLabels.firstOrNull()?.second ?: 0f
        val allowInanimateNoHumanCheck = (!isConfirmedHumanGroupScene || yoloSawNoPerson) &&
            !mlKitHasAnyHuman &&
            maxHumanConfirm < 0.25f &&
            (neuralFaceConfidence < 0.76f || yoloSawNoPerson)
        if (allowInanimateNoHumanCheck) {
            if (cropMlKitLabels.isNotEmpty()) {
                val minInanimate = if (yoloSawNoPerson) 0.48f else 0.52f
                val minImageNet = if (yoloSawNoPerson) 0.22f else 0.25f
                if (maxInanimateNoHumanConf >= minInanimate || inanimateNoHumanCount >= 2 || topImageNetConf >= minImageNet) {
                    return true
                }
            } else if (yoloSawNoPerson && topImageNetConf >= 0.26f) {
                return true
            }
        }

        // 3. Whole-photo context veto: when the entire photo is clearly a toy/figurine/collectible shelf,
        //    3D print, statue, or anime figure scene with zero living humans in the scene!
        if (wholePhotoMlKitLabels.isNotEmpty()) {
            var wholeHuman = 0f
            var wholeLivingHuman = 0f
            var wholeStrongInanimate = 0f
            var wholeFigurineOrToy = 0f
            for ((raw, conf) in wholePhotoMlKitLabels) {
                val lower = raw.trim().lowercase(Locale.US)
                if (lower in HUMAN_FACE_CONFIRM_KEYWORDS && conf > wholeHuman) {
                    wholeHuman = conf
                }
                if (lower in LIVING_HUMAN_SUBJECT_LABELS && conf > wholeLivingHuman) {
                    wholeLivingHuman = conf
                }
                if (matchesAnyKeyword(lower, NON_HUMAN_VETO_KEYWORDS) && conf > wholeStrongInanimate) {
                    wholeStrongInanimate = conf
                }
                if (matchesAnyKeyword(lower, FIGURINE_OR_TOY_SCENE_KEYWORDS) && conf > wholeFigurineOrToy) {
                    wholeFigurineOrToy = conf
                }
            }
            // 3A. Shelf figurine / collectible / anime-statue photo where YOLOv8n-seg saw NO real person
            //     (or saw only weak ambiguous shape < 0.58 while crop itself lacks living-human skin/person):
            //     catches Rimuru anime figurine & Funko Pops even when ML Kit puts "Hair"/"Face" on the doll!
            if (wholeFigurineOrToy >= 0.52f && wholeLivingHuman < 0.52f &&
                !yoloConfirmedPerson && maxLivingHumanConf < 0.58f
            ) {
                if (yoloSawNoPerson || (!stronglyConfirmedHuman && maxHumanConfirm < 0.35f) ||
                    (yoloPersonScore >= 0f && maxLivingHumanConf < 0.45f && maxSoftVeto >= 0.42f)
                ) {
                    return true
                }
            }
            // 3B. General whole-photo inanimate veto (preserves existing cosplayer-beside-giant-plush protection)
            if (!stronglyConfirmedHuman && maxMlKitHumanConf < 0.52f && maxHumanConfirm < 0.35f &&
                wholeHuman < 0.48f && wholeStrongInanimate >= 0.58f
            ) {
                return true
            }
        }

        return false
    }

    private fun containsWholeKeyword(lowerText: String, kw: String): Boolean {
        if (lowerText == kw) return true
        if (kw.isEmpty() || kw.length > lowerText.length) return false
        var start = 0
        while (start <= lowerText.length - kw.length) {
            val idx = lowerText.indexOf(kw, start)
            if (idx < 0) return false
            val beforeOk = idx == 0 || !lowerText[idx - 1].isLetterOrDigit()
            val afterIdx = idx + kw.length
            val afterOk = afterIdx >= lowerText.length ||
                !lowerText[afterIdx].isLetterOrDigit() ||
                (lowerText[afterIdx] == 's' && (afterIdx + 1 >= lowerText.length || !lowerText[afterIdx + 1].isLetterOrDigit()))
            if (beforeOk && afterOk) return true
            start = idx + 1
        }
        return false
    }

    private fun matchesAnyKeyword(lowerText: String, keywords: List<String>): Boolean {
        for (kw in keywords) {
            if (containsWholeKeyword(lowerText, kw)) return true
        }
        return false
    }

    private val PARROT_SPECIES = setOf("macaw", "african grey", "sulphur-crested cockatoo", "lorikeet")

    private val DOG_BREED_TOKENS = listOf(
        "retriever", "terrier", "spaniel", "poodle", "bulldog", "beagle", "chihuahua", "husky",
        "corgi", "shepherd", "collie", "hound", "pug", "rottweiler", "dachshund", "dalmatian",
        "pomeranian", "malamute", "samoyed", "mastiff", "doberman", "schnauzer", "shih-tzu",
        "maltese", "whippet", "basenji", "chow", "dingo", "vizsla", "weimaraner", "papillon",
        "borzoi", "kuvasz", "komondor", "keeshond", "kelpie", "schipperke", "groenendael",
        "malinois", "briard", "leonberg", "newfoundland", "great pyrenees", "saint bernard",
        "bernese mountain dog", "appenzeller", "entlebucher", "boxer", "pekinese", "lhasa",
        "blenheim", "affenpinscher", "saluki", "setter", "pointer", "akita", "eskimo dog",
        "great dane", "bull mastiff", "affenpinscher", "brabancon", "dhole", "african hunting dog"
    )

    private val CAT_SPECIES = setOf("tabby", "tiger cat", "persian cat", "siamese cat", "egyptian cat")

    private val BIRD_MAP: Map<String, String> = mapOf(
        "great grey owl" to "Owl",
        "bald eagle" to "Eagle",
        "flamingo" to "Flamingo",
        "peacock" to "Peacock",
        "toucan" to "Toucan",
        "king penguin" to "Penguin",
        "hummingbird" to "Hummingbird",
        "black swan" to "Swan",
        "drake" to "Duck",
        "goose" to "Goose",
        "pelican" to "Pelican",
        "ostrich" to "Ostrich",
        "robin" to "Bird",
        "jay" to "Bird",
        "magpie" to "Bird",
        "goldfinch" to "Bird",
        "indigo bunting" to "Bird",
        "vulture" to "Bird",
        "kite" to "Bird",
        "hen" to "Chicken",
        "cock" to "Rooster",
        "white stork" to "Stork",
        "black stork" to "Stork",
        "albatross" to "Bird",
        "little blue heron" to "Heron",
        "american egret" to "Bird",
        "bittern" to "Bird",
        "crane" to "Bird",
        "quail" to "Bird",
        "partridge" to "Bird",
        "hornbill" to "Bird",
        "bee eater" to "Bird",
        "jacamar" to "Bird",
        "coucal" to "Bird",
        "water ouzel" to "Bird",
        "bulbul" to "Bird",
        "brambling" to "Bird",
        "house finch" to "Bird",
        "junco" to "Bird",
        "chickadee" to "Bird"
    )

    private val SPECIFIC_OBJECT_MAP: Map<String, List<String>> = mapOf(
        // Vehicles
        "sports car" to listOf("Car"),
        "convertible" to listOf("Car"),
        "jeep" to listOf("Car"),
        "minivan" to listOf("Car"),
        "limousine" to listOf("Car"),
        "cab" to listOf("Car"),
        "pickup" to listOf("Car"),
        "beach wagon" to listOf("Car"),
        "racer" to listOf("Car"),
        "model t" to listOf("Car"),
        "mountain bike" to listOf("Bicycle"),
        "bicycle-built-for-two" to listOf("Bicycle"),
        "moped" to listOf("Motorcycle"),
        "motor scooter" to listOf("Motorcycle"),
        "airliner" to listOf("Airplane"),
        "warplane" to listOf("Airplane"),
        "steam locomotive" to listOf("Train"),
        "electric locomotive" to listOf("Train"),
        "bullet train" to listOf("Train"),
        "passenger car" to listOf("Train"),
        "school bus" to listOf("Bus"),
        "trolleybus" to listOf("Bus"),
        "minibus" to listOf("Bus"),
        "sailboat" to listOf("Boat"),
        "catamaran" to listOf("Boat"),
        "trimaran" to listOf("Boat"),
        "speedboat" to listOf("Boat"),
        "yawl" to listOf("Boat"),
        "gondola" to listOf("Boat"),
        "canoe" to listOf("Boat"),
        "liner" to listOf("Boat"),
        "lifeboat" to listOf("Boat"),
        "fireboat" to listOf("Boat"),
        // Food & Drink
        "pizza" to listOf("Pizza", "Food"),
        "cheeseburger" to listOf("Burger", "Food"),
        "hotdog" to listOf("Food"),
        "ice cream" to listOf("Ice Cream", "Dessert"),
        "ice lolly" to listOf("Ice Cream", "Dessert"),
        "espresso" to listOf("Coffee", "Drink"),
        "coffee mug" to listOf("Coffee", "Drink"),
        "cup" to listOf("Coffee", "Drink"),
        "red wine" to listOf("Wine", "Drink"),
        "wine bottle" to listOf("Wine", "Drink"),
        "beer glass" to listOf("Beer", "Drink"),
        "beer bottle" to listOf("Beer", "Drink"),
        "strawberry" to listOf("Fruit", "Food"),
        "banana" to listOf("Fruit", "Food"),
        "orange" to listOf("Fruit", "Food"),
        "lemon" to listOf("Fruit", "Food"),
        "pineapple" to listOf("Fruit", "Food"),
        "pomegranate" to listOf("Fruit", "Food"),
        "granny smith" to listOf("Fruit", "Food"),
        "pretzel" to listOf("Food"),
        "bagel" to listOf("Food"),
        "french loaf" to listOf("Food"),
        "burrito" to listOf("Food"),
        "carbonara" to listOf("Food"),
        "guacamole" to listOf("Food"),
        "chocolate sauce" to listOf("Dessert", "Food"),
        "trifle" to listOf("Dessert", "Cake"),
        // Music
        "acoustic guitar" to listOf("Guitar", "Music"),
        "electric guitar" to listOf("Guitar", "Music"),
        "grand piano" to listOf("Piano", "Music"),
        "upright" to listOf("Piano", "Music"),
        "violin" to listOf("Music"),
        "cello" to listOf("Music"),
        "drum" to listOf("Music"),
        "sax" to listOf("Music"),
        "flute" to listOf("Music"),
        // Tech & Everyday objects
        "laptop" to listOf("Laptop"),
        "notebook" to listOf("Laptop"),
        "desktop computer" to listOf("Computer"),
        "cellular telephone" to listOf("Phone"),
        "ipod" to listOf("Phone"),
        "reflex camera" to listOf("Camera"),
        "polaroid camera" to listOf("Camera"),
        "sunglasses" to listOf("Sunglasses"),
        "sunglass" to listOf("Sunglasses"),
        "digital watch" to listOf("Watch"),
        "analog clock" to listOf("Watch"),
        "backpack" to listOf("Backpack"),
        "running shoe" to listOf("Shoes"),
        "umbrella" to listOf("Umbrella"),
        "christmas stocking" to listOf("Christmas"),
        // Nature & Landscapes
        "seashore" to listOf("Beach"),
        "sandbar" to listOf("Beach"),
        "lakeside" to listOf("Lake", "Water"),
        "alp" to listOf("Mountain"),
        "volcano" to listOf("Mountain"),
        "valley" to listOf("Nature"),
        "cliff" to listOf("Nature"),
        "coral reef" to listOf("Ocean", "Water"),
        "geyser" to listOf("Nature"),
        "daisy" to listOf("Flower"),
        "yellow lady's slipper" to listOf("Flower"),
        "rapeseed" to listOf("Flower"),
        // Wildlife
        "african elephant" to listOf("Elephant", "Animal"),
        "indian elephant" to listOf("Elephant", "Animal"),
        "lion" to listOf("Lion", "Animal"),
        "tiger" to listOf("Tiger", "Animal"),
        "cheetah" to listOf("Animal"),
        "leopard" to listOf("Animal"),
        "snow leopard" to listOf("Animal"),
        "zebra" to listOf("Zebra", "Animal"),
        "giant panda" to listOf("Panda", "Animal"),
        "koala" to listOf("Animal"),
        "brown bear" to listOf("Bear", "Animal"),
        "ice bear" to listOf("Bear", "Animal"),
        "american black bear" to listOf("Bear", "Animal"),
        "red fox" to listOf("Fox", "Animal"),
        "grey fox" to listOf("Fox", "Animal"),
        "arctic fox" to listOf("Fox", "Animal"),
        "timber wolf" to listOf("Wolf", "Animal"),
        "white wolf" to listOf("Wolf", "Animal"),
        "fox squirrel" to listOf("Squirrel", "Animal"),
        "wood rabbit" to listOf("Rabbit", "Animal"),
        "cottontail" to listOf("Rabbit", "Animal"),
        "angora" to listOf("Rabbit", "Animal"),
        "hamster" to listOf("Hamster", "Pet"),
        "guinea pig" to listOf("Guinea Pig", "Pet", "Animal"),
        "sorrel" to listOf("Horse", "Animal"),
        "hog" to listOf("Pig", "Animal"),
        "wild boar" to listOf("Pig", "Animal"),
        "warthog" to listOf("Pig", "Animal"),
        "ox" to listOf("Cow", "Animal"),
        "ram" to listOf("Sheep", "Animal"),
        "goldfish" to listOf("Fish", "Animal"),
        "great white shark" to listOf("Shark", "Fish"),
        "killer whale" to listOf("Whale", "Ocean"),
        "grey whale" to listOf("Whale", "Ocean"),
        "monarch" to listOf("Butterfly", "Nature"),
        "admiral" to listOf("Butterfly", "Nature"),
        "ringlet" to listOf("Butterfly", "Nature"),
        "sulphur butterfly" to listOf("Butterfly", "Nature"),
        "lycaenid" to listOf("Butterfly", "Nature"),
        "dragonfly" to listOf("Nature"),
        "ladybug" to listOf("Nature"),
        "bee" to listOf("Nature"),
        "loggerhead" to listOf("Turtle", "Animal"),
        "box turtle" to listOf("Turtle", "Animal"),
        "tree frog" to listOf("Frog", "Animal"),
        "green lizard" to listOf("Lizard", "Animal"),
        "african chameleon" to listOf("Lizard", "Animal")
    )

    /**
     * Converts a raw ImageNet-1000 class name (e.g. `"macaw"`, `"African grey"`, `"golden retriever"`,
     * `"sports car"`) into clean human-friendly display tags while retaining the original species/object
     * name for deep search matching.
     */
    fun normalizeImageNetLabel(rawLabel: String): List<String> {
        val lower = rawLabel.trim().lowercase(Locale.US)
        if (lower.isBlank() || lower in NOISY_GENERIC_LABELS) return emptyList()
        if (lower in PARROT_SPECIES) return listOf("Parrot", "Bird")
        if (lower in CAT_SPECIES) return listOf("Cat")
        BIRD_MAP[lower]?.let { bird ->
            return if (bird == "Bird") listOf("Bird") else listOf(bird, "Bird")
        }
        SPECIFIC_OBJECT_MAP[lower]?.let { return it }
        if (DOG_BREED_TOKENS.any { lower.contains(it) }) return listOf("Dog")
        return emptyList()
    }

    /**
     * Merges high-level ML Kit scene labels with specific EfficientNet-Lite2 ImageNet-1000 labels
     * into clean display tags + bilingual (EN + NL) search tokens.
     */
    fun mergeSceneAndObjectLabels(
        mlKitLabels: List<Pair<String, Float>>,
        imageNetLabels: List<Pair<String, Float>>,
        minMlKitConf: Float = 0.62f,
        minImageNetTopConf: Float = 0.26f,
        minImageNetSecondaryConf: Float = 0.36f,
        animal: AnimalTaxonomy.Analysis? = null,
        animalSpecificLabel: String? = null
    ): MergedObjectResult {
        val display = LinkedHashSet<String>()
        val rawSearchExtras = LinkedHashSet<String>()

        // 0. Animals from whole-softmax group masses (never from a single look-alike breed name).
        if (animal != null) {
            AnimalTaxonomy.displayLabels(animal).forEach { display.add(it) }
            if (!animalSpecificLabel.isNullOrBlank() && AnimalTaxonomy.confidentGroup(animal) != null) {
                rawSearchExtras.add(animalSpecificLabel.trim().lowercase(Locale.US))
            }
        }

        // 1. Specific ImageNet-1000 objects/animals FIRST so specific labels like "Parrot", "Pizza", "Owl" lead!
        val sortedNet = imageNetLabels.sortedByDescending { it.second }
        sortedNet.forEachIndexed { idx, (raw, conf) ->
            val threshold = if (idx == 0) minImageNetTopConf else minImageNetSecondaryConf
            if (conf < threshold) return@forEachIndexed
            val normalized = normalizeImageNetLabel(raw)
            // When group masses are available, animal tags only come from step 0.
            if (animal != null && normalized.any { it in ANIMAL_DISPLAY_TAGS }) return@forEachIndexed
            if (normalized.isNotEmpty()) {
                normalized.forEach { display.add(it) }
                rawSearchExtras.add(raw.trim().lowercase(Locale.US))
            }
        }

        // 2. High-level ML Kit scene/context labels (Beach, Sunset, Mountain, Food, Architecture, Wedding…)
        for (label in filterUsefulLabels(mlKitLabels, minConfidence = minMlKitConf)) {
            if (display.size >= 8) break
            if (animal != null && !isMlKitAnimalLabelConsistent(label, animal)) continue
            display.add(label)
        }

        val displayList = display.take(8)
        val baseTokens = buildSearchTokens(displayList)
        val combinedTokens = buildString {
            append(baseTokens)
            for (extra in rawSearchExtras) {
                if (extra.isNotBlank() && !baseTokens.contains(extra)) {
                    if (isNotEmpty()) append(' ')
                    append(extra)
                }
            }
        }
        return MergedObjectResult(
            displayLabels = displayList,
            searchTokens = combinedTokens
        )
    }

    private val ANIMAL_DISPLAY_TAGS: Set<String> = buildSet {
        AnimalTaxonomy.Group.entries.forEach { add(it.displayLabel); addAll(it.extraLabels) }
        addAll(
            listOf(
                "Parrot", "Budgie", "Cockatiel", "Pet", "Animal", "Owl", "Eagle", "Flamingo", "Peacock", "Toucan", "Penguin",
                "Hummingbird", "Swan", "Duck", "Goose", "Pelican", "Ostrich", "Chicken", "Rooster", "Stork",
                "Heron", "Seagull", "Pigeon", "Crow", "Lion", "Tiger", "Leopard", "Cheetah", "Jaguar", "Lynx", "Cougar",
                "Elephant", "Giraffe", "Zebra", "Panda", "Red Panda", "Bear", "Fox", "Wolf", "Coyote", "Hyena",
                "Squirrel", "Beaver", "Porcupine", "Marmot", "Raccoon", "Hedgehog", "Rabbit", "Guinea Pig", "Hamster",
                "Horse", "Donkey", "Pig", "Cow", "Sheep", "Goat", "Deer", "Antelope", "Camel", "Llama", "Alpaca", "Hippo", "Rhino",
                "Kangaroo", "Koala", "Wombat", "Platypus", "Meerkat", "Ferret", "Otter", "Skunk", "Badger", "Sloth",
                "Gorilla", "Chimpanzee", "Orangutan", "Baboon", "Lemur",
                "Shark", "Goldfish", "Stingray", "Clownfish", "Pufferfish", "Whale", "Dolphin", "Seal",
                "Jellyfish", "Octopus", "Coral", "Snail", "Crab", "Lobster", "Starfish",
                "Butterfly", "Spider", "Scorpion", "Ladybug", "Beetle", "Bee", "Ant", "Grasshopper", "Mantis", "Dragonfly",
                "Turtle", "Frog", "Salamander", "Lizard", "Crocodile", "Snake"
            )
        )
        remove("Nature")
    }

    /**
     * Cross-checks an ML Kit scene label against the ImageNet group masses: ML Kit is great at
     * scenes but happily calls a monkey a "Dog" or "Bird". Animal labels survive only when the
     * full-softmax evidence agrees.
     */
    internal fun isMlKitAnimalLabelConsistent(label: String, animal: AnimalTaxonomy.Analysis): Boolean {
        val lower = label.trim().lowercase(Locale.US)
        val group = AnimalTaxonomy.groupForMlKitLabel(lower)
        if (group != null) {
            val confident = AnimalTaxonomy.confidentGroup(animal, minMass = 0.30f, minLeadRatio = 1.5f)
            if (confident != null) return confident == group
            return animal.massOf(group) >= 0.25f && animal.massOf(group) >= animal.dominantMass * 0.75f
        }
        if (lower in AnimalTaxonomy.GENERIC_ANIMAL_LABELS) return animal.animalMass >= 0.35f
        return true
    }

    // Completed animal names shouldn't autocomplete into unrelated words (bear/beard,
    // horse/horsepower, cat/catering), while legitimate compound animal filenames still match.
    // Keep partial queries like "parr" working.
    private val animalWords = buildMap {
        val groups = listOf(
            listOf("bear", "bears") to listOf("teddybear", "teddybears", "polarbear", "polarbears", "brownbear", "blackbear", "grizzlybear", "pandabear"),
            listOf("dog", "dogs") to listOf("sheepdog", "sheepdogs", "bulldog", "bulldogs", "watchdog", "watchdogs", "lapdog", "lapdogs"),
            listOf("cat", "cats") to listOf("housecat", "housecats", "tomcat", "tomcats"),
            listOf("bird", "birds") to listOf("blackbird", "blackbirds", "bluebird", "bluebirds", "songbird", "songbirds", "seabird", "seabirds", "hummingbird", "hummingbirds", "lovebird", "lovebirds", "waterbird", "waterbirds", "sunbird", "sunbirds"),
            listOf("horse", "horses") to listOf("racehorse", "racehorses", "workhorse", "workhorses", "seahorse", "seahorses"),
            listOf("fish", "fishes") to listOf("goldfish", "starfish", "jellyfish", "clownfish", "catfish", "sunfish", "blowfish", "swordfish", "angelfish"),
            listOf("duck", "ducks") to listOf("duckling", "ducklings"),
            listOf("zebra", "zebras") to emptyList(),
            listOf("lion", "lions") to emptyList(),
            listOf("tiger", "tigers") to emptyList(),
            listOf("elephant", "elephants") to emptyList(),
            listOf("giraffe", "giraffes") to emptyList(),
            listOf("cow", "cows") to emptyList(),
            listOf("pig", "pigs") to emptyList(),
            listOf("sheep") to emptyList(),
            listOf("goat", "goats") to emptyList(),
            listOf("owl", "owls") to emptyList(),
            listOf("seal", "seals") to emptyList(),
            listOf("crab", "crabs") to emptyList(),
            listOf("ant", "ants") to emptyList(),
            listOf("bee", "bees") to emptyList(),
            listOf("deer") to emptyList(),
            listOf("swan", "swans") to emptyList(),
            listOf("frog", "frogs") to emptyList(),
            listOf("snake", "snakes") to emptyList(),
            listOf("shark", "sharks") to emptyList(),
            listOf("whale", "whales") to emptyList(),
            listOf("otter", "otters") to emptyList(),
            listOf("sloth", "sloths") to emptyList(),
            listOf("hippo", "hippos") to emptyList(),
            listOf("camel", "camels") to emptyList(),
            listOf("llama", "llamas") to emptyList(),
            listOf("koala", "koalas") to emptyList(),
            listOf("ferret", "ferrets") to emptyList(),
            listOf("turtle", "turtles") to emptyList(),
            listOf("monkey", "monkeys") to emptyList(),
            listOf("hamster", "hamsters") to emptyList(),
            listOf("penguin", "penguins") to emptyList(),
            listOf("chicken", "chickens") to emptyList(),
            listOf("spider", "spiders") to emptyList(),
            listOf("rat", "rats") to emptyList(),
            listOf("bij", "bijen") to emptyList(),
            listOf("uil", "uilen") to emptyList(),
            listOf("kip", "kippen") to emptyList(),
            listOf("haai", "haaien") to emptyList(),
            listOf("krab", "krabben") to emptyList(),
            listOf("spin", "spinnen") to emptyList(),
            listOf("slang", "slangen") to emptyList(),
            listOf("slak", "slakken") to emptyList(),
            listOf("kwal", "kwallen") to emptyList(),
            listOf("hert", "herten") to emptyList(),
            listOf("gans", "ganzen") to emptyList(),
            listOf("zwaan", "zwanen") to emptyList(),
            listOf("meeuw", "meeuwen") to emptyList(),
            listOf("duif", "duiven") to emptyList(),
            listOf("kikker", "kikkers") to emptyList(),
            listOf("schildpad", "schildpadden") to emptyList(),
            listOf("zeehond", "zeehonden") to emptyList(),
            listOf("cavia", "cavias") to emptyList(),
            listOf("fret", "fretten") to emptyList(),
            listOf("egel", "egels") to emptyList(),
            listOf("rabbit", "rabbits") to emptyList(),
            listOf("parrot", "parrots") to emptyList(),
            listOf("fox", "foxes") to emptyList(),
            listOf("panda", "pandas") to emptyList(),
            listOf("wolf", "wolves") to emptyList(),
            listOf("hond", "honden") to emptyList(),
            listOf("kat", "katten") to emptyList(),
            listOf("vogel", "vogels") to emptyList(),
            listOf("beren") to emptyList(),
            listOf("paard", "paarden") to emptyList(),
            listOf("olifant", "olifanten") to emptyList(),
            listOf("leeuw", "leeuwen") to emptyList(),
            listOf("tijger", "tijgers") to emptyList(),
            listOf("schaap", "schapen") to emptyList(),
            listOf("eend", "eenden") to emptyList(),
            listOf("vis", "vissen") to emptyList(),
            listOf("vos", "vossen") to emptyList(),
            listOf("papegaai", "papegaaien") to emptyList(),
            listOf("giraf", "giraffen") to emptyList(),
            listOf("konijn", "konijnen") to emptyList(),
            listOf("koe", "koeien") to emptyList(),
            listOf("varken", "varkens") to emptyList(),
            listOf("geit", "geiten") to emptyList(),
            listOf("wolven") to emptyList()
        )
        for ((keys, compounds) in groups) {
            val allForms = keys + compounds
            val regex = Regex("""(?<![\p{L}\p{N}])(?:${allForms.joinToString("|")})(?![\p{L}\p{N}])""", RegexOption.IGNORE_CASE)
            for (word in keys) put(word, regex)
        }
    }

    internal class SearchTerm(val token: String) {
        private val animal = animalWords[token.lowercase(Locale.US)]

        fun matchesText(text: String?): Boolean = !text.isNullOrEmpty() &&
            (animal?.containsMatchIn(text) ?: text.contains(token, ignoreCase = true))

        fun matchesLabels(labels: String?, expanded: String?): Boolean =
            tokensMatch(labels, token) || tokensMatch(expanded, token)
    }

    /**
     * Word-aware search matching for label tokens: exact word, or word prefix for queries of 4+
     * characters ("hond" -> "honden"). Prevents "dog" matching "hotdog" or "cat" matching "catamaran".
     */
    fun tokensMatch(haystack: String?, query: String): Boolean {
        if (haystack.isNullOrBlank()) return false
        val q = query.trim().lowercase(Locale.US)
        if (q.isEmpty()) return false
        animalWords[q]?.let { return it.containsMatchIn(haystack) }
        val lower = haystack.lowercase(Locale.US)
        if (q.contains(' ')) {
            return (" " + lower.replace(',', ' ') + " ").contains(" $q")
        }
        var start = -1
        for (i in 0..lower.length) {
            val inWord = i < lower.length && (lower[i].isLetterOrDigit() || lower[i] == '-' || lower[i] == '\'')
            if (inWord) {
                if (start < 0) start = i
            } else if (start >= 0) {
                val word = lower.substring(start, i)
                if (word == q || (q.length >= 4 && word.startsWith(q))) return true
                start = -1
            }
        }
        return false
    }

    private val SYNONYM_MAP: Map<String, List<String>> = mapOf(
        "monkey" to listOf("monkeys", "aap", "apen", "aapje", "primate", "primaat", "ape", "animal", "dier", "zoo", "dierentuin", "wildlife"),
        "gorilla" to listOf("gorilla", "gorillas", "ape", "monkey", "aap", "apen", "primate", "zoo", "dierentuin", "animal", "dier"),
        "chimpanzee" to listOf("chimpansee", "chimp", "ape", "monkey", "aap", "apen", "primate", "zoo", "dierentuin", "animal", "dier"),
        "orangutan" to listOf("orang-oetan", "orangoetan", "ape", "monkey", "aap", "apen", "primate", "zoo", "dierentuin", "animal", "dier"),
        "baboon" to listOf("baviaan", "monkey", "aap", "apen", "primate", "zoo", "dierentuin", "animal", "dier"),
        "lemur" to listOf("maki", "ringstaartmaki", "monkey", "aap", "primate", "zoo", "dierentuin", "animal", "dier"),
        "reptile" to listOf("reptiel", "reptielen", "animal", "dier"),
        "crocodile" to listOf("krokodil", "krokodillen", "alligator", "reptile", "reptiel", "animal", "dier", "zoo"),
        "snake" to listOf("slang", "slangen", "python", "cobra", "viper", "reptile", "reptiel", "animal", "dier"),
        "salamander" to listOf("salamander", "axolotl", "newt", "amphibian", "amfibie", "animal", "dier"),
        "insect" to listOf("insecten", "bug", "beestje", "nature", "natuur"),
        "spider" to listOf("spin", "spinnen", "tarantula", "arachnid", "bug", "nature", "natuur"),
        "scorpion" to listOf("schorpioen", "arachnid", "animal", "dier", "nature"),
        "ladybug" to listOf("lieveheersbeestje", "insect", "beetle", "nature", "natuur"),
        "beetle" to listOf("kever", "kevers", "insect", "bug", "nature", "natuur"),
        "bee" to listOf("bij", "bijen", "hommel", "bumblebee", "wasp", "wesp", "insect", "nature", "natuur"),
        "ant" to listOf("mier", "mieren", "insect", "nature", "natuur"),
        "grasshopper" to listOf("sprinkhaan", "cricket", "krekel", "insect", "nature", "natuur"),
        "mantis" to listOf("bidsprinkhaan", "insect", "nature", "natuur"),
        "dragonfly" to listOf("libel", "libellen", "insect", "nature", "natuur"),
        "rodent" to listOf("knaagdier", "knaagdieren", "animal", "dier"),
        "beaver" to listOf("bever", "bevers", "rodent", "knaagdier", "animal", "dier", "wildlife"),
        "porcupine" to listOf("stekelvarken", "rodent", "animal", "dier", "wildlife"),
        "marmot" to listOf("marmot", "rodent", "animal", "dier", "wildlife"),
        "wildcat" to listOf("roofkat", "lion", "leeuw", "tiger", "tijger", "leopard", "luipaard", "cheetah", "animal", "dier", "safari", "zoo", "dierentuin"),
        "leopard" to listOf("luipaard", "panther", "panter", "wildcat", "animal", "dier", "safari", "zoo", "dierentuin"),
        "cheetah" to listOf("jachtluipaard", "cheeta", "wildcat", "animal", "dier", "safari", "zoo", "dierentuin"),
        "jaguar" to listOf("jaguar", "wildcat", "animal", "dier", "zoo", "dierentuin"),
        "lynx" to listOf("lynx", "bobcat", "wildcat", "animal", "dier", "wildlife"),
        "cougar" to listOf("poema", "puma", "mountain lion", "wildcat", "animal", "dier", "wildlife"),
        "coyote" to listOf("coyote", "wolf", "animal", "dier", "wildlife"),
        "hyena" to listOf("hyena", "animal", "dier", "safari", "zoo", "dierentuin"),
        "sealife" to listOf("zeedier", "ocean", "zee", "animal", "dier"),
        "seal" to listOf("zeehond", "zeehonden", "zeeleeuw", "sea lion", "ocean", "zee", "animal", "dier", "zoo"),
        "jellyfish" to listOf("kwal", "kwallen", "sealife", "ocean", "zee", "aquarium", "animal", "dier"),
        "coral" to listOf("koraal", "reef", "rif", "sealife", "ocean", "zee", "aquarium"),
        "snail" to listOf("slak", "slakken", "slug", "nature", "natuur", "animal", "dier"),
        "crab" to listOf("krab", "krabben", "sealife", "beach", "strand", "ocean", "zee", "animal", "dier"),
        "lobster" to listOf("kreeft", "crayfish", "sealife", "ocean", "zee", "animal", "dier"),
        "starfish" to listOf("zeester", "sealife", "beach", "strand", "ocean", "zee", "animal", "dier"),
        "goldfish" to listOf("goudvis", "fish", "vis", "aquarium", "pet", "huisdier", "animal", "dier"),
        "stingray" to listOf("rog", "manta", "fish", "vis", "aquarium", "ocean", "zee", "animal", "dier"),
        "clownfish" to listOf("clownvis", "anemoonvis", "nemo", "fish", "vis", "aquarium", "ocean", "animal", "dier"),
        "pufferfish" to listOf("kogelvis", "fish", "vis", "aquarium", "ocean", "animal", "dier"),
        "goose" to listOf("gans", "ganzen", "bird", "vogel", "water", "animal", "dier"),
        "stork" to listOf("ooievaar", "ooievaars", "bird", "vogel", "animal", "dier", "wildlife"),
        "heron" to listOf("reiger", "egret", "crane", "kraanvogel", "bird", "vogel", "water", "animal", "dier"),
        "pelican" to listOf("pelikaan", "bird", "vogel", "water", "animal", "dier"),
        "ostrich" to listOf("struisvogel", "bird", "vogel", "animal", "dier", "zoo", "safari"),
        "seagull" to listOf("meeuw", "meeuwen", "gull", "albatross", "bird", "vogel", "beach", "strand", "sea", "zee"),
        "hippo" to listOf("nijlpaard", "hippopotamus", "animal", "dier", "zoo", "dierentuin", "safari"),
        "rhino" to listOf("rhinoceros", "neushoorn", "animal", "dier", "zoo", "dierentuin", "safari"),
        "giraffe" to listOf("giraf", "giraffen", "animal", "dier", "zoo", "dierentuin", "safari"),
        "deer" to listOf("hert", "herten", "elk", "moose", "eland", "animal", "dier", "wildlife", "forest", "bos"),
        "donkey" to listOf("ezel", "ezels", "mule", "horse", "paard", "farm", "boerderij", "animal", "dier"),
        "alpaca" to listOf("alpaca", "llama", "lama", "farm", "boerderij", "animal", "dier"),
        "raccoon" to listOf("wasbeer", "wasberen", "animal", "dier", "wildlife"),
        "hedgehog" to listOf("egel", "egels", "animal", "dier", "wildlife", "garden", "tuin"),
        "dolphin" to listOf("dolfijn", "dolfijnen", "ocean", "zee", "water", "animal", "dier", "zoo"),
        "octopus" to listOf("octopus", "inktvis", "squid", "sealife", "ocean", "zee", "aquarium", "animal", "dier"),
        "pigeon" to listOf("duif", "duiven", "dove", "bird", "vogel", "animal", "dier"),
        "crow" to listOf("kraai", "kraaien", "raven", "raaf", "magpie", "ekster", "bird", "vogel", "animal", "dier"),
        "budgie" to listOf("grasparkiet", "parkiet", "parakeet", "parrot", "papegaai", "bird", "vogel", "pet", "huisdier", "animal", "dier"),
        "cockatiel" to listOf("valkparkiet", "parkiet", "parakeet", "parrot", "papegaai", "bird", "vogel", "pet", "huisdier", "animal", "dier"),
        "macaw" to listOf("ara", "parrot", "papegaai", "bird", "vogel", "pet", "huisdier"),
        "cockatoo" to listOf("kaketoe", "parrot", "papegaai", "bird", "vogel", "pet", "huisdier"),
        "lorikeet" to listOf("lori", "parrot", "papegaai", "bird", "vogel", "pet", "huisdier"),
        "lovebird" to listOf("dwergpapegaai", "agapornis", "parrot", "papegaai", "bird", "vogel", "pet", "huisdier"),
        "canary" to listOf("kanarie", "bird", "vogel", "pet", "huisdier"),
        "gerbil" to listOf("gerbil", "woestijnrat", "hamster", "rodent", "pet", "huisdier"),
        "chinchilla" to listOf("chinchilla", "rodent", "pet", "huisdier"),
        "antelope" to listOf("antilope", "gazelle", "impala", "deer", "hert", "animal", "dier", "safari", "zoo"),
        "camel" to listOf("kameel", "dromedaris", "animal", "dier", "desert", "zoo"),
        "llama" to listOf("lama", "alpaca", "animal", "dier", "farm", "boerderij", "zoo"),
        "kangaroo" to listOf("kangoeroe", "wallaby", "animal", "dier", "zoo", "dierentuin"),
        "koala" to listOf("koala", "animal", "dier", "zoo", "dierentuin"),
        "wombat" to listOf("wombat", "animal", "dier", "zoo"),
        "platypus" to listOf("vogelbekdier", "animal", "dier", "zoo"),
        "meerkat" to listOf("stokstaartje", "stokstaartjes", "animal", "dier", "zoo", "dierentuin"),
        "ferret" to listOf("fret", "fretten", "weasel", "wezel", "mink", "pet", "huisdier", "animal", "dier"),
        "otter" to listOf("otter", "otters", "animal", "dier", "water", "zoo", "wildlife"),
        "skunk" to listOf("stinkdier", "animal", "dier", "wildlife"),
        "badger" to listOf("das", "dassen", "animal", "dier", "wildlife"),
        "sloth" to listOf("luiaard", "animal", "dier", "zoo", "dierentuin"),
        "red panda" to listOf("rode panda", "panda", "animal", "dier", "zoo", "dierentuin"),
        "parrot" to listOf("parrots", "papegaai", "papegaaien", "macaw", "ara", "cockatoo", "kaketoe", "lorikeet", "parakeet", "parkiet", "valkparkiet", "grasparkiet", "budgie", "cockatiel", "lovebird", "bird", "vogel", "pet", "huisdier", "animal", "dier"),
        "owl" to listOf("uil", "uilen", "bird", "vogel", "animal", "dier", "wildlife"),
        "eagle" to listOf("arend", "adelaar", "bird", "vogel", "animal", "dier", "wildlife"),
        "flamingo" to listOf("flamingo", "bird", "vogel", "pink", "animal", "dier"),
        "penguin" to listOf("pinguin", "pinguïn", "bird", "vogel", "animal", "dier"),
        "swan" to listOf("zwaan", "zwanen", "bird", "vogel", "water", "animal", "dier"),
        "duck" to listOf("eend", "eenden", "bird", "vogel", "water", "animal", "dier"),
        "peacock" to listOf("pauw", "bird", "vogel", "animal", "dier"),
        "toucan" to listOf("toekan", "bird", "vogel", "tropical", "animal", "dier"),
        "hummingbird" to listOf("kolibrie", "bird", "vogel", "animal", "dier"),
        "chicken" to listOf("kip", "kippen", "bird", "vogel", "animal", "dier"),
        "rooster" to listOf("haan", "kip", "bird", "vogel", "animal", "dier"),
        "dog" to listOf("dogs", "hond", "honden", "puppy", "pup", "pet", "huisdier", "animal", "dier"),
        "puppy" to listOf("dog", "hond", "puppy", "pet", "huisdier", "animal", "dier"),
        "cat" to listOf("cats", "kat", "katten", "poes", "kitten", "pet", "huisdier", "animal", "dier"),
        "pet" to listOf("huisdier", "huisdieren", "animal", "dier", "dieren"),
        "bird" to listOf("vogel", "vogels", "animal", "dier", "wildlife"),
        "horse" to listOf("paard", "paarden", "pony", "ponies", "foal", "veulen", "equine", "pet", "huisdier", "animal", "dier"),
        "pig" to listOf("pigs", "hog", "boar", "swine", "piglet", "varken", "varkens", "big", "biggetje", "zwijn", "animal", "dier", "farm"),
        "cow" to listOf("cows", "cattle", "koe", "koeien", "animal", "dier", "farm"),
        "sheep" to listOf("schaap", "schapen", "lamb", "lam", "animal", "dier", "farm"),
        "goat" to listOf("goats", "geit", "geiten", "animal", "dier", "farm"),
        "fish" to listOf("vis", "vissen", "aquarium", "animal", "dier"),
        "elephant" to listOf("olifant", "olifanten", "animal", "dier", "safari", "zoo", "dierentuin"),
        "lion" to listOf("leeuw", "animal", "dier", "safari", "zoo", "dierentuin"),
        "tiger" to listOf("tijger", "animal", "dier", "safari", "zoo", "dierentuin"),
        "zebra" to listOf("zebra", "animal", "dier", "safari", "zoo", "dierentuin"),
        "panda" to listOf("panda", "bear", "beer", "animal", "dier", "zoo", "dierentuin"),
        "bear" to listOf("beer", "beren", "animal", "dier", "wildlife"),
        "fox" to listOf("vos", "vossen", "animal", "dier", "wildlife"),
        "wolf" to listOf("wolf", "wolven", "animal", "dier", "wildlife"),
        "squirrel" to listOf("eekhoorn", "animal", "dier", "nature", "natuur"),
        "rabbit" to listOf("konijn", "konijnen", "bunny", "pet", "huisdier", "animal", "dier"),
        "guinea pig" to listOf("cavia", "cavia's", "cavias", "cavy", "guinea", "pet", "huisdier", "animal", "dier"),
        "hamster" to listOf("hamster", "hamsters", "pet", "huisdier", "animal", "dier"),
        "butterfly" to listOf("vlinder", "vlinders", "insect", "nature", "natuur"),
        "turtle" to listOf("schildpad", "schildpadden", "tortoise", "terrapin", "reptile", "reptiel", "pet", "huisdier", "animal", "dier"),
        "frog" to listOf("kikker", "animal", "dier", "nature"),
        "lizard" to listOf("hagedis", "hagedissen", "gecko", "gekko", "chameleon", "kameleon", "iguana", "leguaan", "reptile", "reptiel", "pet", "huisdier", "animal", "dier"),
        "reptile" to listOf("reptiles", "reptiel", "reptielen", "turtle", "tortoise", "schildpad", "schildpadden", "lizard", "hagedis", "gecko", "gekko", "chameleon", "iguana", "snake", "slang", "pet", "huisdier", "animal", "dier"),
        "whale" to listOf("walvis", "ocean", "zee", "animal", "dier"),
        "shark" to listOf("haai", "fish", "vis", "ocean", "zee"),
        "animal" to listOf("dier", "dieren", "wildlife", "natuur"),
        "food" to listOf("eten", "meal", "maaltijd", "dish", "gerecht", "dinner", "diner", "lunch", "restaurant"),
        "cuisine" to listOf("food", "eten", "meal", "maaltijd", "dish", "gerecht", "restaurant"),
        "meal" to listOf("food", "eten", "maaltijd", "dinner", "lunch"),
        "pizza" to listOf("food", "eten", "italian", "pizza"),
        "burger" to listOf("hamburger", "cheeseburger", "food", "eten", "fast food"),
        "ice cream" to listOf("ijs", "ijsje", "gelato", "dessert", "toetje", "food", "eten"),
        "cake" to listOf("taart", "gebak", "birthday", "verjaardag", "dessert", "toetje", "food", "eten"),
        "dessert" to listOf("toetje", "gebak", "taart", "sweet", "zoet", "food", "eten"),
        "coffee" to listOf("koffie", "espresso", "latte", "cappuccino", "cafe", "drink", "drankje"),
        "wine" to listOf("wijn", "drink", "drankje", "dinner"),
        "beer" to listOf("bier", "biertje", "drink", "drankje"),
        "drink" to listOf("drank", "drankje", "beverage", "cocktail", "bier", "beer", "wine", "wijn"),
        "fruit" to listOf("fruit", "appel", "banaan", "aardbei", "food", "eten"),
        "baked goods" to listOf("brood", "bread", "bakery", "bakker", "gebak", "food", "eten"),
        "beach" to listOf("strand", "sea", "zee", "ocean", "oceaan", "sand", "zand", "coast", "kust", "vacation", "vakantie"),
        "sea" to listOf("zee", "ocean", "oceaan", "beach", "strand", "water"),
        "ocean" to listOf("oceaan", "zee", "sea", "beach", "strand", "water"),
        "lake" to listOf("meer", "water", "nature", "natuur"),
        "water" to listOf("water", "lake", "meer", "river", "rivier", "pool", "zwembad"),
        "pool" to listOf("zwembad", "swimming", "zwemmen", "water", "summer", "zomer"),
        "boat" to listOf("boot", "ship", "schip", "sailing", "zeilen", "water"),
        "mountain" to listOf("bergen", "berg", "mountains", "hiking", "wandelen", "nature", "natuur", "alps"),
        "forest" to listOf("bos", "woods", "tree", "trees", "boom", "bomen", "nature", "natuur"),
        "tree" to listOf("boom", "bomen", "forest", "bos", "nature", "natuur", "park"),
        "plant" to listOf("plant", "planten", "nature", "natuur", "garden", "tuin", "flower", "bloem"),
        "flower" to listOf("bloem", "bloemen", "flowers", "plant", "garden", "tuin", "nature", "natuur"),
        "garden" to listOf("tuin", "park", "flowers", "bloemen", "nature", "natuur"),
        "grass" to listOf("gras", "park", "field", "veld", "nature", "natuur", "outdoor", "buiten"),
        "sky" to listOf("lucht", "hemel", "clouds", "wolken", "outdoor", "buiten"),
        "cloud" to listOf("wolk", "wolken", "sky", "lucht"),
        "sunset" to listOf("zonsondergang", "sunrise", "zonsopgang", "sky", "lucht", "evening", "avond"),
        "sunrise" to listOf("zonsopgang", "sunset", "zonsondergang", "morning", "ochtend", "sky", "lucht"),
        "snow" to listOf("sneeuw", "winter", "ice", "ijs", "cold", "koud", "ski"),
        "car" to listOf("auto", "autos", "cars", "vehicle", "voertuig", "road", "weg"),
        "vehicle" to listOf("voertuig", "car", "auto", "transport", "vervoer"),
        "bicycle" to listOf("fiets", "fietsen", "bike", "cycling", "wielrennen"),
        "motorcycle" to listOf("motor", "motorfiets", "scooter", "bike", "vehicle", "voertuig"),
        "airplane" to listOf("vliegtuig", "plane", "flight", "vlucht", "airport", "luchthaven", "travel", "reizen"),
        "train" to listOf("trein", "station", "rail", "travel", "reizen"),
        "bus" to listOf("bus", "transport", "vervoer"),
        "building" to listOf("gebouw", "gebouwen", "architecture", "architectuur", "city", "stad", "house", "huis"),
        "house" to listOf("huis", "home", "woning", "building", "gebouw"),
        "skyscraper" to listOf("wolkenkrabber", "city", "stad", "building", "gebouw", "skyline"),
        "bridge" to listOf("brug", "architecture", "city", "stad"),
        "city" to listOf("stad", "urban", "street", "straat", "building", "gebouw"),
        "street" to listOf("straat", "road", "weg", "city", "stad"),
        "sport" to listOf("sports", "sporten", "fitness", "gym", "football", "voetbal", "running", "hardlopen"),
        "soccer" to listOf("voetbal", "football", "sport", "ball", "bal"),
        "basketball" to listOf("basketbal", "sport", "ball"),
        "music" to listOf("muziek", "concert", "band", "festival", "instrument"),
        "concert" to listOf("concert", "festival", "music", "muziek", "stage", "podium"),
        "guitar" to listOf("gitaar", "music", "muziek", "instrument"),
        "piano" to listOf("piano", "music", "muziek", "instrument"),
        "wedding" to listOf("bruiloft", "trouwen", "huwelijk", "celebration", "feest", "party"),
        "party" to listOf("feest", "feestje", "celebration", "birthday", "verjaardag"),
        "birthday" to listOf("verjaardag", "feest", "party", "cake", "taart"),
        "christmas" to listOf("kerst", "kerstmis", "holiday", "feest", "winter"),
        "baby" to listOf("baby", "kind", "child", "kid", "toddler", "familie", "family"),
        "computer" to listOf("laptop", "pc", "desktop", "screen", "scherm", "tech", "work", "werk"),
        "laptop" to listOf("computer", "pc", "work", "werk", "tech"),
        "phone" to listOf("telefoon", "smartphone", "mobile", "tech"),
        "mobile phone" to listOf("phone", "telefoon", "smartphone", "tech"),
        "camera" to listOf("camera", "fotocamera", "lens", "tech"),
        "sunglasses" to listOf("zonnebril", "glasses", "bril", "summer", "zomer"),
        "backpack" to listOf("rugzak", "tas", "bag", "travel", "reizen"),
        "umbrella" to listOf("paraplu", "rain", "regen"),
        "book" to listOf("boek", "boeken", "reading", "lezen", "library", "bibliotheek"),
        "document" to listOf("document", "paper", "papier", "receipt", "bon", "scan", "text", "tekst"),
        "paper" to listOf("papier", "document", "receipt", "bon", "note", "notitie"),
        "watch" to listOf("horloge", "clock", "klok"),
        "shoes" to listOf("schoen", "schoenen", "sneaker", "sneakers", "shoe"),
        "shoe" to listOf("schoen", "schoenen", "sneaker", "sneakers", "shoes"),
        "furniture" to listOf("meubel", "meubels", "chair", "stoel", "table", "tafel", "sofa", "bank"),
        "table" to listOf("tafel", "desk", "bureau", "furniture"),
        "chair" to listOf("stoel", "furniture")
    )

    private val LABEL_TO_CATEGORY: Map<String, ObjectCategory> = mapOf(
        "monkey" to ObjectCategory.PETS,
        "gorilla" to ObjectCategory.PETS,
        "chimpanzee" to ObjectCategory.PETS,
        "orangutan" to ObjectCategory.PETS,
        "baboon" to ObjectCategory.PETS,
        "lemur" to ObjectCategory.PETS,
        "reptile" to ObjectCategory.PETS,
        "crocodile" to ObjectCategory.PETS,
        "snake" to ObjectCategory.PETS,
        "salamander" to ObjectCategory.PETS,
        "rodent" to ObjectCategory.PETS,
        "beaver" to ObjectCategory.PETS,
        "porcupine" to ObjectCategory.PETS,
        "marmot" to ObjectCategory.PETS,
        "wildcat" to ObjectCategory.PETS,
        "leopard" to ObjectCategory.PETS,
        "cheetah" to ObjectCategory.PETS,
        "jaguar" to ObjectCategory.PETS,
        "lynx" to ObjectCategory.PETS,
        "cougar" to ObjectCategory.PETS,
        "coyote" to ObjectCategory.PETS,
        "hyena" to ObjectCategory.PETS,
        "sealife" to ObjectCategory.PETS,
        "seal" to ObjectCategory.PETS,
        "jellyfish" to ObjectCategory.PETS,
        "coral" to ObjectCategory.PETS,
        "snail" to ObjectCategory.PETS,
        "crab" to ObjectCategory.PETS,
        "lobster" to ObjectCategory.PETS,
        "starfish" to ObjectCategory.PETS,
        "goldfish" to ObjectCategory.PETS,
        "stingray" to ObjectCategory.PETS,
        "clownfish" to ObjectCategory.PETS,
        "pufferfish" to ObjectCategory.PETS,
        "insect" to ObjectCategory.NATURE,
        "spider" to ObjectCategory.NATURE,
        "scorpion" to ObjectCategory.NATURE,
        "ladybug" to ObjectCategory.NATURE,
        "beetle" to ObjectCategory.NATURE,
        "bee" to ObjectCategory.NATURE,
        "ant" to ObjectCategory.NATURE,
        "grasshopper" to ObjectCategory.NATURE,
        "mantis" to ObjectCategory.NATURE,
        "dragonfly" to ObjectCategory.NATURE,
        "parrot" to ObjectCategory.PETS,
        "budgie" to ObjectCategory.PETS,
        "cockatiel" to ObjectCategory.PETS,
        "pigeon" to ObjectCategory.PETS,
        "crow" to ObjectCategory.PETS,
        "owl" to ObjectCategory.PETS,
        "eagle" to ObjectCategory.PETS,
        "flamingo" to ObjectCategory.PETS,
        "penguin" to ObjectCategory.PETS,
        "swan" to ObjectCategory.PETS,
        "duck" to ObjectCategory.PETS,
        "goose" to ObjectCategory.PETS,
        "stork" to ObjectCategory.PETS,
        "heron" to ObjectCategory.PETS,
        "pelican" to ObjectCategory.PETS,
        "ostrich" to ObjectCategory.PETS,
        "seagull" to ObjectCategory.PETS,
        "peacock" to ObjectCategory.PETS,
        "toucan" to ObjectCategory.PETS,
        "hummingbird" to ObjectCategory.PETS,
        "chicken" to ObjectCategory.PETS,
        "rooster" to ObjectCategory.PETS,
        "hippo" to ObjectCategory.PETS,
        "rhino" to ObjectCategory.PETS,
        "giraffe" to ObjectCategory.PETS,
        "deer" to ObjectCategory.PETS,
        "donkey" to ObjectCategory.PETS,
        "alpaca" to ObjectCategory.PETS,
        "raccoon" to ObjectCategory.PETS,
        "hedgehog" to ObjectCategory.PETS,
        "dolphin" to ObjectCategory.PETS,
        "octopus" to ObjectCategory.PETS,
        "antelope" to ObjectCategory.PETS,
        "camel" to ObjectCategory.PETS,
        "llama" to ObjectCategory.PETS,
        "kangaroo" to ObjectCategory.PETS,
        "koala" to ObjectCategory.PETS,
        "wombat" to ObjectCategory.PETS,
        "platypus" to ObjectCategory.PETS,
        "meerkat" to ObjectCategory.PETS,
        "ferret" to ObjectCategory.PETS,
        "otter" to ObjectCategory.PETS,
        "skunk" to ObjectCategory.PETS,
        "badger" to ObjectCategory.PETS,
        "sloth" to ObjectCategory.PETS,
        "red panda" to ObjectCategory.PETS,
        "dog" to ObjectCategory.PETS,
        "puppy" to ObjectCategory.PETS,
        "cat" to ObjectCategory.PETS,
        "kitten" to ObjectCategory.PETS,
        "pet" to ObjectCategory.PETS,
        "bird" to ObjectCategory.PETS,
        "horse" to ObjectCategory.PETS,
        "pig" to ObjectCategory.PETS,
        "cow" to ObjectCategory.PETS,
        "sheep" to ObjectCategory.PETS,
        "goat" to ObjectCategory.PETS,
        "fish" to ObjectCategory.PETS,
        "elephant" to ObjectCategory.PETS,
        "lion" to ObjectCategory.PETS,
        "tiger" to ObjectCategory.PETS,
        "zebra" to ObjectCategory.PETS,
        "panda" to ObjectCategory.PETS,
        "bear" to ObjectCategory.PETS,
        "fox" to ObjectCategory.PETS,
        "wolf" to ObjectCategory.PETS,
        "squirrel" to ObjectCategory.PETS,
        "rabbit" to ObjectCategory.PETS,
        "guinea pig" to ObjectCategory.PETS,
        "hamster" to ObjectCategory.PETS,
        "turtle" to ObjectCategory.PETS,
        "frog" to ObjectCategory.PETS,
        "lizard" to ObjectCategory.PETS,
        "whale" to ObjectCategory.PETS,
        "shark" to ObjectCategory.PETS,
        "animal" to ObjectCategory.PETS,
        "wildlife" to ObjectCategory.PETS,
        "food" to ObjectCategory.FOOD,
        "cuisine" to ObjectCategory.FOOD,
        "meal" to ObjectCategory.FOOD,
        "dish" to ObjectCategory.FOOD,
        "pizza" to ObjectCategory.FOOD,
        "burger" to ObjectCategory.FOOD,
        "ice cream" to ObjectCategory.FOOD,
        "cake" to ObjectCategory.FOOD,
        "dessert" to ObjectCategory.FOOD,
        "coffee" to ObjectCategory.FOOD,
        "wine" to ObjectCategory.FOOD,
        "beer" to ObjectCategory.FOOD,
        "drink" to ObjectCategory.FOOD,
        "beverage" to ObjectCategory.FOOD,
        "fruit" to ObjectCategory.FOOD,
        "vegetable" to ObjectCategory.FOOD,
        "baked goods" to ObjectCategory.FOOD,
        "fast food" to ObjectCategory.FOOD,
        "restaurant" to ObjectCategory.FOOD,
        "beach" to ObjectCategory.BEACH,
        "sea" to ObjectCategory.BEACH,
        "ocean" to ObjectCategory.BEACH,
        "coast" to ObjectCategory.BEACH,
        "lake" to ObjectCategory.BEACH,
        "river" to ObjectCategory.BEACH,
        "pool" to ObjectCategory.BEACH,
        "water" to ObjectCategory.BEACH,
        "boat" to ObjectCategory.BEACH,
        "mountain" to ObjectCategory.NATURE,
        "forest" to ObjectCategory.NATURE,
        "tree" to ObjectCategory.NATURE,
        "grass" to ObjectCategory.NATURE,
        "park" to ObjectCategory.NATURE,
        "landscape" to ObjectCategory.NATURE,
        "snow" to ObjectCategory.NATURE,
        "butterfly" to ObjectCategory.NATURE,
        "nature" to ObjectCategory.NATURE,
        "flower" to ObjectCategory.FLOWERS,
        "plant" to ObjectCategory.FLOWERS,
        "garden" to ObjectCategory.FLOWERS,
        "petal" to ObjectCategory.FLOWERS,
        "bouquet" to ObjectCategory.FLOWERS,
        "sky" to ObjectCategory.SKY,
        "cloud" to ObjectCategory.SKY,
        "sunset" to ObjectCategory.SKY,
        "sunrise" to ObjectCategory.SKY,
        "night" to ObjectCategory.SKY,
        "car" to ObjectCategory.VEHICLES,
        "vehicle" to ObjectCategory.VEHICLES,
        "bicycle" to ObjectCategory.VEHICLES,
        "motorcycle" to ObjectCategory.VEHICLES,
        "bus" to ObjectCategory.VEHICLES,
        "truck" to ObjectCategory.VEHICLES,
        "train" to ObjectCategory.TRAVEL,
        "airplane" to ObjectCategory.TRAVEL,
        "airport" to ObjectCategory.TRAVEL,
        "luggage" to ObjectCategory.TRAVEL,
        "backpack" to ObjectCategory.TRAVEL,
        "building" to ObjectCategory.ARCHITECTURE,
        "house" to ObjectCategory.ARCHITECTURE,
        "skyscraper" to ObjectCategory.ARCHITECTURE,
        "bridge" to ObjectCategory.ARCHITECTURE,
        "city" to ObjectCategory.ARCHITECTURE,
        "street" to ObjectCategory.ARCHITECTURE,
        "architecture" to ObjectCategory.ARCHITECTURE,
        "tower" to ObjectCategory.ARCHITECTURE,
        "sport" to ObjectCategory.SPORTS,
        "soccer" to ObjectCategory.SPORTS,
        "basketball" to ObjectCategory.SPORTS,
        "tennis" to ObjectCategory.SPORTS,
        "stadium" to ObjectCategory.SPORTS,
        "ball" to ObjectCategory.SPORTS,
        "music" to ObjectCategory.MUSIC,
        "concert" to ObjectCategory.MUSIC,
        "guitar" to ObjectCategory.MUSIC,
        "piano" to ObjectCategory.MUSIC,
        "musical instrument" to ObjectCategory.MUSIC,
        "wedding" to ObjectCategory.CELEBRATION,
        "party" to ObjectCategory.CELEBRATION,
        "birthday" to ObjectCategory.CELEBRATION,
        "christmas" to ObjectCategory.CELEBRATION,
        "fireworks" to ObjectCategory.CELEBRATION,
        "document" to ObjectCategory.DOCUMENTS,
        "paper" to ObjectCategory.DOCUMENTS,
        "book" to ObjectCategory.DOCUMENTS,
        "handwriting" to ObjectCategory.DOCUMENTS,
        "computer" to ObjectCategory.TECH,
        "laptop" to ObjectCategory.TECH,
        "phone" to ObjectCategory.TECH,
        "mobile phone" to ObjectCategory.TECH,
        "camera" to ObjectCategory.TECH,
        "electronics" to ObjectCategory.TECH,
        "keyboard" to ObjectCategory.TECH
    )

    fun filterUsefulLabels(rawLabels: List<Pair<String, Float>>, minConfidence: Float = 0.62f): List<String> {
        val cleaned = LinkedHashSet<String>()
        for ((text, conf) in rawLabels.sortedByDescending { it.second }) {
            if (conf < minConfidence) continue
            val trimmed = text.trim()
            if (trimmed.length < 2) continue
            val lower = trimmed.lowercase(Locale.US)
            if (lower in NOISY_GENERIC_LABELS) continue
            cleaned.add(trimmed)
            if (cleaned.size >= 8) break
        }
        return cleaned.toList()
    }

    fun categoryForLabel(label: String): ObjectCategory? {
        val lower = label.trim().lowercase(Locale.US)
        if (lower.isEmpty()) return null
        LABEL_TO_CATEGORY[lower]?.let { return it }
        for ((key, cat) in LABEL_TO_CATEGORY) {
            if (tokensMatch(lower, key) || (key.length == 3 && tokensMatch(lower, "${key}s"))) {
                return cat
            }
        }
        return null
    }

    /**
     * Merges zero-shot SigLIP 2 animal tags (covering 75 animals including 25+ absent from
     * ImageNet-1000 like Giraffe, Deer, Raccoon, Hedgehog, Dolphin, Pigeon, Seagull, Cow, Sheep,
     * Goat, Budgie, Cockatiel) into a photo's display tags. When no domestic pet was detected in
     * the photo and SigLIP 2 identifies a clear non-pet farm/wild animal (e.g., Pig, Cow, Deer,
     * Pigeon, Seagull, Bear), drops conflicting stale `"Dog"` / `"Cat"` / `"Pet Bird"` / `"Pet"`
     * tags from weaker upstream classifiers.
     */
    fun mergeSemanticAnimalLabels(
        currentLabels: List<String>,
        semanticAnimalTags: List<String>,
        hasDetectedPet: Boolean
    ): List<String> {
        if (semanticAnimalTags.isEmpty()) return currentLabels
        val hasClearNonPetAnimal = !hasDetectedPet && semanticAnimalTags.any {
            it.trim().lowercase(Locale.US) !in DOMESTIC_PET_SEMANTIC_TAGS
        }
        val stalePetTagsToDrop = if (hasClearNonPetAnimal) {
            setOf("dog", "cat", "pet bird", "pet")
        } else {
            emptySet()
        }
        val allOrdered = ArrayList<String>(semanticAnimalTags.size + currentLabels.size)
        val seen = HashSet<String>(16)
        for (tag in semanticAnimalTags) {
            val clean = tag.trim()
            if (clean.isEmpty()) continue
            if (seen.add(clean.lowercase(Locale.US))) {
                allOrdered.add(clean)
            }
        }
        for (raw in currentLabels) {
            val clean = raw.trim()
            if (clean.isEmpty()) continue
            val lower = clean.lowercase(Locale.US)
            if (lower in stalePetTagsToDrop) continue
            if (seen.add(lower)) {
                allOrdered.add(clean)
            }
        }
        if (allOrdered.size <= 8) return allOrdered

        // When exceeding the 8-tag cap, preserve confirmed domestic pet species + "Pet" tags
        // while keeping every tag in its original relative order (never evicting active pets!).
        val mustKeepIndices = HashSet<Int>(6)
        var semKept = 0
        for (idx in allOrdered.indices) {
            val lower = allOrdered[idx].lowercase(Locale.US)
            if (idx < semanticAnimalTags.size && semKept < 2) {
                mustKeepIndices.add(idx)
                semKept++
            } else if (hasDetectedPet && (lower == "pet" || lower in DOMESTIC_PET_SEMANTIC_TAGS)) {
                mustKeepIndices.add(idx)
            }
        }
        val out = ArrayList<String>(8)
        var nonProtectedBudget = (8 - mustKeepIndices.size).coerceAtLeast(0)
        for (idx in allOrdered.indices) {
            if (out.size >= 8) break
            val clean = allOrdered[idx]
            if (idx in mustKeepIndices) {
                out.add(clean)
            } else if (nonProtectedBudget > 0) {
                if (clean.equals("animal", ignoreCase = true) && allOrdered.size > 8) continue
                out.add(clean)
                nonProtectedBudget--
            }
        }
        return out
    }

    /**
     * Appends a pet's multi-crop detected breed or specific pet type (e.g. `"Golden Retriever"`,
     * `"Cockatiel"`, `"Budgie"`, `"Orange Tabby"`, `"Syrian Hamster"`) plus its bilingual English
     * and Dutch synonyms into a photo's `labelSearchTokens` without duplicating existing tokens.
     */
    fun appendSearchableBreedTokens(existingTokens: String, breedLabel: String): String {
        val cleanBreed = breedLabel.trim()
        if (cleanBreed.length < 2) return existingTokens
        val extraTokens = buildSearchTokens(listOf(cleanBreed))
        if (extraTokens.isBlank()) return existingTokens
        val existingSet = existingTokens.split(' ')
            .asSequence()
            .map { it.trim().lowercase(Locale.US) }
            .filter { it.isNotEmpty() }
            .toHashSet()
        val toAppend = ArrayList<String>(8)
        val breedLower = cleanBreed.lowercase(Locale.US)
        if (breedLower.contains(' ') && !existingTokens.lowercase(Locale.US).contains(breedLower)) {
            toAppend.add(breedLower)
        }
        for (tok in extraTokens.split(' ')) {
            val t = tok.trim().lowercase(Locale.US)
            if (t.isNotEmpty() && existingSet.add(t)) {
                toAppend.add(t)
            }
        }
        if (toAppend.isEmpty()) return existingTokens
        return if (existingTokens.isBlank()) {
            toAppend.joinToString(" ")
        } else {
            existingTokens.trimEnd() + " " + toAppend.joinToString(" ")
        }
    }

    private val DOMESTIC_PET_SEMANTIC_TAGS: Set<String> = setOf(
        "dog", "cat", "rabbit", "guinea pig", "hamster", "ferret", "parrot", "budgie", "cockatiel"
    )

    /**
     * Builds a normalized lowercase token string containing every detected label plus English
     * and Dutch synonyms and category keywords for instant O(1) search matching.
     */
    fun buildSearchTokens(labels: List<String>): String {
        if (labels.isEmpty()) return ""
        val tokens = LinkedHashSet<String>()
        for (raw in labels) {
            val lower = raw.trim().lowercase(Locale.US)
            if (lower.isBlank()) continue
            tokens.add(lower)
            SYNONYM_MAP[lower]?.forEach { tokens.add(it) }
            for (word in lower.split(' ')) {
                if (word.length >= 3) {
                    tokens.add(word)
                    // Never expand single-word "pig" synonyms when the full label is "guinea pig" (rodent/cavia).
                    if (word == "pig" && lower.contains("guinea pig")) continue
                    SYNONYM_MAP[word]?.forEach { tokens.add(it) }
                }
            }
            categoryForLabel(raw)?.let { cat ->
                tokens.add(cat.displayName.lowercase(Locale.US))
                tokens.add(cat.key)
            }
        }
        return tokens.joinToString(" ")
    }
}
