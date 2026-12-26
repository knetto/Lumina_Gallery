package com.luminagallery.drive.data.repository.ai

/**
 * Probability-mass based animal understanding on top of the ImageNet-1000 softmax.
 *
 * Why: the old logic looked at single top-5 class names. A monkey face spreads its probability
 * over many look-alike classes ("affenpinscher" 0.24, "Brabancon griffon" 0.18, "macaque" 0.15,
 * "titi" 0.11 ...). Any one of those passing a threshold put monkeys under Dogs / Birds and, because
 * no single primate class was confident enough, let them through into People.
 *
 * Here every ImageNet class index belongs to one taxonomic group and we sum the whole softmax per
 * group. A label is only assigned when its group clearly dominates the others, and primates get
 * their own group (so they can be found as "monkey" / "aap" and vetoed from People).
 */
object AnimalTaxonomy {

    enum class Group(val displayLabel: String, val extraLabels: List<String> = emptyList()) {
        PRIMATE("Monkey"),
        DOG("Dog"),
        WILD_CANINE("Wolf", listOf("Animal")),
        FOX("Fox", listOf("Animal")),
        CAT("Cat"),
        BIG_CAT("Wildcat", listOf("Animal")),
        BEAR("Bear", listOf("Animal")),
        PANDA("Panda", listOf("Animal")),
        BIRD("Bird"),
        FISH("Fish"),
        REPTILE("Reptile", listOf("Animal")),
        AMPHIBIAN("Frog", listOf("Animal")),
        INSECT("Insect", listOf("Nature")),
        BUTTERFLY("Butterfly", listOf("Nature")),
        SEA_LIFE("Sealife", listOf("Animal")),
        MARINE_MAMMAL("Whale", listOf("Animal")),
        RABBIT("Rabbit", listOf("Animal")),
        RODENT("Rodent", listOf("Animal")),
        HORSE("Horse", listOf("Animal")),
        ZEBRA("Zebra", listOf("Animal")),
        PIG("Pig", listOf("Animal")),
        HOOFED("Animal"),
        ELEPHANT("Elephant", listOf("Animal")),
        SMALL_MAMMAL("Animal")
    }

    /** Inclusive ImageNet-1k index ranges (standard synset order) per group. */
    private val RANGES: List<Pair<IntRange, Group>> = listOf(
        0..6 to Group.FISH,
        7..24 to Group.BIRD,
        25..32 to Group.AMPHIBIAN,
        33..68 to Group.REPTILE,
        69..79 to Group.INSECT,
        80..100 to Group.BIRD,
        101..101 to Group.ELEPHANT,
        102..106 to Group.SMALL_MAMMAL,
        107..126 to Group.SEA_LIFE,
        127..146 to Group.BIRD,
        147..150 to Group.MARINE_MAMMAL,
        151..268 to Group.DOG,
        269..276 to Group.WILD_CANINE,
        277..280 to Group.FOX,
        281..285 to Group.CAT,
        286..293 to Group.BIG_CAT,
        294..297 to Group.BEAR,
        298..299 to Group.SMALL_MAMMAL,
        300..320 to Group.INSECT,
        321..326 to Group.BUTTERFLY,
        327..329 to Group.SEA_LIFE,
        330..332 to Group.RABBIT,
        333..338 to Group.RODENT,
        339..339 to Group.HORSE,
        340..340 to Group.ZEBRA,
        341..343 to Group.PIG,
        344..355 to Group.HOOFED,
        356..364 to Group.SMALL_MAMMAL,
        365..384 to Group.PRIMATE,
        385..386 to Group.ELEPHANT,
        387..387 to Group.SMALL_MAMMAL,
        388..388 to Group.PANDA,
        389..397 to Group.FISH
    )

    private val GROUP_BY_INDEX: Array<Group?> = arrayOfNulls<Group>(1000).also { table ->
        for ((range, group) in RANGES) for (i in range) table[i] = group
    }

    /** Parrots inside the BIRD group (African grey, macaw, cockatoo, lorikeet). */
    private val PARROT_INDICES = 87..90

    /**
     * Fine-grained animal subgroups mapped by ImageNet-1k index -> display label.
     * Used AFTER a coarse [Group] wins with confidence to attach the exact species/type
     * (e.g. Lion, Tiger, Cow, Sheep, Goat, Camel, Llama, Hippo, Penguin, Flamingo, Owl,
     * Duck, Turtle, Snake, Crocodile, Otter, Kangaroo, Koala, Squirrel, Seal, Shark, Crab,
     * Jellyfish, Spider, Bee, Gorilla, Lemur) whenever that subgroup holds >= 55% of its group mass.
     */
    private val SUBGROUP_SPECS: List<Pair<Group, List<Pair<String, IntArray>>>> = listOf(
        Group.BIRD to listOf(
            "Parrot" to intArrayOf(87, 88, 89, 90),
            "Chicken" to intArrayOf(7, 8),
            "Ostrich" to intArrayOf(9),
            "Eagle" to intArrayOf(21, 22, 23),
            "Owl" to intArrayOf(24),
            "Peacock" to intArrayOf(84),
            "Hummingbird" to intArrayOf(94),
            "Toucan" to intArrayOf(96),
            "Duck" to intArrayOf(97, 98),
            "Goose" to intArrayOf(99),
            "Swan" to intArrayOf(100),
            "Stork" to intArrayOf(127, 128),
            "Flamingo" to intArrayOf(130),
            "Heron" to intArrayOf(131, 132, 133, 134),
            "Pelican" to intArrayOf(144),
            "Penguin" to intArrayOf(145),
            "Seagull" to intArrayOf(146)
        ),
        Group.HOOFED to listOf(
            "Hippo" to intArrayOf(344),
            "Cow" to intArrayOf(345, 346, 347),
            "Sheep" to intArrayOf(348, 349),
            "Goat" to intArrayOf(350),
            "Antelope" to intArrayOf(351, 352, 353),
            "Camel" to intArrayOf(354),
            "Llama" to intArrayOf(355)
        ),
        Group.BIG_CAT to listOf(
            "Cougar" to intArrayOf(286),
            "Lynx" to intArrayOf(287),
            "Leopard" to intArrayOf(288, 289),
            "Jaguar" to intArrayOf(290),
            "Lion" to intArrayOf(291),
            "Tiger" to intArrayOf(292),
            "Cheetah" to intArrayOf(293)
        ),
        Group.WILD_CANINE to listOf(
            "Wolf" to intArrayOf(269, 270, 271),
            "Coyote" to intArrayOf(272),
            "Hyena" to intArrayOf(276)
        ),
        Group.REPTILE to listOf(
            "Turtle" to intArrayOf(33, 34, 35, 36, 37),
            "Lizard" to intArrayOf(38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48),
            "Crocodile" to intArrayOf(49, 50),
            "Snake" to intArrayOf(52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68)
        ),
        Group.RODENT to listOf(
            "Hamster" to intArrayOf(333),
            "Porcupine" to intArrayOf(334),
            "Squirrel" to intArrayOf(335),
            "Marmot" to intArrayOf(336),
            "Beaver" to intArrayOf(337),
            "Guinea Pig" to intArrayOf(338)
        ),
        Group.SMALL_MAMMAL to listOf(
            "Platypus" to intArrayOf(103),
            "Kangaroo" to intArrayOf(104),
            "Koala" to intArrayOf(105),
            "Wombat" to intArrayOf(106),
            "Meerkat" to intArrayOf(299),
            "Ferret" to intArrayOf(356, 357, 358, 359),
            "Otter" to intArrayOf(360),
            "Skunk" to intArrayOf(361),
            "Badger" to intArrayOf(362),
            "Sloth" to intArrayOf(364),
            "Red Panda" to intArrayOf(387)
        ),
        Group.MARINE_MAMMAL to listOf(
            "Whale" to intArrayOf(147, 148),
            "Seal" to intArrayOf(150)
        ),
        Group.SEA_LIFE to listOf(
            "Jellyfish" to intArrayOf(107),
            "Coral" to intArrayOf(108, 109),
            "Snail" to intArrayOf(113, 114),
            "Crab" to intArrayOf(118, 119, 120, 121, 125),
            "Lobster" to intArrayOf(122, 123, 124),
            "Starfish" to intArrayOf(327)
        ),
        Group.FISH to listOf(
            "Goldfish" to intArrayOf(1),
            "Shark" to intArrayOf(2, 3, 4),
            "Stingray" to intArrayOf(5, 6),
            "Clownfish" to intArrayOf(393),
            "Pufferfish" to intArrayOf(397)
        ),
        Group.INSECT to listOf(
            "Scorpion" to intArrayOf(71),
            "Spider" to intArrayOf(72, 73, 74, 75, 76, 77),
            "Ladybug" to intArrayOf(301),
            "Beetle" to intArrayOf(300, 302, 303, 304, 305, 306),
            "Bee" to intArrayOf(309),
            "Ant" to intArrayOf(310),
            "Grasshopper" to intArrayOf(311, 312),
            "Mantis" to intArrayOf(315),
            "Dragonfly" to intArrayOf(319, 320)
        ),
        Group.AMPHIBIAN to listOf(
            "Salamander" to intArrayOf(25, 26, 27, 28, 29),
            "Frog" to intArrayOf(30, 31, 32)
        ),
        Group.PRIMATE to listOf(
            "Orangutan" to intArrayOf(365),
            "Gorilla" to intArrayOf(366),
            "Chimpanzee" to intArrayOf(367),
            "Baboon" to intArrayOf(372),
            "Lemur" to intArrayOf(383, 384)
        )
    )

    private val SUBGROUP_MAP: Map<Group, List<Pair<String, IntArray>>> = SUBGROUP_SPECS.toMap()

    /**
     * ImageNet classes that only ever show up on real people: clothing, accessories, make-up,
     * headwear, uniforms worn by people. Used as the "human evidence" counterweight on face crops.
     */
    private val HUMAN_CUE_INDICES: IntArray = intArrayOf(
        399, 400, 411, 419, 445, 452, 457, 459, 474, 501, 515, 518, 552, 560, 568, 570, 578,
        584, 585, 608, 610, 614, 617, 629, 638, 639, 643, 652, 655, 667, 678, 691, 697, 735,
        796, 808, 824, 834, 836, 837, 841, 842 /* swimming trunks */, 869, 887, 903, 906, 981, 982, 983,
        433 /* bathing cap */, 443 /* bib */, 529 /* diaper */, 793 /* shower cap */
    )

    /**
     * Toys, figurines, sculptures, masks, helmets, pottery, 3D printers, screens, and mechanical
     * pareidolia classes in ImageNet-1000 that frequently trigger false human face detections
     * (e.g. 3D-printed busts, action figures, plush toys, statues, mugs, car grilles).
     */
    private val FAKE_FACE_INDICES: IntArray = intArrayOf(
        417 /* balloon */,
        458 /* brass */,
        461 /* breastplate */,
        470 /* candle */,
        504 /* coffee mug */,
        518 /* crash helmet */,
        524 /* cuirass */,
        560 /* football helmet */,
        562 /* fountain */,
        570 /* gasmask */,
        572 /* goblet */,
        581 /* grille */,
        604 /* hourglass */,
        607 /* jack-o'-lantern */,
        611 /* jigsaw puzzle */,
        619 /* lampshade */,
        640 /* manhole cover */,
        643 /* mask */,
        649 /* megalith */,
        682 /* obelisk */,
        691 /* oxygen mask */,
        708 /* pedestal */,
        715 /* pickelhaube */,
        719 /* piggy bank */,
        723 /* pinwheel */,
        725 /* pitcher */,
        738 /* pot */,
        739 /* potter's wheel */,
        742 /* printer */,
        787 /* shield */,
        796 /* ski mask */,
        832 /* stupa */,
        846 /* table lamp */,
        849 /* teapot */,
        850 /* teddy */,
        863 /* totem pole */,
        865 /* toyshop */,
        873 /* triumphal arch */,
        883 /* vase */,
        917 /* comic book */,
        921 /* book jacket */
    )

    /**
     * ImageNet classes specific to infants & toddlers (`bassinet`, `bib`, `cradle`, `crib`,
     * `diaper`, `nipple`). Used purely as a corroborating age-band signal so babies get youth-safe
     * grouping thresholds instead of collapsing into one generic baby hub.
     */
    private val INFANT_CUE_INDICES: IntArray = intArrayOf(
        431 /* bassinet */,
        443 /* bib */,
        516 /* cradle */,
        520 /* crib */,
        529 /* diaper */,
        680 /* nipple */
    )

    private val HUMAN_CUE_SET: BooleanArray = BooleanArray(1000).also { arr ->
        for (idx in HUMAN_CUE_INDICES) {
            if (idx in arr.indices) arr[idx] = true
        }
        // Remove mask/helmet overlaps from human credit so masks/helmets count as fake faces, not bare human cues
        arr[518] = false
        arr[560] = false
        arr[570] = false
        arr[643] = false
        arr[691] = false
        arr[796] = false
    }

    fun groupOf(index: Int): Group? = GROUP_BY_INDEX.getOrNull(index)

    data class Analysis(
        val masses: Map<Group, Float>,
        val animalMass: Float,
        val humanCueMass: Float,
        val fakeFaceMass: Float,
        val inanimateObjectMass: Float = 0f,
        val dominant: Group?,
        val dominantMass: Float,
        val runnerUpMass: Float,
        val parrotShareOfBirds: Float,
        /** Most likely specific class index inside the dominant group (for search, e.g. "macaque"). */
        val dominantTopIndex: Int,
        /** Summed probability across ImageNet infant-gear classes (`bib`, `diaper`, `crib`, etc.). */
        val infantCueMass: Float = 0f,
        /** Summed probability across ImageNet sports/motorcycle helmet classes (`518`, `560`). */
        val sportsHelmetMass: Float = 0f,
        /** Specific subgroup label inside [dominant] when that subgroup holds >= 55% of group mass. */
        val dominantSubLabel: String? = null,
        /** Raw ImageNet probability for class 719 (`piggy bank`). */
        val piggyBankProb: Float = 0f,
        /** Summed ImageNet probability across statue/figurine/toy classes (`458, 562, 708, 719, 850, 863, 865`). */
        val statueOrToyMass: Float = 0f
    ) {
        fun massOf(group: Group): Float = masses[group] ?: 0f
        val primateMass: Float get() = massOf(Group.PRIMATE)
        val pigMass: Float get() = massOf(Group.PIG)
        val hoofedOrPigMass: Float get() = massOf(Group.HOOFED) + massOf(Group.PIG)
        val wildCanineOrFoxMass: Float get() = massOf(Group.WILD_CANINE) + massOf(Group.FOX)
    }

    fun analyze(probs: FloatArray): Analysis {
        val masses = HashMap<Group, Float>()
        val bestIndex = HashMap<Group, Int>()
        var animal = 0f
        var inanimate = 0f
        val limit = minOf(probs.size, GROUP_BY_INDEX.size)
        for (i in 0 until limit) {
            val p = probs[i]
            if (p <= 0f) continue
            val g = GROUP_BY_INDEX[i]
            if (g != null) {
                masses[g] = (masses[g] ?: 0f) + p
                animal += p
                val prevBest = bestIndex[g]
                if (prevBest == null || probs[prevBest] < p) bestIndex[g] = i
            } else if (!HUMAN_CUE_SET[i]) {
                inanimate += p
            }
        }
        var human = 0f
        for (i in HUMAN_CUE_SET.indices) {
            if (HUMAN_CUE_SET[i] && i < probs.size) human += probs[i]
        }
        var fake = 0f
        for (i in FAKE_FACE_INDICES) if (i < probs.size) fake += probs[i]
        val sportsHelmet = (if (518 < probs.size) probs[518].coerceAtLeast(0f) else 0f) +
            (if (560 < probs.size) probs[560].coerceAtLeast(0f) else 0f)
        val piggyBank = if (719 < probs.size) probs[719].coerceAtLeast(0f) else 0f
        var statueOrToy = 0f
        for (i in STATUE_OR_TOY_INDICES) if (i < probs.size) statueOrToy += probs[i].coerceAtLeast(0f)
        var infant = 0f
        for (i in INFANT_CUE_INDICES) if (i < probs.size) infant += probs[i]

        val sorted = masses.entries.sortedByDescending { it.value }
        val top = sorted.getOrNull(0)
        val second = sorted.getOrNull(1)?.value ?: 0f
        val birdMass = masses[Group.BIRD] ?: 0f
        var parrot = 0f
        for (i in PARROT_INDICES) if (i < probs.size) parrot += probs[i]
        val domGroup = top?.key
        val domMass = top?.value ?: 0f
        var bestSubLabel: String? = null
        if (domGroup != null && domMass > 0f) {
            val subgroups = SUBGROUP_MAP[domGroup]
            if (subgroups != null) {
                var topSubMass = 0f
                var topSubName: String? = null
                for ((subName, indices) in subgroups) {
                    var m = 0f
                    for (idx in indices) if (idx < probs.size && probs[idx] > 0f) m += probs[idx]
                    if (m > topSubMass) {
                        topSubMass = m
                        topSubName = subName
                    }
                }
                if (topSubName != null && topSubMass >= domMass * 0.55f) {
                    bestSubLabel = topSubName
                }
            }
        }
        return Analysis(
            masses = masses,
            animalMass = animal,
            humanCueMass = human,
            fakeFaceMass = fake,
            inanimateObjectMass = inanimate,
            dominant = domGroup,
            dominantMass = domMass,
            runnerUpMass = second,
            parrotShareOfBirds = if (birdMass > 0f) parrot / birdMass else 0f,
            dominantTopIndex = domGroup?.let { bestIndex[it] } ?: -1,
            infantCueMass = infant,
            sportsHelmetMass = sportsHelmet,
            dominantSubLabel = bestSubLabel,
            piggyBankProb = piggyBank,
            statueOrToyMass = statueOrToy
        )
    }

    /**
     * The confidently recognised animal group of a whole photo, or null.
     * Requires the group to hold real probability mass AND clearly beat every other animal group,
     * so look-alikes (monkey vs dog vs bird) never get a wrong label.
     */
    fun confidentGroup(a: Analysis, minMass: Float = 0.40f, minLeadRatio: Float = 1.5f): Group? {
        val g = a.dominant ?: return null
        if (a.dominantMass < minMass) return null
        // 118 ImageNet dog breeds vs only 3 pig classes: require a stronger lead when pig/livestock mass is present.
        val effectiveLead = if (g == Group.DOG && (a.pigMass >= 0.12f || a.hoofedOrPigMass >= 0.18f)) {
            maxOf(minLeadRatio, 2.5f)
        } else {
            minLeadRatio
        }
        if (a.runnerUpMass > 0f && a.dominantMass < a.runnerUpMass * effectiveLead) return null
        return g
    }

    /** Display labels for a photo's animal content (empty when nothing is confidently an animal). */
    fun displayLabels(a: Analysis): List<String> {
        val group = confidentGroup(a)
        if (group == null) {
            // Clearly an animal but ambiguous species: only the safe generic tag.
            return if (a.animalMass >= 0.70f) listOf("Animal") else emptyList()
        }
        val out = ArrayList<String>(4)
        val sub = a.dominantSubLabel
        // Replace misleading coarse defaults when a distinct sub-animal clearly dominates
        // (e.g. sea lion -> "Seal" instead of "Whale", salamander instead of "Frog", hyena/coyote instead of "Wolf").
        val replacesCoarseLabel = (group == Group.MARINE_MAMMAL && sub == "Seal") ||
            (group == Group.AMPHIBIAN && sub == "Salamander") ||
            (group == Group.WILD_CANINE && (sub == "Coyote" || sub == "Hyena"))
        if (sub != null) {
            out.add(sub)
        } else if (group == Group.BIRD && a.parrotShareOfBirds >= 0.55f) {
            out.add("Parrot")
        }
        if (!replacesCoarseLabel && group.displayLabel !in out) {
            out.add(group.displayLabel)
        }
        group.extraLabels.forEach { if (it !in out) out.add(it) }
        if (group == Group.DOG || group == Group.CAT || sub == "Guinea Pig" || sub == "Hamster") {
            if ("Pet" !in out) out.add("Pet")
        }
        return out
    }

    /**
     * People-section veto for a candidate face crop (plus the whole photo for context).
     * Returns true when the "face" belongs to an animal, toy or statue rather than a person.
     *
     * Optional [mlKitHumanConfidence] (from ML Kit portrait cues like Person/Face/Smile/Forehead/Hair)
     * prevents close-up bare human faces (which have no clothing/accessories for ImageNet-1k's
     * limited human classes) from being falsely rejected by weak stray animal scores.
     */
    fun isNonHumanFace(
        crop: Analysis,
        wholePhoto: Analysis?,
        mlKitHumanConfidence: Float = 0f,
        hasMlKitCropLabels: Boolean = false,
        isConfirmedHumanGroupScene: Boolean = false,
        neuralFaceConfidence: Float = 0f,
        yoloPersonScore: Float = -1f,
        deferAmbiguousToJury: Boolean = false
    ): Boolean {
        val mlKitBoost = if (mlKitHumanConfidence >= 0.50f) mlKitHumanConfidence * 0.40f else 0f
        val neuralBoost = if (neuralFaceConfidence >= 0.68f) neuralFaceConfidence * 0.36f else 0f
        val semanticHumanEvidence = maxOf(crop.humanCueMass, mlKitBoost)
        val humanEvidence = maxOf(semanticHumanEvidence, neuralBoost)
        val yoloSawNoPerson = yoloPersonScore in 0f..0.44f
        val yoloConfirmedPerson = yoloPersonScore >= 0.55f

        // Monkeys / apes are by far the most common false positive for a human face detector,
        // EXCEPT EfficientNet-Lite2 can emit biased 0.15..0.40 primate mass on real darker-skinned
        // humans AND smears 0.50..0.80 noisy animal mass across 398 animal classes on tiny 18-34px
        // group faces! When SigLIP 2 Jury is active on a non-animal confirmed human group photo,
        // defer ambiguous crops to SigLIP 2's REAL_HUMAN >= 0.72 backstop instead of hard-dropping!
        val wholePhotoIsNonAnimal = wholePhoto != null &&
            wholePhoto.animalMass < 0.25f &&
            wholePhoto.primateMass < 0.10f
        val deferGroupAnimalToJury = deferAmbiguousToJury &&
            isConfirmedHumanGroupScene &&
            wholePhotoIsNonAnimal &&
            (yoloPersonScore >= 0.24f || neuralFaceConfidence >= 0.64f)
        val groupPrimateConflictWithoutJury = !deferAmbiguousToJury &&
            isConfirmedHumanGroupScene &&
            wholePhoto != null &&
            wholePhoto.animalMass < 0.12f &&
            wholePhoto.primateMass < 0.04f &&
            crop.primateMass >= 0.10f &&
            crop.primateMass >= crop.animalMass * 0.65f &&
            crop.fakeFaceMass < 0.10f &&
            neuralFaceConfidence >= 0.76f &&
            yoloPersonScore >= 0.24f

        val minPrimateVeto = when {
            deferAmbiguousToJury && yoloPersonScore >= 0.65f && neuralFaceConfidence >= 0.72f -> 0.65f
            deferGroupAnimalToJury -> 0.78f
            groupPrimateConflictWithoutJury -> 0.78f
            else -> 0.10f
        }
        if (crop.primateMass >= minPrimateVeto && crop.primateMass > humanEvidence * 0.8f) return true
        // Any clearly animal crop (dogs, cats, birds ... summed over all breeds / species).
        val confirmedStandingHuman = yoloPersonScore >= 0.62f && neuralFaceConfidence >= 0.78f
        val minAnimalMass = when {
            deferGroupAnimalToJury && (crop.dominantMass < 0.55f || yoloPersonScore >= 0.45f) -> 0.85f
            deferGroupAnimalToJury -> 0.65f
            groupPrimateConflictWithoutJury -> 0.85f
            confirmedStandingHuman -> 0.45f
            else -> 0.30f
        }
        if (crop.animalMass >= minAnimalMass && crop.animalMass > humanEvidence * 1.5f) return true
        if (yoloSawNoPerson && !deferGroupAnimalToJury && !groupPrimateConflictWithoutJury &&
            crop.animalMass >= 0.22f && crop.animalMass > semanticHumanEvidence * 1.3f
        ) return true
        // Toys, 3D-printed busts, sculptures, figurines, masks, helmets, pottery, screens, car grilles:
        // when YOLO + SCRFD or a confirmed human group confirm a living athlete wearing a football/crash
        // helmet AND SigLIP 2 Jury is active, exclude sports helmets from pre-Jury hard veto!
        val allowSportsHelmetDeferral = deferAmbiguousToJury &&
            (yoloPersonScore >= 0.45f || isConfirmedHumanGroupScene) &&
            neuralFaceConfidence >= 0.58f
        val effectiveFakeFaceMass = if (allowSportsHelmetDeferral) {
            (crop.fakeFaceMass - crop.sportsHelmetMass).coerceAtLeast(0f)
        } else {
            crop.fakeFaceMass
        }
        val minFakeFaceVeto = if (deferAmbiguousToJury && yoloPersonScore >= 0.55f && neuralFaceConfidence >= 0.68f) {
            0.65f
        } else {
            0.22f
        }
        if (effectiveFakeFaceMass >= minFakeFaceVeto && effectiveFakeFaceMass > humanEvidence) return true
        if (yoloSawNoPerson && effectiveFakeFaceMass >= 0.18f && effectiveFakeFaceMass > semanticHumanEvidence) return true
        // Purely inanimate object crop where ML Kit ran and saw zero strong human portrait cues
        // (or saw zero labels at all on a dim/monochrome object while YOLOv8n-seg confirmed no person!).
        if (!isConfirmedHumanGroupScene &&
            mlKitHumanConfidence < 0.48f && crop.humanCueMass < 0.12f
        ) {
            if (hasMlKitCropLabels && neuralFaceConfidence < 0.76f && crop.inanimateObjectMass >= 0.62f) return true
            if (yoloSawNoPerson && crop.inanimateObjectMass >= 0.62f) return true
        }
        if (wholePhoto != null) {
            // A photo that is overwhelmingly a monkey: faces inside it are the monkey's.
            if (wholePhoto.primateMass >= 0.45f && crop.animalMass >= 0.05f &&
                semanticHumanEvidence < 0.18f && !yoloConfirmedPerson
            ) return true
            // Pet/animal close-up (e.g. dim cat/dog photo): evaluate against SEMANTIC human evidence
            // rather than geometry-only neuralBoost so a cat's eyes/nose/mouth never bypass this veto!
            if (wholePhoto.animalMass >= 0.65f && crop.animalMass >= 0.14f &&
                semanticHumanEvidence < 0.22f && !yoloConfirmedPerson
            ) return true
            if (yoloSawNoPerson && wholePhoto.animalMass >= 0.58f && crop.animalMass >= 0.08f &&
                semanticHumanEvidence < 0.20f
            ) return true
            // Photo dominated by a statue, giant plush/balloon (e.g. Totoro), toy, or 3D print:
            // ONLY veto a face inside it when the face crop itself lacks human cues or leans fake/animal
            // so a real person posing beside a giant plush/statue is NEVER discarded!
            val cropLooksNonHuman = crop.fakeFaceMass >= 0.10f ||
                crop.animalMass >= 0.10f ||
                (hasMlKitCropLabels && mlKitHumanConfidence < 0.48f)
            if (wholePhoto.fakeFaceMass >= 0.35f && semanticHumanEvidence < 0.22f && !yoloConfirmedPerson && cropLooksNonHuman) {
                return true
            }
        }
        return false
    }

    /** ML Kit label text -> taxonomy group, used to cross-check ML Kit's scene labels. */
    fun groupForMlKitLabel(lower: String): Group? = when (lower) {
        "dog", "puppy", "dog breed", "canine" -> Group.DOG
        "wolf", "coyote", "hyena", "dingo" -> Group.WILD_CANINE
        "fox" -> Group.FOX
        "cat", "kitten", "feline" -> Group.CAT
        "lion", "tiger", "leopard", "cheetah", "jaguar", "cougar", "lynx", "panther", "big cat" -> Group.BIG_CAT
        "bird", "parrot", "macaw", "cockatoo", "parakeet", "budgie", "cockatiel", "lovebird",
        "duck", "chicken", "rooster", "hen", "owl", "eagle", "hawk", "falcon", "penguin",
        "swan", "goose", "seabird", "seagull", "gull", "pigeon", "dove", "crow", "sparrow",
        "robin", "flamingo", "peacock", "toucan", "pelican", "heron", "stork", "ostrich", "hummingbird" -> Group.BIRD
        "monkey", "primate", "ape", "gorilla", "chimpanzee", "orangutan", "baboon", "lemur" -> Group.PRIMATE
        "horse", "pony" -> Group.HORSE
        "zebra" -> Group.ZEBRA
        "elephant" -> Group.ELEPHANT
        "pig", "hog", "swine", "boar", "wild boar", "warthog", "piglet",
        "sow", "suidae", "peccary", "miniature pig", "pot-bellied pig", "feral pig" -> Group.PIG
        "cow", "cattle", "bull", "ox", "sheep", "lamb", "goat", "deer", "antelope", "bison",
        "buffalo", "camel", "llama", "alpaca", "hippo", "hippopotamus",
        "donkey", "mule", "bovine", "dairy cow", "calf" -> Group.HOOFED
        "fish", "shark", "goldfish", "stingray" -> Group.FISH
        "whale", "dolphin", "seal", "sea lion" -> Group.MARINE_MAMMAL
        "crab", "lobster", "jellyfish", "starfish", "snail", "coral", "octopus" -> Group.SEA_LIFE
        "butterfly" -> Group.BUTTERFLY
        "insect", "bee", "spider", "ladybug", "dragonfly", "ant", "beetle", "scorpion" -> Group.INSECT
        "bear" -> Group.BEAR
        "panda" -> Group.PANDA
        "rabbit", "bunny", "hare", "rabbits and hares" -> Group.RABBIT
        "rodent", "guinea pig", "cavy", "hamster", "squirrel", "beaver", "porcupine", "marmot" -> Group.RODENT
        "kangaroo", "koala", "otter", "ferret", "hedgehog", "raccoon", "skunk", "badger", "sloth", "meerkat" -> Group.SMALL_MAMMAL
        "frog", "toad", "salamander", "amphibian" -> Group.AMPHIBIAN
        "turtle", "tortoise", "reptile", "lizard", "iguana", "gecko", "chameleon", "crocodile", "alligator", "snake" -> Group.REPTILE
        else -> null
    }

    private val STATUE_OR_TOY_INDICES = intArrayOf(458, 562, 708, 719, 850, 863, 865)

    /** Generic ML Kit animal labels that need *some* animal evidence from ImageNet. */
    val GENERIC_ANIMAL_LABELS: Set<String> = setOf("pet", "animal", "wildlife", "mammal", "zoo", "vertebrate")
}
