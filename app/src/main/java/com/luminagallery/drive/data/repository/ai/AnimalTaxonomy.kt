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
        269..280 to Group.WILD_CANINE,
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
        341..355 to Group.HOOFED,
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
        val sportsHelmetMass: Float = 0f
    ) {
        fun massOf(group: Group): Float = masses[group] ?: 0f
        val primateMass: Float get() = massOf(Group.PRIMATE)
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
        var infant = 0f
        for (i in INFANT_CUE_INDICES) if (i < probs.size) infant += probs[i]

        val sorted = masses.entries.sortedByDescending { it.value }
        val top = sorted.getOrNull(0)
        val second = sorted.getOrNull(1)?.value ?: 0f
        val birdMass = masses[Group.BIRD] ?: 0f
        var parrot = 0f
        for (i in PARROT_INDICES) if (i < probs.size) parrot += probs[i]
        return Analysis(
            masses = masses,
            animalMass = animal,
            humanCueMass = human,
            fakeFaceMass = fake,
            inanimateObjectMass = inanimate,
            dominant = top?.key,
            dominantMass = top?.value ?: 0f,
            runnerUpMass = second,
            parrotShareOfBirds = if (birdMass > 0f) parrot / birdMass else 0f,
            dominantTopIndex = top?.key?.let { bestIndex[it] } ?: -1,
            infantCueMass = infant,
            sportsHelmetMass = sportsHelmet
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
        if (a.runnerUpMass > 0f && a.dominantMass < a.runnerUpMass * minLeadRatio) return null
        return g
    }

    /** Display labels for a photo's animal content (empty when nothing is confidently an animal). */
    fun displayLabels(a: Analysis): List<String> {
        val group = confidentGroup(a)
        if (group == null) {
            // Clearly an animal but ambiguous species: only the safe generic tag.
            return if (a.animalMass >= 0.70f) listOf("Animal") else emptyList()
        }
        val out = ArrayList<String>(3)
        if (group == Group.BIRD && a.parrotShareOfBirds >= 0.55f) out.add("Parrot")
        out.add(group.displayLabel)
        group.extraLabels.forEach { if (it !in out) out.add(it) }
        if (group == Group.DOG || group == Group.CAT) out.add("Pet")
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
            (yoloPersonScore >= 0.24f || (neuralFaceConfidence >= 0.70f && crop.dominantMass < 0.45f))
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
            deferGroupAnimalToJury -> 0.40f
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
        "cat", "kitten", "feline" -> Group.CAT
        "bird", "parrot", "duck", "chicken", "owl", "eagle", "penguin", "swan", "goose", "seabird" -> Group.BIRD
        "monkey", "primate", "ape" -> Group.PRIMATE
        "horse" -> Group.HORSE
        "fish" -> Group.FISH
        "butterfly" -> Group.BUTTERFLY
        "insect", "bee", "spider" -> Group.INSECT
        "bear" -> Group.BEAR
        "rabbit", "bunny", "hare", "rabbits and hares" -> Group.RABBIT
        "rodent", "guinea pig", "cavy", "hamster" -> Group.RODENT
        "turtle", "reptile", "lizard", "snake" -> Group.REPTILE
        else -> null
    }

    /** Generic ML Kit animal labels that need *some* animal evidence from ImageNet. */
    val GENERIC_ANIMAL_LABELS: Set<String> = setOf("pet", "animal", "wildlife", "mammal", "zoo", "vertebrate")
}
