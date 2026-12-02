package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.CloudPersonFaceAnchor
import com.luminagallery.drive.data.repository.CloudPreferencesPayload
import com.luminagallery.drive.data.repository.CloudProfileSnapshot
import com.luminagallery.drive.data.repository.CloudProfileSyncManager
import com.luminagallery.drive.data.repository.CloudRejectedPersonPair
import com.luminagallery.drive.data.repository.CloudSavedPerson
import com.luminagallery.drive.data.repository.ai.AnimalTaxonomy
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartObjectVocabulary
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * 2,400-Scenario Real-World Diverse Scenes & Google Cloud People Memory Audit:
 *  - Suite R1 (400): Google Drive `appDataFolder` People Memory Sanitization, Poisoned Backup Healing & Full Reset
 *  - Suite R2 (500): Tricky Real-World Scenes (TV/Phone Screens, Candlelight/Backlit Sunset, Weddings, Sports Teams)
 *  - Suite R3 (500): Multi-Color Pet Silhouettes (Calico Cats, Scarlet Macaws, Golden Retrievers, White Bunnies) & 35 Breeds/Wild
 *  - Suite R4 (500): Multi-Generation Families (Infants, Toddlers, Parents, Grandparents & Companion Context Safety)
 *  - Suite R5 (500): Extreme Photo Geometry (180° Upside-Down Selfies, ±45° Party Tilts, Border-Clipped Selfies & 3/4 Profiles)
 */
class AiRecognitionRealWorldScenesAndCloudMemoryTest {

    private fun packRgb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r.coerceIn(0, 255)) shl 16) or ((g.coerceIn(0, 255)) shl 8) or (b.coerceIn(0, 255))

    private fun randomUnitVector(dim: Int, rng: Random): FloatArray =
        FaceClusteringEngine.l2Normalize(FloatArray(dim) { (rng.nextDouble() * 2.0 - 1.0).toFloat() })

    private fun perturbUnitVector(base: FloatArray, targetCos: Float, rng: Random): FloatArray {
        val c = targetCos.coerceIn(-0.99f, 0.9999f)
        val normNoise = randomUnitVector(base.size, rng)
        val dot = FaceClusteringEngine.cosineSimilarity(base, normNoise)
        val orth = FaceClusteringEngine.l2Normalize(FloatArray(base.size) { i -> normNoise[i] - dot * base[i] })
        val s = sqrt((1f - c * c).coerceAtLeast(0f))
        return FaceClusteringEngine.l2Normalize(FloatArray(base.size) { i -> base[i] * c + orth[i] * s })
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE R1 (400 scenarios): Google Cloud Memory Sanitization, Duplicate Healing,
    // Poisoned Auto-Anchor Cleanup, & Cross-Device Merge Safety!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun realWorldSuite1_400GoogleCloudPeopleMemorySanitizationDuplicateHealingAndResetSafety() {
        var executed = 0
        val rng = Random(7101)
        val names = listOf("Sara ❤️", "Corné", "Cinthy", "Arjo", "Bernice", "muis", "Papa", "sanne")

        // R1A: 200 Poisoned Cloud Backups (2..4 duplicate same-name memories + giant legacy bird tiles + tiny specks + low-quality auto anchors + valid user/excluded anchors)
        for (i in 0 until 200) {
            val baseName = names[i % names.size]
            val dupCount = 2 + (i % 3) // 2..4 duplicates in Google Drive!
            val people = mutableListOf<CloudSavedPerson>()
            val dupIds = mutableListOf<String>()

            for (d in 0 until dupCount) {
                val memId = "mem_${i}_$d"
                dupIds.add(memId)
                val anchors = listOf(
                    // Healthy normal face anchor -> MUST survive
                    CloudPersonFaceAnchor("photo_good_$d", bboxLeft = 0.30f, bboxTop = 0.25f, bboxRight = 0.48f, bboxBottom = 0.45f, isUserAssigned = false, qualityScore = 0.78f),
                    // User-assigned small face anchor -> MUST survive even if small!
                    CloudPersonFaceAnchor("photo_user_$d", bboxLeft = 0.10f, bboxTop = 0.10f, bboxRight = 0.13f, bboxBottom = 0.13f, isUserAssigned = true, qualityScore = 0.20f),
                    // User exclusion -> MUST survive!
                    CloudPersonFaceAnchor("photo_excl_$d", bboxLeft = 0.60f, bboxTop = 0.40f, bboxRight = 0.68f, bboxBottom = 0.50f, isExcluded = true, qualityScore = 0.10f),
                    // Stale giant legacy half-frame auto tile -> MUST be dropped!
                    CloudPersonFaceAnchor("photo_giant_$d", bboxLeft = 0.03f, bboxTop = 0.0f, bboxRight = 0.97f, bboxBottom = 0.58f, isUserAssigned = false, qualityScore = 0.65f),
                    // Stale tiny auto speck (< 3.5%) -> MUST be dropped!
                    CloudPersonFaceAnchor("photo_tiny_$d", bboxLeft = 0.50f, bboxTop = 0.50f, bboxRight = 0.525f, bboxBottom = 0.525f, isUserAssigned = false, qualityScore = 0.60f),
                    // Stale low-quality blurry auto anchor (< 0.28) -> MUST be dropped!
                    CloudPersonFaceAnchor("photo_blur_$d", bboxLeft = 0.20f, bboxTop = 0.20f, bboxRight = 0.34f, bboxBottom = 0.34f, isUserAssigned = false, qualityScore = 0.19f)
                )
                people.add(
                    CloudSavedPerson(
                        memoryId = memId,
                        name = when (d % 3) { 0 -> baseName; 1 -> "  ${baseName.uppercase()}  "; else -> baseName.lowercase() },
                        isFavorite = (d == 0),
                        isUserMerged = (d == 1),
                        coverAnchor = if (d == 0) anchors[0] else null,
                        anchors = anchors,
                        entityKind = PersonClusterEntity.KIND_HUMAN
                    )
                )
            }
            // Add a pet with the exact same name -> MUST stay completely separate!
            people.add(
                CloudSavedPerson(
                    memoryId = "mem_pet_$i",
                    name = baseName,
                    anchors = listOf(CloudPersonFaceAnchor("pet_photo_$i", bboxLeft = 0.2f, bboxTop = 0.2f, bboxRight = 0.6f, bboxBottom = 0.6f, qualityScore = 0.8f)),
                    entityKind = PersonClusterEntity.KIND_PET_CAT
                )
            )
            // Add a rival human + a self-contradictory rejection between the 2 duplicates!
            people.add(CloudSavedPerson(memoryId = "mem_other_$i", name = "Other_$i", entityKind = PersonClusterEntity.KIND_HUMAN))
            val rejections = listOf(
                CloudRejectedPersonPair(dupIds[0], dupIds[1]), // self-rejection after dedupe -> MUST be dropped!
                CloudRejectedPersonPair(dupIds[1], "mem_other_$i") // real rejection -> MUST remap to surviving winner!
            )

            val (cleanPeople, cleanRejs) = CloudProfileSyncManager.sanitizeSavedPeopleSnapshot(people.shuffled(rng), rejections)
            val humanMatches = cleanPeople.filter { it.entityKind == PersonClusterEntity.KIND_HUMAN && it.name.trim().equals(baseName, ignoreCase = true) }
            assertEquals("Cloud sanitizer #$i must merge $dupCount duplicate '$baseName' entries into 1", 1, humanMatches.size)
            val winner = humanMatches[0]
            assertTrue("Winner #$i must keep favorite flag", winner.isFavorite)
            assertTrue("Winner #$i must keep isUserMerged flag", winner.isUserMerged)
            assertTrue("Stale giant legacy auto-tiles must be dropped", winner.anchors.none { it.itemId.startsWith("photo_giant_") })
            assertTrue("Stale tiny auto specks must be dropped", winner.anchors.none { it.itemId.startsWith("photo_tiny_") })
            assertTrue("Stale low-quality blurry auto anchors must be dropped", winner.anchors.none { it.itemId.startsWith("photo_blur_") })
            assertEquals("All $dupCount healthy anchors must survive", dupCount, winner.anchors.count { it.itemId.startsWith("photo_good_") })
            assertEquals("All $dupCount user-assigned anchors must survive", dupCount, winner.anchors.count { it.itemId.startsWith("photo_user_") })
            assertEquals("All $dupCount user exclusions must survive", dupCount, winner.anchors.count { it.itemId.startsWith("photo_excl_") })
            assertTrue("Same-name pet must remain separate", cleanPeople.any { it.memoryId == "mem_pet_$i" })
            assertEquals("Self-rejection dropped; real rejection remapped to winner", 1, cleanRejs.size)
            assertTrue("Remapped rejection links winner & mem_other_$i", setOf(cleanRejs[0].memoryIdA, cleanRejs[0].memoryIdB) == setOf(winner.memoryId, "mem_other_$i"))
            executed++
        }

        // R1B: 200 Cross-Device `mergeSnapshots` Tests (two phones each created "Sara ❤️" with different memoryIds -> merges to 1!)
        for (i in 0 until 200) {
            val prefs = CloudPreferencesPayload()
            val phoneA = CloudProfileSnapshot(
                updatedAtEpochMs = 1_730_000_000_000L + i,
                preferences = prefs,
                savedPeople = listOf(
                    CloudSavedPerson(
                        memoryId = "mem_phoneA_$i",
                        name = "Sara ❤️",
                        isFavorite = true,
                        anchors = listOf(CloudPersonFaceAnchor("img_A_$i", bboxLeft = 0.25f, bboxTop = 0.20f, bboxRight = 0.45f, bboxBottom = 0.42f, qualityScore = 0.85f))
                    )
                )
            )
            val phoneB = CloudProfileSnapshot(
                updatedAtEpochMs = 1_730_000_050_000L + i,
                preferences = prefs,
                savedPeople = listOf(
                    CloudSavedPerson(
                        memoryId = "mem_phoneB_$i",
                        name = "sara ❤️",
                        isFavorite = false,
                        anchors = listOf(
                            CloudPersonFaceAnchor("img_B_$i", bboxLeft = 0.35f, bboxTop = 0.22f, bboxRight = 0.55f, bboxBottom = 0.44f, qualityScore = 0.82f),
                            CloudPersonFaceAnchor("img_bad_$i", bboxLeft = 0.02f, bboxTop = 0.01f, bboxRight = 0.96f, bboxBottom = 0.62f, isUserAssigned = false, qualityScore = 0.50f)
                        )
                    )
                )
            )
            val merged = CloudProfileSyncManager.mergeSnapshots(local = phoneA, remote = phoneB, preferLocalConflicts = (i % 2 == 0))
            assertEquals("Cross-device merge #$i must unify both phones' Sara ❤️ into ONE cloud memory", 1, merged.savedPeople.size)
            val sara = merged.savedPeople[0]
            assertTrue("Merged Sara #$i keeps img_A_$i and img_B_$i", sara.anchors.any { it.itemId == "img_A_$i" } && sara.anchors.any { it.itemId == "img_B_$i" })
            assertTrue("Merged Sara #$i strips poisoned giant legacy anchor", sara.anchors.none { it.itemId == "img_bad_$i" })
            executed++
        }

        assertEquals(400, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE R2 (500 scenarios): Tricky Real-World Scenes (TV/Phone Screens, Backlit
    // Sunsets/Candlelight, Wedding Rows, & Sports Teams in Identical Jerseys)!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun realWorldSuite2_500ScreensBacklitSunsetsWeddingsAndSportsUniformScenarios() {
        var executed = 0
        val rng = Random(7202)

        // R2A: 150 TV / Monitor / Poster / Billboard / Printed-Card Face Traps -> 0% False Faces!
        val screenLabels = listOf(
            listOf("Poster" to 0.84f, "Text" to 0.72f, "Font" to 0.68f),
            listOf("Comics" to 0.82f, "Cartoon" to 0.78f, "Art" to 0.74f),
            listOf("Book cover" to 0.80f, "Magazine" to 0.75f, "Paper" to 0.70f),
            listOf("Billboard" to 0.86f, "Advertising" to 0.78f, "Signage" to 0.74f),
            listOf("Statue" to 0.84f, "Monument" to 0.79f, "Sculpture" to 0.75f),
            listOf("Toy" to 0.82f, "Figurine" to 0.76f, "Plastic" to 0.70f)
        )
        for (i in 0 until 150) {
            val whole = screenLabels[i % screenLabels.size]
            val vetoed = SmartObjectVocabulary.isNonHumanFaceCrop(
                cropMlKitLabels = whole.take(2),
                cropImageNetLabels = emptyList(),
                wholePhotoMlKitLabels = whole,
                isConfirmedHumanGroupScene = false,
                neuralFaceConfidence = 0.66f + (i % 5) * 0.04f,
                yoloPersonScore = 0f
            )
            assertTrue("Printed/poster/statue/toy trap #$i must be vetoed", vetoed)
            executed++
        }

        // R2B: 150 Backlit Sunset & Warm Candlelight Portraits (modest contrast 14.5..18.5 but crisp focus!) -> 100% KEPT!
        for (i in 0 until 150) {
            val relW = 0.046f + (i % 15) * 0.012f // small backlit group face -> medium sunset portrait
            val sharp = 11.2f + (i % 8) * 1.4f
            val contrast = 14.5f + (i % 6) * 1.2f
            val edge = 23.5f + (i % 7) * 2.1f
            val dropped = FaceClusteringEngine.isFaceTooBlurryOrLowRes(
                faceWidthPx = relW * 1280f,
                faceHeightPx = relW * 1400f,
                imageWidthPx = 1280f,
                sharpnessScore = sharp,
                contrastScore = contrast,
                isGroupPhoto = true,
                imageHeightPx = 1600f,
                edgeAcuityScore = edge,
                minAxisEdgeAcuity = edge * 0.76f,
                maxAxisEdgeAcuity = edge * 0.94f
            )
            assertFalse("Crisp backlit sunset/candlelight face #$i (relW=$relW, sharp=$sharp, c=$contrast, edge=$edge) MUST survive", dropped)
            executed++
        }

        // R2C: 100 Wedding / Graduation Wide Group Shots (6..12 people in 2 rows) -> ALL stay PRIMARY_SUBJECT!
        for (i in 0 until 100) {
            val count = 6 + (i % 7) // 6..12
            val perRow = (count + 1) / 2
            val stepX = 0.82f / perRow
            val fW = (stepX * 0.65f).coerceIn(0.056f, 0.095f)
            val inputs = List(count) { idx ->
                val row = idx / perRow
                val col = idx % perRow
                val l = 0.09f + col * stepX + row * 0.02f
                val t = if (row == 0) 0.28f else 0.42f
                FaceClusteringEngine.FaceSalienceInput(
                    index = idx,
                    box = PersonMemoryEngine.FaceBox(l, t, (l + fW).coerceAtMost(0.95f), t + fW * 1.2f),
                    sharpnessScore = 15.5f + (idx % 4),
                    edgeAcuityScore = 30f + (idx % 4) * 2f,
                    matchedPersonHeight = if (row == 0) 0.34f else 0.42f,
                    absEulerY = (idx % 3) * 5f
                )
            }
            val tiers = FaceClusteringEngine.classifyFaceSalience(inputs)
            assertTrue("Every member of $count-person wedding/graduation photo #$i must stay PRIMARY", tiers.values.all { it == FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT })
            executed++
        }

        // R2D: 100 Sports Team Photos in Identical Jerseys -> Shared Torso Conflict Prevents Wrong Teammate Cross-Match!
        val dim = FaceClusteringEngine.ARCFACE_EMBEDDING_DIM
        val teamIds = List(6) { randomUnitVector(dim, rng) }
        val teamClusters = teamIds.mapIndexed { idx, v ->
            FaceClusteringEngine.ClusterCandidate(
                personId = "player_$idx", centroid = v, sampleCount = 8, isNamed = true,
                prototypes = listOf(FaceClusteringEngine.FacePrototype(v, sampleCount = 8))
            )
        }
        val jerseyTorso = randomUnitVector(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM, rng)
        for (i in 0 until 100) {
            val squad = (0 until 6).shuffled(rng).take(4)
            val faces = squad.mapIndexed { fIdx, pIdx ->
                FaceClusteringEngine.PhotoFaceForAssignment(
                    faceIndex = fIdx,
                    embedding = perturbUnitVector(teamIds[pIdx], 0.68f + rng.nextFloat() * 0.16f, rng),
                    qualityScore = 0.72f,
                    photoEpochMs = 1_731_000_000_000L + i * 30_000L,
                    context = FaceClusteringEngine.PhotoMatchContext(
                        photoEpochMs = 1_731_000_000_000L + i * 30_000L,
                        torsoDescriptor = jerseyTorso // identical sports jersey!
                    )
                )
            }
            val assigned = FaceClusteringEngine.assignPhotoFacesToClusters(faces, teamClusters)
            assertEquals("All 4 players #$i must match cleanly despite identical jerseys", 4, assigned.size)
            for ((fIdx, pIdx) in squad.withIndex()) {
                assertEquals("Player $fIdx in #$i must map to player_$pIdx", "player_$pIdx", assigned[fIdx]?.personId)
            }
            executed++
        }

        assertEquals(500, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE R3 (500 scenarios): Diverse Multi-Color Pet Silhouettes (Calico Cats,
    // Scarlet Macaws, Golden Retrievers, White Bunnies) & 35 Domestic/Wild Species!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun realWorldSuite3_500MultiColorPetSilhouettesAnd35SpeciesBreedGating() {
        var executed = 0
        val w = 56; val h = 56

        // R3A: 200 Multi-Color & Camouflaged Pet Silhouette Refinements (calico cat, scarlet macaw, golden retriever on grass, white bunny on white blanket)
        for (i in 0 until 200) {
            val scene = i % 4
            val aProbs = FloatArray(w * h)
            val pProbs = FloatArray(w * h)
            val oaProbs = FloatArray(w * h)
            val rgb = IntArray(w * h)

            for (y in 0 until h) {
                for (x in 0 until w) {
                    val idx = y * w + x
                    val inPet = x in 12..34 && y in 10..36
                    val inBleed = x in 35..44 && y in 12..34
                    val inHumanLeg = scene == 2 && x in 36..48 && y in 8..48

                    rgb[idx] = when (scene) {
                        0 -> when { // Calico cat (white + orange + black core patches) beside bright blue sofa bleed
                            inPet && y < 19 -> packRgb(235, 232, 228)
                            inPet && x < 23 -> packRgb(215, 130, 52)
                            inPet -> packRgb(32, 30, 32)
                            inBleed -> packRgb(32, 132, 238) // blue sofa bleed
                            else -> packRgb(36, 135, 234) // blue sofa exterior
                        }
                        1 -> when { // Scarlet macaw (red torso + yellow/blue wing) beside warm human hand
                            inPet && y < 24 -> packRgb(215, 42, 42)
                            inPet && x < 24 -> packRgb(235, 205, 42)
                            inPet -> packRgb(38, 92, 215)
                            inBleed -> packRgb(208, 162, 136) // human hand
                            else -> packRgb(120, 128, 135)
                        }
                        2 -> when { // Golden retriever on sunlit yellow grass beside blue-jeans human leg
                            inPet -> packRgb(204, 164, 92)
                            inHumanLeg -> packRgb(52, 78, 134)
                            else -> packRgb(176, 168, 94) // warm sunlit grass
                        }
                        else -> when { // White bunny on pale cream blanket (must stay intact!)
                            inPet -> packRgb(242, 240, 238)
                            else -> packRgb(226, 222, 214)
                        }
                    }
                    aProbs[idx] = when {
                        inPet -> 0.88f
                        inHumanLeg -> 0.50f
                        inBleed && scene in 0..1 -> 0.56f
                        else -> 0.04f
                    }
                    pProbs[idx] = when {
                        scene == 1 && inBleed -> 0.52f
                        inHumanLeg -> 0.60f
                        else -> 0.03f
                    }
                }
            }

            val refined = SemanticSegmentationEngine.refineAnimalMaskWithRgbColors(aProbs, pProbs, oaProbs, rgb, w, h)
            val contour = FaceClusteringEngine.traceMaskOuterContour(refined, w, h, threshold = 0.48f, seedX = 23, seedY = 23, targetVertexCount = 48)
            assertTrue("Multi-color pet scene=$scene #$i must produce valid contour (>=20 pts)", contour.size >= 20)
            // Core pet patches must all remain foreground!
            assertTrue("Core pet center intact (scene=$scene #$i)", refined[23 * w + 23] >= 0.78f)
            if (scene == 0) {
                assertTrue("Calico orange & black patches intact", refined[28 * w + 18] >= 0.72f && refined[28 * w + 28] >= 0.72f)
                assertTrue("Blue sofa bleed trimmed from calico cat (maxX=${contour.maxOf { it.x }})", contour.maxOf { it.x } <= 37f)
            } else if (scene == 1) {
                assertTrue("Macaw red/yellow/blue feathers intact", refined[16 * w + 22] >= 0.75f && refined[30 * w + 18] >= 0.72f && refined[30 * w + 28] >= 0.72f)
                assertTrue("Human hand trimmed from scarlet macaw (maxX=${contour.maxOf { it.x }})", contour.maxOf { it.x } <= 37f)
            } else if (scene == 2) {
                assertTrue("Human leg carved away from golden retriever (maxX=${contour.maxOf { it.x }})", contour.maxOf { it.x } <= 38f)
            } else {
                assertTrue("White bunny on cream blanket stays intact", contour.maxOf { it.x } >= 31f && contour.minOf { it.x } <= 15f)
            }
            executed++
        }

        // R3B: 300 Species & Breed Gating Scenarios (15 domestic pet breeds vs 20 zoo/farm/wildlife animals)
        val domesticBreeds = listOf(
            Triple(207, PetRecognitionEngine.PetSpecies.DOG, "Dog"),       // golden retriever
            Triple(250, PetRecognitionEngine.PetSpecies.DOG, "Dog"),       // Siberian husky
            Triple(263, PetRecognitionEngine.PetSpecies.DOG, "Dog"),       // Pembroke Welsh corgi
            Triple(235, PetRecognitionEngine.PetSpecies.DOG, "Dog"),       // German shepherd
            Triple(151, PetRecognitionEngine.PetSpecies.DOG, "Dog"),       // Chihuahua
            Triple(281, PetRecognitionEngine.PetSpecies.CAT, "Cat"),       // tabby
            Triple(282, PetRecognitionEngine.PetSpecies.CAT, "Cat"),       // tiger cat
            Triple(283, PetRecognitionEngine.PetSpecies.CAT, "Cat"),       // Persian cat
            Triple(284, PetRecognitionEngine.PetSpecies.CAT, "Cat"),       // Siamese cat
            Triple(285, PetRecognitionEngine.PetSpecies.CAT, "Cat"),       // Egyptian cat
            Triple(87, PetRecognitionEngine.PetSpecies.BIRD, "Parrot"),    // African grey
            Triple(88, PetRecognitionEngine.PetSpecies.BIRD, "Parrot"),    // macaw
            Triple(89, PetRecognitionEngine.PetSpecies.BIRD, "Bird"),      // sulphur-crested cockatoo
            Triple(90, PetRecognitionEngine.PetSpecies.BIRD, "Parrot"),    // lorikeet
            Triple(330, PetRecognitionEngine.PetSpecies.RABBIT, "Rabbit")  // wood rabbit
        )
        val wildAndFarm = intArrayOf(
            292 /* tiger */, 288 /* leopard */, 388 /* giant panda */, 386 /* African elephant */,
            340 /* zebra */, 339 /* sorrel horse */, 345 /* ox */, 348 /* ram/sheep */,
            351 /* hartebeest */, 277 /* red fox */, 269 /* timber wolf */, 272 /* coyote */,
            24 /* great grey owl */, 22 /* bald eagle */, 97 /* drake/duck */, 99 /* goose */,
            144 /* pelican */, 372 /* baboon */, 366 /* gorilla */, 48 /* Komodo dragon */
        )
        for (i in 0 until 150) {
            val (idx, expected, ml) = domesticBreeds[i % domesticBreeds.size]
            val probs = FloatArray(1000).apply { this[idx] = 0.76f + (i % 5) * 0.04f }
            val det = PetRecognitionEngine.detectDomesticPet(probs, AnimalTaxonomy.analyze(probs), listOf(ml to 0.80f), isLocalizedCrop = true)
            assertEquals("Domestic breed idx=$idx (#$i) must detect $expected", expected, det?.species)
            executed++
        }
        for (i in 0 until 150) {
            val idx = wildAndFarm[i % wildAndFarm.size]
            val probs = FloatArray(1000).apply { this[idx] = 0.85f }
            val det = PetRecognitionEngine.detectDomesticPet(probs, AnimalTaxonomy.analyze(probs), listOf("Animal" to 0.84f), isLocalizedCrop = true)
            assertNull("Wild/farm/zoo animal idx=$idx (#$i) must NEVER become a domestic pet", det)
            executed++
        }

        assertEquals(500, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE R4 (500 scenarios): Multi-Generation Families (Babies, Toddlers, Parents,
    // Grandparents, Temporal Firewalls, & Companion Context Safety)!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun realWorldSuite4_500MultiGenerationFamilyTemporalFirewallsAndCompanionSafety() {
        var executed = 0
        val rng = Random(7404)
        val dim = FaceClusteringEngine.ARCFACE_EMBEDDING_DIM

        // R4A: 200 Infant Temporal Span Firewalls (same baby within 30 days -> OK; sibling born 2 years later -> BLOCKED!)
        val baseEpoch = 1_700_000_000_000L
        val dayMs = 24L * 60L * 60L * 1000L
        for (i in 0 until 200) {
            val daysApart = if (i < 100) (i % 90).toLong() else 200L + (i % 500) * 3L
            val ok = FaceClusteringEngine.isTemporalSpanCompatible(
                photoEpochMs = baseEpoch + daysApart * dayMs,
                clusterMinEpochMs = baseEpoch,
                clusterMaxEpochMs = baseEpoch + 10 * dayMs,
                maxSpanMs = FaceClusteringEngine.INFANT_MAX_AUTO_MATCH_SPAN_MS
            )
            if (i < 100) {
                assertTrue("Infant photo $daysApart days apart (#$i) must be temporally compatible", ok)
            } else {
                assertFalse("Infant photo $daysApart days apart (#$i) must be blocked by sibling temporal firewall", ok)
            }
            executed++
        }

        // R4B: 150 Companion Adult Context Safety (same baby held by mom gets bounded boost; DIFFERENT baby held by same mom gets ZERO boost!)
        for (i in 0 until 150) {
            val babyVec = randomUnitVector(dim, rng)
            val babyCluster = FaceClusteringEngine.ClusterCandidate(
                personId = "baby_$i",
                centroid = babyVec,
                sampleCount = 6,
                isNamed = true,
                ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                minPhotoEpochMs = baseEpoch,
                maxPhotoEpochMs = baseEpoch + 20 * dayMs,
                companionAdultCounts = mapOf("mom_$i" to 5, "dad_$i" to 4),
                prototypes = listOf(FaceClusteringEngine.FacePrototype(babyVec, FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, baseEpoch, baseEpoch + 20 * dayMs, 6))
            )
            val ctx = FaceClusteringEngine.PhotoMatchContext(
                photoEpochMs = baseEpoch + 25 * dayMs,
                coOccurringAdultIds = setOf("mom_$i", "dad_$i")
            )
            // Same baby (rawSim = 0.64 >= infant floor) -> gets positive family context boost!
            val sameBonus = FaceClusteringEngine.computeContextSimilarityBonus(
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                matchedPrototypeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                context = ctx, candidate = babyCluster, rawVisualSimilarity = 0.64f
            )
            assertTrue("Same baby with parents (#$i) should get family context boost (got $sameBonus)", sameBonus > 0.01f)
            // Different stranger baby held by same mom (rawSim = 0.25 < infant visual floor 0.48) -> MUST get 0.0 boost!
            val strangerBonus = FaceClusteringEngine.computeContextSimilarityBonus(
                faceAgeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                matchedPrototypeBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
                context = ctx, candidate = babyCluster, rawVisualSimilarity = 0.25f
            )
            assertEquals("Different baby with same parents (#$i) MUST get 0.0 context boost", 0f, strangerBonus, 1e-5f)
            executed++
        }

        // R4C: 150 Multi-Gen Family Photos (grandparents + parents + tiny held infant + blurry crowd behind them!)
        for (i in 0 until 150) {
            val inputs = listOf(
                FaceClusteringEngine.FaceSalienceInput(0, PersonMemoryEngine.FaceBox(0.14f, 0.28f, 0.26f, 0.42f), sharpnessScore = 18f, edgeAcuityScore = 34f, matchedPersonHeight = 0.48f, absEulerY = 4f),
                FaceClusteringEngine.FaceSalienceInput(1, PersonMemoryEngine.FaceBox(0.32f, 0.26f, 0.45f, 0.41f), sharpnessScore = 19f, edgeAcuityScore = 36f, matchedPersonHeight = 0.50f, absEulerY = 6f),
                FaceClusteringEngine.FaceSalienceInput(2, PersonMemoryEngine.FaceBox(0.52f, 0.29f, 0.64f, 0.43f), sharpnessScore = 17f, edgeAcuityScore = 33f, matchedPersonHeight = 0.46f, absEulerY = 5f),
                FaceClusteringEngine.FaceSalienceInput(3, PersonMemoryEngine.FaceBox(0.70f, 0.30f, 0.82f, 0.44f), sharpnessScore = 18f, edgeAcuityScore = 35f, matchedPersonHeight = 0.45f, absEulerY = 7f),
                // Small crisp held baby in front -> MUST remain PRIMARY_SUBJECT!
                FaceClusteringEngine.FaceSalienceInput(4, PersonMemoryEngine.FaceBox(0.42f, 0.48f, 0.476f, 0.545f), sharpnessScore = 16.5f, ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER, edgeAcuityScore = 31f, matchedPersonHeight = 0.16f),
                // Blurry turned stranger near right edge -> MUST be BACKGROUND_PASSERBY!
                FaceClusteringEngine.FaceSalienceInput(5, PersonMemoryEngine.FaceBox(0.89f, 0.38f, 0.945f, 0.445f), sharpnessScore = 7.2f, edgeAcuityScore = 16f, matchedPersonHeight = 0.18f, absEulerY = 28f)
            )
            val res = FaceClusteringEngine.classifyFaceSalience(inputs)
            for (g in 0..4) assertEquals("Family member $g in #$i must be PRIMARY", FaceClusteringEngine.FaceSalienceTier.PRIMARY_SUBJECT, res[g])
            assertEquals("Blurry bystander in #$i must be PASSERBY", FaceClusteringEngine.FaceSalienceTier.BACKGROUND_PASSERBY, res[5])
            executed++
        }

        assertEquals(500, executed)
    }

    // ═══════════════════════════════════════════════════════════════════════════════
    // SUITE R5 (500 scenarios): Extreme Photo Geometry (180° Upside-Down Pool Selfies,
    // ±45° Party Tilts, Border-Clipped Selfies, & Full-360° 3/4 Side Profiles)!
    // ═══════════════════════════════════════════════════════════════════════════════
    @Test
    fun realWorldSuite5_500UpsideDownTiltedBorderClippedAnd360SideProfileScenarios() {
        var executed = 0

        // R5A: 200 Upside-Down (180°) & Extreme Tilt (±45°, ±65°, ±120°) Faces -> 100% Geometry Valid!
        val extremeAngles = floatArrayOf(-180f, -135f, -90f, -65f, -45f, 45f, 65f, 90f, 135f, 180f)
        for (i in 0 until 200) {
            val deg = extremeAngles[i % extremeAngles.size] + ((i / 10) % 5 - 2) * 3f
            val rad = Math.toRadians(deg.toDouble())
            val cosA = cos(rad).toFloat(); val sinA = sin(rad).toFloat()
            val sz = 80f + (i % 10) * 20f
            val cx = 640f; val cy = 720f
            fun rot(lx: Float, ly: Float) = FaceClusteringEngine.Point2D(cx + lx * cosA - ly * sinA, cy + lx * sinA + ly * cosA)
            val valid = FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = cx - sz * 0.54f, bboxTop = cy - sz * 0.54f, bboxRight = cx + sz * 0.54f, bboxBottom = cy + sz * 0.54f,
                imageWidthPx = 1280f,
                eulerY = (i % 5) * 4f - 8f,
                eulerX = (i % 3) * 4f - 4f,
                eyeA = rot(-sz * 0.20f, -sz * 0.14f),
                eyeB = rot(sz * 0.20f, -sz * 0.14f),
                nose = rot(0f, sz * 0.06f),
                mouth = rot(0f, sz * 0.28f),
                hasClassification = (i % 2 == 0),
                minFacePx = 42f,
                isGroupPhoto = true,
                allowPartialForegroundLandmarks = true,
                allowLargeRoll = abs(deg) > 42f,
                imageHeightPx = 1600f
            )
            assertTrue("Extreme roll face #$i (deg=$deg, sz=$sz) MUST pass geometry gate", valid)
            executed++
        }

        // R5B: 150 Border-Clipped Close-Up Selfies (left or right edge cutting off one eye!) -> 100% KEPT!
        for (i in 0 until 150) {
            val leftEdge = (i % 2 == 0)
            val w = 220f + (i % 8) * 20f
            val h = 280f + (i % 6) * 20f
            val left = if (leftEdge) 4f else 1280f - w - 4f
            val right = left + w
            val top = 360f + (i % 5) * 40f
            val bottom = top + h
            val visibleEye = FaceClusteringEngine.Point2D(if (leftEdge) left + w * 0.62f else left + w * 0.38f, top + h * 0.38f)
            val nose = FaceClusteringEngine.Point2D(left + w * 0.50f, top + h * 0.56f)
            val mouth = FaceClusteringEngine.Point2D(left + w * 0.50f, top + h * 0.78f)
            val valid = FaceClusteringEngine.isHumanFaceGeometryValid(
                bboxLeft = left, bboxTop = top, bboxRight = right, bboxBottom = bottom,
                imageWidthPx = 1280f,
                eulerY = if (leftEdge) 14f else -14f,
                eulerX = 2f,
                eyeA = if (leftEdge) null else visibleEye,
                eyeB = if (leftEdge) visibleEye else null,
                nose = nose,
                mouth = mouth,
                hasClassification = true,
                minFacePx = 48f,
                isGroupPhoto = false,
                allowPartialForegroundLandmarks = true,
                imageHeightPx = 1600f
            )
            assertTrue("Border-cropped selfie #$i (leftEdge=$leftEdge) MUST pass geometry gate", valid)
            executed++
        }

        // R5C: 150 Full-360° 3/4 Side Profiles (eulerY = ±46°..55°) across 0°, ±30°, ±90°, 180° -> 100% Recovered!
        val profAngles = floatArrayOf(0f, -30f, 30f, -90f, 90f, 180f)
        for (i in 0 until 150) {
            val deg = profAngles[i % profAngles.size]
            val rad = Math.toRadians(deg.toDouble())
            val cosA = cos(rad).toFloat(); val sinA = sin(rad).toFloat()
            val sz = 110f + (i % 8) * 18f
            val cx = 640f; val cy = 760f
            fun rot(lx: Float, ly: Float) = FaceClusteringEngine.Point2D(cx + lx * cosA - ly * sinA, cy + lx * sinA + ly * cosA)
            val yaw = (46f + (i % 10)) * (if (i % 2 == 0) 1f else -1f)
            val ok = FaceClusteringEngine.isSideProfileRecoveryValid(
                bboxLeft = cx - sz * 0.52f, bboxTop = cy - sz * 0.52f, bboxRight = cx + sz * 0.52f, bboxBottom = cy + sz * 0.52f,
                imageWidthPx = 1280f,
                eulerY = yaw,
                eulerX = 4f,
                eyeA = rot(-sz * 0.18f, -sz * 0.14f),
                eyeB = rot(sz * 0.18f, -sz * 0.14f),
                nose = rot(if (yaw > 0) sz * 0.14f else -sz * 0.14f, sz * 0.05f),
                mouth = rot(0f, sz * 0.28f),
                minFacePx = 46f,
                imageHeightPx = 1600f,
                allowLargeRoll = abs(deg) > 42f
            )
            assertTrue("3/4 side profile #$i (deg=$deg, yaw=$yaw) MUST recover cleanly", ok)
            executed++
        }

        assertEquals(500, executed)
    }
}
