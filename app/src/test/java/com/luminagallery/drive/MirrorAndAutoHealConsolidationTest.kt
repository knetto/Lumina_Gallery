package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.SubjectVerificationJury
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class MirrorAndAutoHealConsolidationTest {

    private fun unitAxis(dim: Int, axis: Int, sim: Float = 1f, altAxis: Int = (axis + 1) % dim): FloatArray {
        val v = FloatArray(dim)
        if (sim >= 0.9999f) {
            v[axis] = 1f
        } else {
            v[axis] = sim
            v[altAxis] = sqrt((1f - sim * sim).coerceAtLeast(0f))
        }
        return v
    }

    private fun packRgb(r: Int, g: Int, b: Int): Int =
        (0xFF shl 24) or ((r.coerceIn(0, 255)) shl 16) or ((g.coerceIn(0, 255)) shl 8) or (b.coerceIn(0, 255))

    private fun makeRichTexturedHalf(w: Int, h: Int, seed: Long, variant: Int = 0): IntArray {
        val rng = Random(seed)
        val out = IntArray(w * h)
        val f1 = if (variant == 0) 0.19 else 0.11
        val f2 = if (variant == 0) 0.31 else 0.21
        val phase = variant * 1.7
        for (y in 0 until h) {
            for (x in 0 until w) {
                val r = (115 + 65 * sin(x * f1 + y * 0.07 + phase) + 45 * cos(x * f2 - y * 0.23 - phase) + rng.nextInt(15) - 7).toInt()
                val g = (105 + 55 * cos(x * 0.13 + y * (0.29 - variant * 0.11)) + 50 * sin(x * 0.27 + y * 0.11 + phase) + rng.nextInt(15) - 7).toInt()
                val b = (120 + 60 * sin(x * (0.23 + variant * 0.09) - y * 0.17) + 40 * cos(x * 0.11 + y * 0.37 - phase) + rng.nextInt(15) - 7).toInt()
                val inBlock = if (variant == 0) {
                    x in (w / 5)..(w / 2) && y in (h / 4)..(3 * h / 4)
                } else {
                    x in (w / 2)..(4 * w / 5) && y in (h / 8)..(h / 2)
                }
                out[y * w + x] = if (inBlock) {
                    packRgb(r + if (variant == 0) 45 else -55, g - 30, b + if (variant == 0) -20 else 50)
                } else {
                    packRgb(r, g, b)
                }
            }
        }
        return out
    }

    @Test
    fun isPhotoMirrorOrRepeatSplit_detectsMirrorAndRepeatSplitsWithoutFalsePositives() {
        val w = 160
        val h = 160
        val halfW = w / 2
        val leftHalf = makeRichTexturedHalf(halfW, h, seed = 42L)

        // 1. Seamless horizontal left <-> right mirror split
        val hMirror = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until halfW) {
                val px = leftHalf[y * halfW + x]
                hMirror[y * w + x] = px
                hMirror[y * w + (w - 1 - x)] = px
            }
        }
        assertTrue(
            "Seamless left-right mirror split must be detected",
            SubjectVerificationJury.isPhotoMirrorOrRepeatSplit(hMirror, w, h)
        )

        // 2. Seamless horizontal mirror split with lighting/brightness tint on right half
        val hMirrorTinted = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until halfW) {
                val px = leftHalf[y * halfW + x]
                val r = ((px ushr 16) and 0xFF) + 18
                val g = ((px ushr 8) and 0xFF) + 14
                val b = (px and 0xFF) + 10
                hMirrorTinted[y * w + x] = px
                hMirrorTinted[y * w + (w - 1 - x)] = packRgb(r, g, b)
            }
        }
        assertTrue(
            "Brightness-shifted left-right mirror split must be detected",
            SubjectVerificationJury.isPhotoMirrorOrRepeatSplit(hMirrorTinted, w, h)
        )

        // 3. Seamless horizontal repeat split ([Left | Left])
        val hRepeat = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until halfW) {
                val px = leftHalf[y * halfW + x]
                hRepeat[y * w + x] = px
                hRepeat[y * w + halfW + x] = px
            }
        }
        assertTrue(
            "Seamless left-right repeat split must be detected",
            SubjectVerificationJury.isPhotoMirrorOrRepeatSplit(hRepeat, w, h)
        )

        // 4. Seamless vertical top <-> bottom mirror split
        val halfH = h / 2
        val topHalf = makeRichTexturedHalf(w, halfH, seed = 99L)
        val vMirror = IntArray(w * h)
        for (y in 0 until halfH) {
            for (x in 0 until w) {
                val px = topHalf[y * w + x]
                vMirror[y * w + x] = px
                vMirror[(h - 1 - y) * w + x] = px
            }
        }
        assertTrue(
            "Seamless top-bottom mirror split must be detected",
            SubjectVerificationJury.isPhotoMirrorOrRepeatSplit(vMirror, w, h)
        )

        // 5. Seamless vertical repeat split ([Top / Top])
        val vRepeat = IntArray(w * h)
        for (y in 0 until halfH) {
            for (x in 0 until w) {
                val px = topHalf[y * w + x]
                vRepeat[y * w + x] = px
                vRepeat[(halfH + y) * w + x] = px
            }
        }
        assertTrue(
            "Seamless top-bottom repeat split must be detected",
            SubjectVerificationJury.isPhotoMirrorOrRepeatSplit(vRepeat, w, h)
        )

        // 6. Negative control: normal asymmetric photo with two distinct halves
        val rightHalfDifferent = makeRichTexturedHalf(halfW, h, seed = 777L, variant = 1)
        val normalPhoto = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until halfW) {
                normalPhoto[y * w + x] = leftHalf[y * halfW + x]
                normalPhoto[y * w + halfW + x] = rightHalfDifferent[y * halfW + x]
            }
        }
        assertFalse(
            "Normal photo must NOT trigger mirror/repeat split detector",
            SubjectVerificationJury.isPhotoMirrorOrRepeatSplit(normalPhoto, w, h)
        )

        // 7. Negative control: flat horizontal horizon (sky over sea/ground — left == flip(right)
        //    only because every row is horizontally constant!)
        val horizon = IntArray(w * h)
        for (y in 0 until h) {
            val isSky = y < h / 2
            val r = if (isSky) 120 + y else 40 + (y - h / 2)
            val g = if (isSky) 165 + y / 2 else 75 + (y - h / 2) / 2
            val b = if (isSky) 225 else 55
            val px = packRgb(r, g, b)
            for (x in 0 until w) horizon[y * w + x] = px
        }
        assertFalse(
            "Flat sky-over-ground horizon must NEVER trigger mirror/repeat split detector",
            SubjectVerificationJury.isPhotoMirrorOrRepeatSplit(horizon, w, h)
        )

        // 8. Negative control: blank solid frame
        val blank = IntArray(w * h) { packRgb(200, 200, 200) }
        assertFalse(
            "Solid blank image must NOT trigger mirror/repeat split detector",
            SubjectVerificationJury.isPhotoMirrorOrRepeatSplit(blank, w, h)
        )
    }

    @Test
    fun isVerifiedMirrorFacePair_catchesSymmetricFrontalAndPhysicalMirrorsWhileProtectingTwins() {
        val nIn = SubjectVerificationJury.MIRROR_CROP_SIZE
        val nWide = SubjectVerificationJury.MIRROR_WIDE_CROP_SIZE

        // Build a perfectly left-right symmetric frontal inner face (old isMirroredPortrait FAILED on this!)
        val symInner = IntArray(nIn * nIn)
        for (y in 0 until nIn) {
            for (x in 0 until nIn) {
                val dx = kotlin.math.abs(x - (nIn - 1) / 2.0)
                val luma = (140 + 70 * cos(dx * 0.65) + 45 * sin(y * 0.45)).toInt()
                symInner[y * nIn + x] = packRgb(luma, luma, luma)
            }
        }
        val symInnerMirrored = IntArray(nIn * nIn) { i ->
            val x = i % nIn
            symInner[i - x + (nIn - 1 - x)]
        }
        assertFalse(
            "Legacy inner-only isMirroredPortrait misses dead-symmetric frontal faces",
            SubjectVerificationJury.isMirroredPortrait(symInner, symInnerMirrored)
        )

        // Wider 32x32 crop includes asymmetric hair part, collar, side-lighting, and room background
        val rng = Random(123L)
        val wideA = IntArray(nWide * nWide) { idx ->
            val x = idx % nWide
            val y = idx / nWide
            val base = 95 + (x * 4) + (y * 2) + if (x < 10) 60 else -25
            val v = (base + rng.nextInt(35) - 17).coerceIn(0, 255)
            packRgb(v, v, v)
        }
        val wideAMirrored = IntArray(nWide * nWide) { i ->
            val x = i % nWide
            val c = wideA[i - x + (nWide - 1 - x)]
            val l = ((c ushr 16) and 0xFF) + 12
            packRgb(l, l, l)
        }

        assertTrue(
            "Symmetric frontal mirror must be verified via wider hair/shoulders crop",
            SubjectVerificationJury.isVerifiedMirrorFacePair(
                innerA = symInner,
                innerB = symInnerMirrored,
                wideA = wideA,
                wideB = wideAMirrored,
                sim = 0.84f
            )
        )

        // Physical mirror reflection: wider crop flipped + lighting shift + subtle noise + matching outfit
        val noiseRng = Random(456L)
        val widePhysicalMirror = IntArray(nWide * nWide) { i ->
            val x = i % nWide
            val y = i / nWide
            val sx = (nWide - 1 - x + 1).coerceIn(0, nWide - 1)
            val sy = (y - 1).coerceIn(0, nWide - 1)
            val c = wideA[sy * nWide + sx]
            val l = ((c ushr 16) and 0xFF) - 14 + noiseRng.nextInt(45) - 22
            packRgb(l, l, l)
        }
        assertTrue(
            "Real physical mirror reflection with slight shift/noise and matching outfit must verify",
            SubjectVerificationJury.isVerifiedMirrorFacePair(
                innerA = symInner,
                innerB = symInnerMirrored,
                wideA = wideA,
                wideB = widePhysicalMirror,
                sim = 0.70f,
                torsoSim = 0.80f
            )
        )

        // Identical twins standing side-by-side: same unflipped orientation (NOT mirrored!), high face sim
        val twinWideB = IntArray(nWide * nWide) { i ->
            val c = wideA[i]
            val l = ((c ushr 16) and 0xFF) + noiseRng.nextInt(18) - 9
            packRgb(l, l, l)
        }
        assertFalse(
            "Identical twins facing the same way (unflipped >= reversed) must NEVER verify as mirror",
            SubjectVerificationJury.isVerifiedMirrorFacePair(
                innerA = symInner,
                innerB = symInner,
                wideA = wideA,
                wideB = twinWideB,
                sim = 0.86f,
                torsoSim = 0.85f
            )
        )

        // Low-similarity stranger must always be rejected
        assertFalse(
            "Low-similarity face must NEVER verify as mirror even with flipped pixels",
            SubjectVerificationJury.isVerifiedMirrorFacePair(
                innerA = symInner,
                innerB = symInnerMirrored,
                wideA = wideA,
                wideB = wideAMirrored,
                sim = 0.45f
            )
        )
    }

    @Test
    fun mirrorHorizontalDHash64_matchesActualFlippedGridExactly() {
        val rng = Random(2026L)
        for (trial in 0 until 50) {
            val grid = IntArray(72)
            // Use strictly distinct values per row so no exact tie flips a boundary bit.
            for (row in 0 until 8) {
                val vals = (0 until 9).map { it * 25 + rng.nextInt(10) }.shuffled(rng)
                for (col in 0 until 9) {
                    grid[row * 9 + col] = vals[col]
                }
            }
            val flipped = IntArray(72)
            for (row in 0 until 8) {
                for (col in 0 until 9) {
                    flipped[row * 9 + col] = grid[row * 9 + (8 - col)]
                }
            }
            val hOrig = FaceClusteringEngine.computePerceptualDHash64(grid)
            val hFlip = FaceClusteringEngine.computePerceptualDHash64(flipped)
            val hMirrored = FaceClusteringEngine.mirrorHorizontalDHash64(hOrig)
            assertEquals("Trial $trial mirrorHorizontalDHash64 must be bit-exact", hFlip, hMirrored)
        }
    }

    @Test
    fun strippedExifExactAndMirroredDuplicatePhotos_mergeAcrossDatesWhileProtectingSiblings() {
        val vKid = unitAxis(512, 10)
        val vKidCopy = unitAxis(512, 10, sim = 0.84f, altAxis = 11)
        // Use an asymmetric luminance grid (left darker than right on top rows, brighter on bottom rows)
        // so direct vs horizontally mirrored dHash are cleanly distinct!
        val grid = IntArray(72) { idx ->
            val col = idx % 9
            val row = idx / 9
            val base = if (row < 4) {
                if (col < 3) 220 - col * 18 else 60 + col * 15
            } else {
                if (col < 5) 50 + col * 12 else 230 - (col - 5) * 28
            }
            base + ((row * 13 + col * 7) % 19)
        }
        val hOrig = FaceClusteringEngine.computePerceptualDHash64(grid)
        val hMirror = FaceClusteringEngine.mirrorHorizontalDHash64(hOrig)
        assertTrue("Asymmetric texture grid must produce non-zero dHash", hOrig != 0L)
        assertTrue("Asymmetric texture grid must differ from its horizontal mirror", FaceClusteringEngine.dHashHammingDistance(hOrig, hMirror) >= 16)

        val boxLeft = PersonMemoryEngine.FaceBox(0.12f, 0.18f, 0.36f, 0.48f)
        val boxRightMirrored = PersonMemoryEngine.FaceBox(1f - 0.36f, 0.18f, 1f - 0.12f, 0.48f)
        val boxSiblingRight = PersonMemoryEngine.FaceBox(0.68f, 0.22f, 0.90f, 0.50f)

        // 1. INFANT_OR_TODDLER stripped-EXIF (epoch=0) 1-to-1 copy -> MUST merge
        val infA = FaceClusteringEngine.ClusterCandidate(
            personId = "inf_a",
            centroid = vKid,
            sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = 0L,
            maxPhotoEpochMs = 0L,
            photoIds = setOf("p_orig"),
            exemplarEmbeddings = listOf(vKid),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = 0L, faceBox = boxLeft, dHash64 = hOrig))
        )
        val infCopy = infA.copy(
            personId = "inf_copy",
            centroid = vKidCopy,
            photoIds = setOf("p_wa_copy"),
            exemplarEmbeddings = listOf(vKidCopy),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = 0L, faceBox = boxLeft, dHash64 = hOrig))
        )
        assertEquals(
            "Stripped-EXIF 1-to-1 infant duplicate photo must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(infA, infCopy)).size
        )

        // 2. YOUNG_CHILD horizontally-mirrored WhatsApp re-save 2 years later -> MUST merge
        val t0 = 1_650_000_000_000L
        val twoYears = 2L * 365L * 86_400_000L
        val childA = infA.copy(
            personId = "child_a",
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0,
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0, faceBox = boxLeft, dHash64 = hOrig))
        )
        val childMirroredLater = childA.copy(
            personId = "child_mirror",
            centroid = vKidCopy,
            minPhotoEpochMs = t0 + twoYears,
            maxPhotoEpochMs = t0 + twoYears,
            photoIds = setOf("p_mirror"),
            exemplarEmbeddings = listOf(vKidCopy),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + twoYears, faceBox = boxRightMirrored, dHash64 = hMirror))
        )
        assertEquals(
            "Mirrored child re-save years later must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(childA, childMirroredLater)).size
        )

        // 3. Sibling control: two DIFFERENT kids in a duplicated photo (non-overlapping face boxes!)
        val siblingOtherSide = childA.copy(
            personId = "sibling_b",
            centroid = vKidCopy,
            minPhotoEpochMs = t0 + twoYears,
            maxPhotoEpochMs = t0 + twoYears,
            photoIds = setOf("p_dup_sibling"),
            exemplarEmbeddings = listOf(vKidCopy),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + twoYears, faceBox = boxSiblingRight, dHash64 = hOrig))
        )
        assertFalse(
            "Different box positions in duplicated photo must NOT match as duplicate moment",
            FaceClusteringEngine.hasNearIdenticalPhotoOrMirrorMoment(childA, siblingOtherSide)
        )
        assertTrue(
            "Siblings standing on opposite sides of a duplicated photo years apart must stay separate",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(childA, siblingOtherSide)).isEmpty()
        )

        // 4. SigLIP 2 near-clone scene embedding (e.g. stripped-EXIF WhatsApp copy without dHash)
        val sceneVec = ByteArray(768) { if (it == 5) 120.toByte() else 0.toByte() }
        val childSceneA = childA.copy(
            personId = "child_scene_a",
            minPhotoEpochMs = 0L,
            maxPhotoEpochMs = 0L,
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = 0L, sceneEmbedding = sceneVec))
        )
        val childSceneCopy = childMirroredLater.copy(
            personId = "child_scene_b",
            minPhotoEpochMs = 0L,
            maxPhotoEpochMs = 0L,
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = 0L, sceneEmbedding = sceneVec))
        )
        assertEquals(
            "Stripped-EXIF SigLIP-2 near-clone duplicate photo must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(childSceneA, childSceneCopy)).size
        )
    }

    @Test
    fun ageBandFlickerBridges_mergeRealAuditSplitsWhileProtectingMultiPhotoBabies() {
        val t0 = 1_750_000_000_000L
        val vA = unitAxis(512, 30)
        val vBurst = unitAxis(512, 30, sim = 0.4703f, altAxis = 31)
        val sameScene = ByteArray(768) { if (it == 9) 120.toByte() else 0.toByte() }
        val diffScene = ByteArray(768) { if (it == 22) 120.toByte() else 0.toByte() }
        val comps21 = (1..21).associate { "comp_$it" to 1 }

        // 1. Real phone audit case `6f-ce5 <-> b7-56b`: 3s apart, 21 shared companions, STANDARD <-> INFANT flicker
        val stdBurst = FaceClusteringEngine.ClusterCandidate(
            personId = "6f_ce5",
            centroid = vA,
            sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0,
            maxPhotoEpochMs = t0,
            photoIds = setOf("wa0005"),
            exemplarEmbeddings = listOf(vA),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0, albumId = "wa", sceneEmbedding = sameScene)),
            companionAdultCounts = comps21
        )
        val infFlicker = FaceClusteringEngine.ClusterCandidate(
            personId = "b7_56b",
            centroid = vBurst,
            sampleCount = 1,
            ageBand = FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0 + 3_000L,
            maxPhotoEpochMs = t0 + 3_000L,
            photoIds = setOf("wa0002"),
            exemplarEmbeddings = listOf(vBurst),
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 3_000L, albumId = "wa", sceneEmbedding = sameScene)),
            companionAdultCounts = comps21
        )
        assertEquals(
            "3s burst with 21 shared companions STANDARD<->INFANT singleton flicker must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(stdBurst, infFlicker)).size
        )

        // Control A: real multi-photo baby cluster (sampleCount=5) must NEVER merge with STANDARD!
        val realBabyCluster = infFlicker.copy(personId = "real_baby", sampleCount = 5)
        assertTrue(
            "Multi-photo INFANT cluster must NEVER merge with STANDARD",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(stdBurst, realBabyCluster)).isEmpty()
        )

        // Control B: unrelated Drive batch-upload scenes 3s apart must NEVER merge!
        val fakeUploadInf = infFlicker.copy(
            personId = "fake_upload",
            recentMoments = listOf(FaceClusteringEngine.RecentPhotoMoment(epochMs = t0 + 3_000L, albumId = "drive", sceneEmbedding = diffScene))
        )
        assertTrue(
            "Unrelated scenes 3s apart must NEVER merge across STANDARD<->INFANT",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(stdBurst, fakeUploadInf)).isEmpty()
        )

        // 2. Real phone audit case `Sara (n=560) <-> fd-c44 (n=2 YOUNG_CHILD, WA0007 + WA0007-1)`
        val vSara = unitAxis(512, 40)
        val vSaraYoung2 = unitAxis(512, 40, sim = 0.61f, altAxis = 41)
        val sara = FaceClusteringEngine.ClusterCandidate(
            personId = "sara",
            centroid = vSara,
            sampleCount = 560,
            isNamed = true,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0 - 100_000_000_000L,
            maxPhotoEpochMs = t0,
            photoIds = setOf("s1", "s2"),
            exemplarEmbeddings = listOf(vSara)
        )
        val fdC44 = FaceClusteringEngine.ClusterCandidate(
            personId = "fd_c44",
            centroid = vSaraYoung2,
            sampleCount = 2,
            ageBand = FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD,
            embeddingModelVersion = FaceClusteringEngine.FACE_MODEL_VERSION_ADAFACE_IR101,
            minPhotoEpochMs = t0 - 5_000_000L,
            maxPhotoEpochMs = t0 - 5_000_000L + 60_000L,
            photoIds = setOf("wa0007", "wa0007_1"),
            exemplarEmbeddings = listOf(vSaraYoung2)
        )
        assertEquals(
            "Established adult <-> 2-photo same-day YOUNG_CHILD flicker at 0.61 AdaFace must auto-consolidate",
            1,
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(sara, fdC44)).size
        )

        // Control C: low-similarity 2-photo child (0.50) must stay separate from established adult!
        val vOtherKid = unitAxis(512, 40, sim = 0.50f, altAxis = 42)
        val otherKid = fdC44.copy(personId = "other_kid", centroid = vOtherKid, exemplarEmbeddings = listOf(vOtherKid))
        assertTrue(
            "Low-similarity 2-photo child (0.50) must NEVER merge into established adult",
            FaceClusteringEngine.findAutoConsolidationPairs(listOf(sara, otherKid)).isEmpty()
        )
    }

    @Test
    fun peaceSignClearFaceNotVetoedAsPareidoliaWhileTruePareidoliaStillRejected() {
        // Real phone screenshot `Screenshot_20230610_181739_Snapchat.jpg` F[1] (peace-sign hand near cheek):
        // SCRFD=0.788, 5 landmarks, YOLO=0.918, realHumanProb=0.920, clearFaceProb=0.809,
        // tightRealCos=0.1096, nonFaceObjectCos=0.1106 (fingers matched "finger, hand...").
        assertFalse(
            "Strongly corroborated CLEAR_FACE with peace-sign hand near cheek must NOT be vetoed as pareidolia",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.1096f,
                nonFaceObjectCos = 0.1106f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = false,
                strongClearFaceCorroborated = true
            )
        )
        // True pareidolia controls (WA0020 blue jacket hood: SCRFD=0.608, clearFaceProb=0.554..0.725;
        // WA0018 bare ear: SCRFD=0.557, clearFaceProb=0.720) do NOT satisfy strongClearFaceCorroborated
        // and MUST remain strictly rejected!
        assertTrue(
            "Blue jacket hood pareidolia (strongClearFaceCorroborated=false) must stay rejected",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.0924f,
                nonFaceObjectCos = 0.1026f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = false,
                strongClearFaceCorroborated = false
            )
        )
        assertTrue(
            "Bare ear sliver pareidolia must stay rejected",
            SubjectVerificationJury.isNonFaceObjectPareidolia(
                realHumanCos = 0.078f,
                nonFaceObjectCos = 0.068f,
                isSigLip2 = true,
                faceMeshConfirmed = false,
                isMaskedOrOccluded = false,
                strongClearFaceCorroborated = false
            )
        )
    }

    @Test
    fun outerBorderHalfFaceHeadTiles_emittedForPedalBoatAndUnchoppedForPortraitSelfie() {
        // 1. Pedal boat (`Screenshot_20230618_184512_Snapchat.jpg`, 1440x2561):
        //    PERSON 0 sits at the left edge [0.009..0.418, 0.352..0.995] while back-left guy F[1]
        //    sits behind his shoulder at [0.149..0.258, 0.320..0.403] (center inside PERSON 0!).
        //    computeUnmatchedPersonHeadTiles MUST still emit a left-border tile (`left == 0`) for PERSON 0!
        val boatPersons = listOf(
            com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.ScenePerson(
                box = PersonMemoryEngine.FaceBox(0.009f, 0.352f, 0.418f, 0.995f),
                score = 0.953f
            ),
            com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.ScenePerson(
                box = PersonMemoryEngine.FaceBox(0.106f, 0.300f, 0.507f, 0.543f),
                score = 0.918f
            )
        )
        val boatExistingFaces = listOf(
            PersonMemoryEngine.FaceBox(0.149f, 0.320f, 0.258f, 0.403f), // back-left guy
            PersonMemoryEngine.FaceBox(0.829f, 0.275f, 0.963f, 0.374f), // back-right guy
            PersonMemoryEngine.FaceBox(0.755f, 0.427f, 1.000f, 0.735f)  // front-right smiling guy
        )
        val boatTiles = com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.computeUnmatchedPersonHeadTiles(
            persons = boatPersons,
            existingFaceBoxes = boatExistingFaces,
            imageWidth = 1440,
            imageHeight = 2561,
            maxTiles = 6
        )
        assertTrue(
            "Pedal-boat left-border person MUST get a left-border head tile (left==0) despite background shoulder face: $boatTiles",
            boatTiles.any { it.left == 0 && it.top <= 920 && (it.top + it.height) >= 1560 }
        )

        // 2. Lake selfie (`Screenshot_20230610_181739_Snapchat.jpg`, 1257x2560):
        //    Left-border head-only PERSON 1 [0.000..0.150, 0.428..0.658] (ph=0.230).
        //    Head tile MUST NOT slice his mouth/chin off at y=0.566 — bottom must cover >= 0.658!
        val lakePersons = listOf(
            com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.ScenePerson(
                box = PersonMemoryEngine.FaceBox(0.000f, 0.428f, 0.150f, 0.658f),
                score = 0.770f
            )
        )
        val lakeTiles = com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine.computeUnmatchedPersonHeadTiles(
            persons = lakePersons,
            existingFaceBoxes = listOf(
                PersonMemoryEngine.FaceBox(0.164f, 0.545f, 0.322f, 0.648f)
            ),
            imageWidth = 1257,
            imageHeight = 2560,
            maxTiles = 6
        )
        assertTrue(
            "Lake selfie short border-clipped head person MUST get an unchopped head tile covering chin (>= 0.658*2560=1684px): $lakeTiles",
            lakeTiles.any { it.left == 0 && it.top <= 1096 && (it.top + it.height) >= 1684 }
        )
    }
}
