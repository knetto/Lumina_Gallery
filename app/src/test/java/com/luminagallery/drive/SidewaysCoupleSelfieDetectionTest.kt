package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.SemanticSegmentationEngine
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression suite for v2.10.25:
 * Detects a leaning/sideways second friend inside a merged wide-angle couple selfie (where YOLO11-seg
 * merges both friends into one wide person box and the first person's giant face sits off-center on
 * the left/right half) without triggering false tiles on centered solo selfies or breaking Gate 2
 * back-of-head protection.
 */
class SidewaysCoupleSelfieDetectionTest {

    @Test
    fun offCenterGiantCoupleBoxGeneratesOppositeHalfHeadTileWhileCenteredSoloSelfieDoesNot() {
        // Exact YOLO11m-seg person box & foreground face from the wide-angle bar couple selfie
        val mergedCouplePerson = SemanticSegmentationEngine.ScenePerson(
            box = PersonMemoryEngine.FaceBox(0.005f, 0.204f, 0.994f, 0.995f),
            score = 0.945f
        )
        val giantLeftFace = PersonMemoryEngine.FaceBox(0.000f, 0.220f, 0.490f, 0.520f)

        assertTrue(
            "Wide merged person box with giant face strictly on the left must unlock opposite-half couple tile",
            SemanticSegmentationEngine.shouldGenerateOffCenterGiantCoupleTile(
                personBox = mergedCouplePerson.box,
                onlyFace = giantLeftFace
            )
        )

        val tilesLeft = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = listOf(mergedCouplePerson),
            existingFaceBoxes = listOf(giantLeftFace),
            imageWidth = 921,
            imageHeight = 1639,
            maxTiles = 6
        )
        assertEquals("Expected 1 opposite-half couple-split head tile for right partner", 1, tilesLeft.size)
        val rightTile = tilesLeft.single().tile
        // Tile must cover Guy #2's leaning face around x=0.38..1.00, y=0.14..0.63
        val normL = rightTile.left / 921f
        val normR = (rightTile.left + rightTile.width) / 921f
        val normT = rightTile.top / 1639f
        val normB = (rightTile.top + rightTile.height) / 1639f
        assertTrue("Opposite-half tile left ($normL) should sit past guy #1 center", normL in 0.34f..0.44f)
        assertTrue("Opposite-half tile right ($normR) should reach right edge", normR >= 0.95f)
        assertTrue("Opposite-half tile vertical span ($normT..$normB) should cover leaning partner", normT <= 0.25f && normB >= 0.58f)

        // Mirror case: giant foreground face on the right -> opposite-half tile covers left partner
        val giantRightFace = PersonMemoryEngine.FaceBox(0.510f, 0.220f, 0.995f, 0.520f)
        assertTrue(
            SemanticSegmentationEngine.shouldGenerateOffCenterGiantCoupleTile(
                personBox = mergedCouplePerson.box,
                onlyFace = giantRightFace
            )
        )
        val tilesRight = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = listOf(mergedCouplePerson),
            existingFaceBoxes = listOf(giantRightFace),
            imageWidth = 921,
            imageHeight = 1639,
            maxTiles = 6
        )
        assertEquals("Expected 1 opposite-half couple-split head tile for left partner", 1, tilesRight.size)
        assertTrue("Left-partner tile should stay on left half", tilesRight.single().tile.left < 100)

        // Landscape wide-angle couple selfie (1920x1080): must STILL split left/right (NOT vertically!)
        val landscapeTiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = listOf(mergedCouplePerson),
            existingFaceBoxes = listOf(giantLeftFace),
            imageWidth = 1920,
            imageHeight = 1080,
            maxTiles = 6
        )
        assertEquals("Expected 1 horizontal opposite-half tile on landscape wide-angle selfie", 1, landscapeTiles.size)
        val landscapeNormL = landscapeTiles.single().tile.left / 1920f
        assertTrue("Landscape opposite-half tile left ($landscapeNormL) should sit past guy #1", landscapeNormL in 0.34f..0.44f)

        // Negative control 1: Centered giant solo close-up selfie must NEVER spawn an extra tile!
        val centeredGiantFace = PersonMemoryEngine.FaceBox(0.24f, 0.20f, 0.76f, 0.56f)
        assertFalse(
            "Centered giant solo close-up selfie must NOT trigger couple-split tile",
            SemanticSegmentationEngine.shouldGenerateOffCenterGiantCoupleTile(
                personBox = mergedCouplePerson.box,
                onlyFace = centeredGiantFace
            )
        )
        val soloTiles = SemanticSegmentationEngine.computeUnmatchedPersonHeadTilesClassified(
            persons = listOf(mergedCouplePerson),
            existingFaceBoxes = listOf(centeredGiantFace),
            imageWidth = 921,
            imageHeight = 1639,
            maxTiles = 6
        )
        assertTrue("Centered giant solo selfie should produce 0 head rescue tiles", soloTiles.isEmpty())

        // Negative control 2: Narrow single-person standing box (`pw = 0.45`) with giant face must NOT split
        val narrowPersonBox = PersonMemoryEngine.FaceBox(0.05f, 0.15f, 0.50f, 0.95f)
        val faceInNarrow = PersonMemoryEngine.FaceBox(0.06f, 0.18f, 0.30f, 0.42f)
        assertFalse(
            "Narrow solo person box must NOT trigger giant couple split",
            SemanticSegmentationEngine.shouldGenerateOffCenterGiantCoupleTile(
                personBox = narrowPersonBox,
                onlyFace = faceInNarrow
            )
        )
    }

    @Test
    fun sidewaysYuNetDetectionAt70DegRollPassesGate1GeometryAndGate2Checks() {
        // Exact unrotated CW +75 deg YuNet detection coordinates measured on the real bar photo (921x1639):
        // normBox = [0.357, 0.386, 0.797, 0.611], w = 405px, h = 368px, roll = -70.5 deg (eulerZ = +70.5)
        val imgW = 921f
        val imgH = 1639f
        val bl = 0.357f * imgW
        val bt = 0.386f * imgH
        val br = 0.797f * imgW
        val bb = 0.611f * imgH
        val cx = (bl + br) * 0.5f
        val cy = (bt + bb) * 0.5f

        // Reconstruct exact anatomical landmarks along eye vector (dx=54.4, dy=-153.5, ed=162.9)
        // with nose at (nx/ed=0.01, ny/ed=0.58) and mouth at (mx/ed=-0.05, my/ed=0.85)
        val ux = 54.4f / 162.9f
        val uy = -153.5f / 162.9f
        val vx = -uy // downward perpendicular points toward lower-right (+0.942, +0.334)
        val vy = ux
        val midEyeX = cx - vx * 55f
        val midEyeY = cy - vy * 55f
        val leftEye = FaceClusteringEngine.Point2D(midEyeX - ux * 81.45f, midEyeY - uy * 81.45f)
        val rightEye = FaceClusteringEngine.Point2D(midEyeX + ux * 81.45f, midEyeY + uy * 81.45f)
        val nose = FaceClusteringEngine.Point2D(
            midEyeX + ux * (0.01f * 162.9f) + vx * (0.58f * 162.9f),
            midEyeY + uy * (0.01f * 162.9f) + vy * (0.58f * 162.9f)
        )
        val mouth = FaceClusteringEngine.Point2D(
            midEyeX + ux * (-0.05f * 162.9f) + vx * (0.85f * 162.9f),
            midEyeY + uy * (-0.05f * 162.9f) + vy * (0.85f * 162.9f)
        )

        val valid = FaceClusteringEngine.isHumanFaceGeometryValid(
            bboxLeft = bl,
            bboxTop = bt,
            bboxRight = br,
            bboxBottom = bb,
            imageWidthPx = imgW,
            imageHeightPx = imgH,
            eulerY = 1.0f,
            eulerX = 0f,
            eyeA = leftEye,
            eyeB = rightEye,
            nose = nose,
            mouth = mouth,
            hasClassification = false,
            minFacePx = 42f,
            isGroupPhoto = true,
            allowPartialForegroundLandmarks = true,
            allowLargeRoll = true,
            allowNeuralProfileGeometry = false
        )
        assertTrue("70.5-deg sideways YuNet face with full 5-point landmarks must pass Gate 1 geometry", valid)

        // Gate 2 back-of-head guard must preserve this visible smiling YuNet face (yuNet=0.809)
        assertFalse(
            "Visible smiling YuNet face must NOT be dropped as back-of-head",
            SmartRecognitionManager.shouldDropBackOfHeadAtGate2(
                isUserExplicitAnchor = false,
                knownNamedOnlyMaskedBypass = false,
                forceKnownNamedOnlyMatch = false,
                isBackOfHeadHair = false,
                isStrongBackOfHeadHair = false,
                isHairOnlyCrop = false,
                isHairWithoutStrictFacialFeatures = false,
                hasStrictFacialFeature = true,
                scrfdConfidence = 0.809f,
                corroborated = false,
                detectedByMlKit = false,
                absEulerY = 1.0f,
                juryRealHumanProb = 0.88f,
                clearFaceOccProb = 0.78f
            )
        )

        // Negative control: Even if YuNet fires at 0.85 on a real back-of-head (20250428_155241.jpg),
        // Gate 2 SigLIP-2 back-of-head dominance STILL drops it!
        assertTrue(
            "High-confidence YuNet false hit on a true back-of-head must still be dropped at Gate 2",
            SmartRecognitionManager.shouldDropBackOfHeadAtGate2(
                isUserExplicitAnchor = false,
                knownNamedOnlyMaskedBypass = false,
                forceKnownNamedOnlyMatch = false,
                isBackOfHeadHair = true,
                isStrongBackOfHeadHair = true,
                isHairOnlyCrop = false,
                isHairWithoutStrictFacialFeatures = true,
                hasStrictFacialFeature = false,
                scrfdConfidence = 0.855f,
                corroborated = false,
                detectedByMlKit = false,
                absEulerY = 55.0f,
                juryRealHumanProb = 0.55f,
                clearFaceOccProb = 0.25f
            )
        )
    }
}
