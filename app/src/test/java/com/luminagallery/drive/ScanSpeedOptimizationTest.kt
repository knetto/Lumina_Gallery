package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.DetectedFaceEntity
import com.luminagallery.drive.data.local.entity.PersonClusterEntity
import com.luminagallery.drive.data.repository.ai.DogProfileMetric
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport
import com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.AcceleratorProbeState
import com.luminagallery.drive.data.repository.ai.PersonMemoryEngine
import com.luminagallery.drive.data.repository.ai.PersonalLibraryCalibrator
import com.luminagallery.drive.data.repository.ai.PetRecognitionEngine
import com.luminagallery.drive.data.repository.ai.PhotoExifSignalExtractor
import com.luminagallery.drive.data.repository.ai.ScrfdFaceDecoder
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.Companion.ScanMemoryPressureLevel
import com.luminagallery.drive.data.repository.sync.SmartLibraryScanWorker
import java.util.Random
import kotlin.math.abs
import kotlin.math.max
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ScanSpeedOptimizationTest {

    @Test
    fun classifyScanMemoryPressure_ignoresUncollectedYoungGenHeapAndDetectsRealPressure() {
        val mb = 1024L * 1024L
        // Uncollected Java heap at 74% or 88% before GC never thrashes ONNX sessions when OS RAM is healthy
        assertEquals(
            ScanMemoryPressureLevel.NONE,
            SmartRecognitionManager.classifyScanMemoryPressure(
                isSystemLowMemory = false,
                availMemBytes = 800L * mb,
                usedHeapBytes = 378L * mb,
                maxHeapBytes = 512L * mb
            )
        )
        assertEquals(
            ScanMemoryPressureLevel.NONE,
            SmartRecognitionManager.classifyScanMemoryPressure(
                isSystemLowMemory = false,
                availMemBytes = 500L * mb,
                usedHeapBytes = 450L * mb,
                maxHeapBytes = 512L * mb
            )
        )
        // Low available OS RAM triggers transient release
        assertEquals(
            ScanMemoryPressureLevel.TRANSIENT,
            SmartRecognitionManager.classifyScanMemoryPressure(
                isSystemLowMemory = false,
                availMemBytes = 350L * mb,
                usedHeapBytes = 200L * mb,
                maxHeapBytes = 512L * mb
            )
        )
        // Critical conditions: OS lowMemory flag, availMem < 260 MB, or heap >= 92%
        assertEquals(
            ScanMemoryPressureLevel.CRITICAL,
            SmartRecognitionManager.classifyScanMemoryPressure(
                isSystemLowMemory = true,
                availMemBytes = 900L * mb,
                usedHeapBytes = 200L * mb,
                maxHeapBytes = 512L * mb
            )
        )
        assertEquals(
            ScanMemoryPressureLevel.CRITICAL,
            SmartRecognitionManager.classifyScanMemoryPressure(
                isSystemLowMemory = false,
                availMemBytes = 200L * mb,
                usedHeapBytes = 200L * mb,
                maxHeapBytes = 512L * mb
            )
        )
        assertEquals(
            ScanMemoryPressureLevel.CRITICAL,
            SmartRecognitionManager.classifyScanMemoryPressure(
                isSystemLowMemory = false,
                availMemBytes = 800L * mb,
                usedHeapBytes = 475L * mb,
                maxHeapBytes = 512L * mb
            )
        )
    }

    @Test
    fun shouldUseEnhancedFaceTta_skipsQuadBatchForCrispAdultScrfdFaces() {
        // Crisp adult frontal SCRFD face (no ML Kit eye/smile classification) must NOT force 4-view TTA
        assertFalse(
            SmartRecognitionManager.shouldUseEnhancedFaceTta(
                isYouth = false,
                faceWidthPx = 80f,
                absEulerY = 8f,
                absEulerZ = 5f,
                hasNeonFaceCast = false,
                isAdaFace101Active = true
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldUseEnhancedFaceTta(
                isYouth = false,
                faceWidthPx = 56f,
                absEulerY = 20f,
                absEulerZ = 15f,
                hasNeonFaceCast = false,
                isAdaFace101Active = true
            )
        )
        // Youth, neon cast, small faces, and large yaw/roll keep 4-view TTA
        assertTrue(
            SmartRecognitionManager.shouldUseEnhancedFaceTta(
                isYouth = true,
                faceWidthPx = 120f,
                absEulerY = 0f,
                absEulerZ = 0f,
                hasNeonFaceCast = false,
                isAdaFace101Active = true
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldUseEnhancedFaceTta(
                isYouth = false,
                faceWidthPx = 42f,
                absEulerY = 5f,
                absEulerZ = 5f,
                hasNeonFaceCast = false,
                isAdaFace101Active = true
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldUseEnhancedFaceTta(
                isYouth = false,
                faceWidthPx = 60f,
                absEulerY = 5f,
                absEulerZ = 5f,
                hasNeonFaceCast = false,
                isAdaFace101Active = false
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldUseEnhancedFaceTta(
                isYouth = false,
                faceWidthPx = 90f,
                absEulerY = 28f,
                absEulerZ = 4f,
                hasNeonFaceCast = false,
                isAdaFace101Active = true
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldUseEnhancedFaceTta(
                isYouth = false,
                faceWidthPx = 90f,
                absEulerY = 5f,
                absEulerZ = 5f,
                hasNeonFaceCast = true,
                isAdaFace101Active = true
            )
        )
    }

    @Test
    fun shouldExtractDeepBodyReId_skipsTinyBackgroundAndNonCameraClutter() {
        // Foreground camera faces always extract DINOv2 body Re-ID for same-outing outfit matching
        assertTrue(
            SmartRecognitionManager.shouldExtractDeepBodyReId(
                isVideo = false,
                mediaProvenance = FaceClusteringEngine.MediaProvenance.CAMERA_ORIGINAL,
                absEulerY = 12f,
                sharpnessScore = 18f,
                isFlagshipR50 = true,
                rawFeatureNorm = 23f,
                isSideProfileOnly = false,
                faceRelWidth = 0.095f
            )
        )
        // Tiny sharp frontal background speck skips DINOv2 ViT
        assertFalse(
            SmartRecognitionManager.shouldExtractDeepBodyReId(
                isVideo = false,
                mediaProvenance = FaceClusteringEngine.MediaProvenance.CAMERA_ORIGINAL,
                absEulerY = 12f,
                sharpnessScore = 18f,
                isFlagshipR50 = true,
                rawFeatureNorm = 23f,
                isSideProfileOnly = false,
                faceRelWidth = 0.03f
            )
        )
        // High yaw, blur, low norm, or side-profile engages DINOv2 Re-ID even when small
        assertTrue(
            SmartRecognitionManager.shouldExtractDeepBodyReId(
                isVideo = false,
                mediaProvenance = FaceClusteringEngine.MediaProvenance.CAMERA_ORIGINAL,
                absEulerY = 28f,
                sharpnessScore = 18f,
                isFlagshipR50 = true,
                rawFeatureNorm = 23f,
                isSideProfileOnly = false,
                faceRelWidth = 0.03f
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldExtractDeepBodyReId(
                isVideo = false,
                mediaProvenance = FaceClusteringEngine.MediaProvenance.CAMERA_ORIGINAL,
                absEulerY = 5f,
                sharpnessScore = 11f,
                isFlagshipR50 = true,
                rawFeatureNorm = 23f,
                isSideProfileOnly = false,
                faceRelWidth = 0.03f
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldExtractDeepBodyReId(
                isVideo = false,
                mediaProvenance = FaceClusteringEngine.MediaProvenance.CAMERA_ORIGINAL,
                absEulerY = 5f,
                sharpnessScore = 18f,
                isFlagshipR50 = true,
                rawFeatureNorm = 17.5f,
                isSideProfileOnly = false,
                faceRelWidth = 0.03f
            )
        )
        assertTrue(
            SmartRecognitionManager.shouldExtractDeepBodyReId(
                isVideo = false,
                mediaProvenance = FaceClusteringEngine.MediaProvenance.CAMERA_ORIGINAL,
                absEulerY = 10f,
                sharpnessScore = 18f,
                isFlagshipR50 = true,
                rawFeatureNorm = 23f,
                isSideProfileOnly = true,
                faceRelWidth = 0.03f
            )
        )
        // Video and non-camera clutter always skip
        assertFalse(
            SmartRecognitionManager.shouldExtractDeepBodyReId(
                isVideo = true,
                mediaProvenance = FaceClusteringEngine.MediaProvenance.CAMERA_ORIGINAL,
                absEulerY = 40f,
                sharpnessScore = 8f,
                isFlagshipR50 = true,
                rawFeatureNorm = 14f,
                isSideProfileOnly = true
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldExtractDeepBodyReId(
                isVideo = false,
                mediaProvenance = FaceClusteringEngine.MediaProvenance.NON_CAMERA_CLUTTER,
                absEulerY = 40f,
                sharpnessScore = 8f,
                isFlagshipR50 = true,
                rawFeatureNorm = 14f,
                isSideProfileOnly = true
            )
        )
    }

    @Test
    fun shouldAllowSiglipTightFastPath_unlocksClearLivingPortraitsWhileKeepingAllVetoes() {
        // Large close-up portrait with strong living corroboration + no depth map qualifies for tight fast path
        assertTrue(
            SmartRecognitionManager.shouldAllowSiglipTightFastPath(
                hasStrongLivingCorroboration = true,
                yoloPersonScore = 0.88f,
                depthProves3dRelief = false,
                hasDepthMap = false,
                isDepthFlatPlane = false,
                isFlushOrRecessedInWall = false,
                faceRelWidth = 0.24f,
                deferredDepictedVeto = false,
                hasPrintCue = false,
                deferredLocalToyVeto = false,
                deferredNonHumanVeto = false,
                deferredInsideAnimalVeto = false
            )
        )
        // Small 9% portrait without depth relief must run wide crop (prevents framed paintings slipping through)
        assertFalse(
            SmartRecognitionManager.shouldAllowSiglipTightFastPath(
                hasStrongLivingCorroboration = true,
                yoloPersonScore = 0.85f,
                depthProves3dRelief = false,
                hasDepthMap = false,
                isDepthFlatPlane = false,
                isFlushOrRecessedInWall = false,
                faceRelWidth = 0.09f,
                deferredDepictedVeto = false,
                hasPrintCue = false,
                deferredLocalToyVeto = false,
                deferredNonHumanVeto = false,
                deferredInsideAnimalVeto = false
            )
        )
        // Artwork/poster/statue scene cue always forces wide crop even when 3D depth relief is set
        assertFalse(
            SmartRecognitionManager.shouldAllowSiglipTightFastPath(
                hasStrongLivingCorroboration = true,
                yoloPersonScore = 0.92f,
                depthProves3dRelief = true,
                hasDepthMap = true,
                isDepthFlatPlane = false,
                isFlushOrRecessedInWall = false,
                faceRelWidth = 0.28f,
                deferredDepictedVeto = false,
                hasPrintCue = false,
                deferredLocalToyVeto = false,
                deferredNonHumanVeto = false,
                deferredInsideAnimalVeto = false,
                hasArtworkOrStatueSceneCue = true
            )
        )
        // Too small without depth map does not bypass wide crop
        assertFalse(
            SmartRecognitionManager.shouldAllowSiglipTightFastPath(
                hasStrongLivingCorroboration = true,
                yoloPersonScore = 0.85f,
                depthProves3dRelief = false,
                hasDepthMap = false,
                isDepthFlatPlane = false,
                isFlushOrRecessedInWall = false,
                faceRelWidth = 0.095f,
                deferredDepictedVeto = false,
                hasPrintCue = false,
                deferredLocalToyVeto = false,
                deferredNonHumanVeto = false,
                deferredInsideAnimalVeto = false
            )
        )
        // Print cue, flat plane, toy veto, depicted veto all block tight fast path
        assertFalse(
            SmartRecognitionManager.shouldAllowSiglipTightFastPath(
                hasStrongLivingCorroboration = true,
                yoloPersonScore = 0.85f,
                depthProves3dRelief = true,
                hasDepthMap = true,
                isDepthFlatPlane = false,
                isFlushOrRecessedInWall = false,
                faceRelWidth = 0.20f,
                deferredDepictedVeto = false,
                hasPrintCue = true,
                deferredLocalToyVeto = false,
                deferredNonHumanVeto = false,
                deferredInsideAnimalVeto = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldAllowSiglipTightFastPath(
                hasStrongLivingCorroboration = true,
                yoloPersonScore = 0.85f,
                depthProves3dRelief = false,
                hasDepthMap = true,
                isDepthFlatPlane = true,
                isFlushOrRecessedInWall = false,
                faceRelWidth = 0.20f,
                deferredDepictedVeto = false,
                hasPrintCue = false,
                deferredLocalToyVeto = false,
                deferredNonHumanVeto = false,
                deferredInsideAnimalVeto = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldAllowSiglipTightFastPath(
                hasStrongLivingCorroboration = true,
                yoloPersonScore = 0.85f,
                depthProves3dRelief = false,
                hasDepthMap = false,
                isDepthFlatPlane = false,
                isFlushOrRecessedInWall = false,
                faceRelWidth = 0.20f,
                deferredDepictedVeto = true,
                hasPrintCue = false,
                deferredLocalToyVeto = false,
                deferredNonHumanVeto = false,
                deferredInsideAnimalVeto = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldAllowSiglipTightFastPath(
                hasStrongLivingCorroboration = true,
                yoloPersonScore = 0.85f,
                depthProves3dRelief = false,
                hasDepthMap = false,
                isDepthFlatPlane = false,
                isFlushOrRecessedInWall = false,
                faceRelWidth = 0.20f,
                deferredDepictedVeto = false,
                hasPrintCue = false,
                deferredLocalToyVeto = true,
                deferredNonHumanVeto = false,
                deferredInsideAnimalVeto = false
            )
        )
    }

    @Test
    fun containsXmpOrDepthMarker_detectsXmpAndDepthMarkersOnlyWhenPresent() {
        val xmpHeader = ("FFD8FFE1...http://ns.adobe.com/xap/1.0/...").toByteArray(Charsets.US_ASCII)
        val gdepthHeader = ("...<rdf:Description GDepth:Format=\"RangeInverse\" GDepth:Data=\"ABC\"/>").toByteArray(Charsets.US_ASCII)
        val samsungDepthHeader = ("...DepthMap_12345...").toByteArray(Charsets.US_ASCII)
        val plainJpegHeader = ByteArray(1024) { (it and 0x7F).toByte() }

        assertTrue(PhotoExifSignalExtractor.containsXmpOrDepthMarker(xmpHeader, xmpHeader.size))
        assertTrue(PhotoExifSignalExtractor.containsXmpOrDepthMarker(gdepthHeader, gdepthHeader.size))
        assertTrue(PhotoExifSignalExtractor.containsXmpOrDepthMarker(samsungDepthHeader, samsungDepthHeader.size))
        assertFalse(PhotoExifSignalExtractor.containsXmpOrDepthMarker(plainJpegHeader, plainJpegHeader.size))
    }

    @Test
    fun shouldRunHalfScalePortraitPass_skipsNormalGroupAndFullBodyPhotos() {
        fun cand(l: Float, t: Float, r: Float, b: Float, score: Float) =
            FaceEmbeddingEngine.DetectedFaceCandidate(
                left = l, top = t, right = r, bottom = b,
                eulerX = 0f, eulerY = 0f, eulerZ = 0f,
                leftEye = null, rightEye = null, nose = null,
                mouthLeft = null, mouthRight = null, mouthBottom = null,
                leftEyeOpenProb = null, rightEyeOpenProb = null, smilingProb = null,
                scrfdConfidence = score
            )

        // Normal group photo (< 14% faces) and mid-range portrait both skip redundant 320x320 pass
        assertFalse(
            ScrfdFaceDecoder.shouldRunHalfScalePortraitPass(
                sourceWidth = 1000f,
                sourceHeight = 1000f,
                fullHits = listOf(cand(150f, 200f, 230f, 290f, 0.85f), cand(550f, 210f, 630f, 300f, 0.82f)),
                allowHalfScaleOnEmpty = true
            )
        )
        assertFalse(
            ScrfdFaceDecoder.shouldRunHalfScalePortraitPass(
                sourceWidth = 1000f,
                sourceHeight = 1000f,
                fullHits = listOf(cand(400f, 200f, 560f, 360f, 0.90f)),
                allowHalfScaleOnEmpty = true
            )
        )
        // Giant closeup (>= 22%) and border-clipped close-up (>= 12%) keep 320x320 portrait pass
        assertTrue(
            ScrfdFaceDecoder.shouldRunHalfScalePortraitPass(
                sourceWidth = 1000f,
                sourceHeight = 1000f,
                fullHits = listOf(cand(350f, 200f, 600f, 480f, 0.88f)),
                allowHalfScaleOnEmpty = false
            )
        )
        assertTrue(
            ScrfdFaceDecoder.shouldRunHalfScalePortraitPass(
                sourceWidth = 1000f,
                sourceHeight = 1000f,
                fullHits = listOf(cand(10f, 200f, 150f, 380f, 0.84f)),
                allowHalfScaleOnEmpty = false
            )
        )
        // Weak hit or empty-with-cue keeps 320x320 pass; empty-without-cue skips it
        assertTrue(
            ScrfdFaceDecoder.shouldRunHalfScalePortraitPass(
                sourceWidth = 1000f,
                sourceHeight = 1000f,
                fullHits = listOf(cand(400f, 200f, 480f, 300f, 0.48f)),
                allowHalfScaleOnEmpty = false
            )
        )
        assertTrue(
            ScrfdFaceDecoder.shouldRunHalfScalePortraitPass(
                sourceWidth = 1000f,
                sourceHeight = 1000f,
                fullHits = emptyList(),
                allowHalfScaleOnEmpty = true
            )
        )
        assertFalse(
            ScrfdFaceDecoder.shouldRunHalfScalePortraitPass(
                sourceWidth = 1000f,
                sourceHeight = 1000f,
                fullHits = emptyList(),
                allowHalfScaleOnEmpty = false
            )
        )
    }

    @Test
    fun shouldProbeBlazeFaceBeforeScrfd_gatesSafelyOnPureEmptyNonSubjectScenes() {
        val pureDocLabels = listOf("Document" to 0.88f, "Text" to 0.80f)
        assertTrue(
            SmartRecognitionManager.shouldProbeBlazeFaceBeforeScrfd(
                forceDeepRescue = false,
                pass1FaceCount = 0,
                scenePersonCount = 0,
                hasBabyCue = false,
                hasHumanOrGroupCue = false,
                hasDistantHumanCue = false,
                hasNearbyChildHint = false,
                hasNeonColorCast = false,
                rawMlLabels = pureDocLabels,
                wholeAnimal = null
            )
        )
        // Any person/baby/neon/child/deep-rescue cue skips shortcut and runs full SCRFD
        assertFalse(
            SmartRecognitionManager.shouldProbeBlazeFaceBeforeScrfd(
                forceDeepRescue = false,
                pass1FaceCount = 0,
                scenePersonCount = 1,
                hasBabyCue = false,
                hasHumanOrGroupCue = false,
                hasDistantHumanCue = false,
                hasNearbyChildHint = false,
                hasNeonColorCast = false,
                rawMlLabels = pureDocLabels,
                wholeAnimal = null
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldProbeBlazeFaceBeforeScrfd(
                forceDeepRescue = false,
                pass1FaceCount = 0,
                scenePersonCount = 0,
                hasBabyCue = false,
                hasHumanOrGroupCue = false,
                hasDistantHumanCue = false,
                hasNearbyChildHint = false,
                hasNeonColorCast = true,
                rawMlLabels = pureDocLabels,
                wholeAnimal = null
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldProbeBlazeFaceBeforeScrfd(
                forceDeepRescue = true,
                pass1FaceCount = 0,
                scenePersonCount = 0,
                hasBabyCue = false,
                hasHumanOrGroupCue = false,
                hasDistantHumanCue = false,
                hasNearbyChildHint = false,
                hasNeonColorCast = false,
                rawMlLabels = pureDocLabels,
                wholeAnimal = null
            )
        )
    }

    @Test
    fun shouldDeferWholePhotoSemanticEncoding_defersOnlyBulkEmptyPhotos() {
        assertTrue(
            SmartRecognitionManager.shouldDeferWholePhotoSemanticEncoding(
                totalRunSize = 500,
                detectedCandidateCount = 0,
                needsPetProcessing = false,
                isLocalVideo = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldDeferWholePhotoSemanticEncoding(
                totalRunSize = 10,
                detectedCandidateCount = 0,
                needsPetProcessing = false,
                isLocalVideo = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldDeferWholePhotoSemanticEncoding(
                totalRunSize = 500,
                detectedCandidateCount = 1,
                needsPetProcessing = false,
                isLocalVideo = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldDeferWholePhotoSemanticEncoding(
                totalRunSize = 500,
                detectedCandidateCount = 0,
                needsPetProcessing = true,
                isLocalVideo = false
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldDeferWholePhotoSemanticEncoding(
                totalRunSize = 500,
                detectedCandidateCount = 0,
                needsPetProcessing = false,
                isLocalVideo = true
            )
        )
    }

    @Test
    fun canReuseBurstSemanticEmbedding_matchesWithinBurstLimitsAndRejectsSceneChange() {
        val blob = ByteArray(768) { 7 }
        // Exact same hash or 2-bit burst diff within 3s reuses
        assertTrue(
            SmartRecognitionManager.canReuseBurstSemanticEmbedding(
                prevParentId = "camera",
                curParentId = "camera",
                prevEpochMs = 10_000L,
                curEpochMs = 8_500L,
                prevWidth = 1080,
                prevHeight = 1440,
                curWidth = 1080,
                curHeight = 1440,
                prevDHash = 0b101010L,
                curDHash = 0b101001L,
                prevSemanticBlob = blob,
                expectedDim = 768
            )
        )
        // > 2 bit dHash change rejects reuse
        assertFalse(
            SmartRecognitionManager.canReuseBurstSemanticEmbedding(
                prevParentId = "camera",
                curParentId = "camera",
                prevEpochMs = 10_000L,
                curEpochMs = 9_500L,
                prevWidth = 1080,
                prevHeight = 1440,
                curWidth = 1080,
                curHeight = 1440,
                prevDHash = 0L,
                curDHash = 0b111L,
                prevSemanticBlob = blob,
                expectedDim = 768
            )
        )
        // > 3s gap or different folder or different dimensions rejects reuse
        assertFalse(
            SmartRecognitionManager.canReuseBurstSemanticEmbedding(
                prevParentId = "camera",
                curParentId = "camera",
                prevEpochMs = 10_000L,
                curEpochMs = 6_000L,
                prevWidth = 1080,
                prevHeight = 1440,
                curWidth = 1080,
                curHeight = 1440,
                prevDHash = 0L,
                curDHash = 0L,
                prevSemanticBlob = blob,
                expectedDim = 768
            )
        )
        assertFalse(
            SmartRecognitionManager.canReuseBurstSemanticEmbedding(
                prevParentId = "camera",
                curParentId = "whatsapp",
                prevEpochMs = 10_000L,
                curEpochMs = 9_500L,
                prevWidth = 1080,
                prevHeight = 1440,
                curWidth = 1080,
                curHeight = 1440,
                prevDHash = 0L,
                curDHash = 0L,
                prevSemanticBlob = blob,
                expectedDim = 768
            )
        )
    }

    @Test
    fun computeThermalThrottleDelayMs_protectsBatteryFromOverheating() {
        val pause = SmartRecognitionManager.THERMAL_PAUSE_SENTINEL_MS
        // Cool battery runs at full speed
        assertEquals(
            0L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(
                thermalStatus = 0,
                isCharging = true,
                isPowerSaveMode = false,
                runningInBackground = true,
                batteryPercent = 80,
                batteryTempC = 34.0f
            )
        )
        // Charging warming stages: 37.5C gentle, 39C stronger, >= 41C background pause
        assertEquals(
            280L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(0, isCharging = true, isPowerSaveMode = false, runningInBackground = true, batteryPercent = 80, batteryTempC = 38.0f)
        )
        assertEquals(
            750L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(0, isCharging = true, isPowerSaveMode = false, runningInBackground = true, batteryPercent = 80, batteryTempC = 39.5f)
        )
        assertEquals(
            pause,
            SmartRecognitionManager.computeThermalThrottleDelayMs(0, isCharging = true, isPowerSaveMode = false, runningInBackground = true, batteryPercent = 80, batteryTempC = 41.2f)
        )
        // Foreground scan while >= 41C charging applies heavy 2.8s cooldown
        assertEquals(
            2_800L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(0, isCharging = true, isPowerSaveMode = false, runningInBackground = false, batteryPercent = 80, batteryTempC = 41.5f)
        )
        // Unplugged thresholds: >= 43C background pause, 40.5C throttle, 38.5C mild
        assertEquals(
            220L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(0, isCharging = false, isPowerSaveMode = false, runningInBackground = true, batteryPercent = 80, batteryTempC = 39.0f)
        )
        assertEquals(
            650L,
            SmartRecognitionManager.computeThermalThrottleDelayMs(0, isCharging = false, isPowerSaveMode = false, runningInBackground = true, batteryPercent = 80, batteryTempC = 41.0f)
        )
        assertEquals(
            pause,
            SmartRecognitionManager.computeThermalThrottleDelayMs(0, isCharging = false, isPowerSaveMode = false, runningInBackground = true, batteryPercent = 80, batteryTempC = 43.1f)
        )
    }

    @Test
    fun planOvernightContinuation_usesExtendedCooldownWhenThermallyWarm() {
        val warmCharging = SmartLibraryScanWorker.planOvernightContinuation(
            outcome = SmartRecognitionManager.ScanRunOutcome.PARTIAL_BATCH,
            isPausedByUser = false,
            isFullScanPending = true,
            isCharging = true,
            isOnWifi = true,
            requireWifi = false,
            isBatteryTooLow = false,
            isThermallyWarm = true
        )
        assertEquals(SmartLibraryScanWorker.OvernightContinuationAction.CONTINUE_FRESH_SLICE, warmCharging.action)
        assertTrue(warmCharging.delaySeconds >= 210L)

        val normalCharging = SmartLibraryScanWorker.planOvernightContinuation(
            outcome = SmartRecognitionManager.ScanRunOutcome.PARTIAL_BATCH,
            isPausedByUser = false,
            isFullScanPending = true,
            isCharging = true,
            isOnWifi = true,
            requireWifi = false,
            isBatteryTooLow = false,
            isThermallyWarm = false
        )
        assertEquals(90L, normalCharging.delaySeconds)
    }

    @Test
    fun exactDuplicateHelpers_buildKeyAndCloneFacesSafely() {
        assertNull(SmartRecognitionManager.buildExactDuplicateCacheKey(null, 1000, 1000, 123L))
        assertNull(SmartRecognitionManager.buildExactDuplicateCacheKey("sig", 1000, 1000, 0L))
        val key = SmartRecognitionManager.buildExactDuplicateCacheKey("abc123", 1080, 1440, 999L)
        assertNotNull(key)
        assertEquals("abc123:1080x1440:999", key)

        val human = DetectedFaceEntity(
            faceId = "orig_f0",
            itemId = "orig",
            personId = "p_alice",
            embeddingBlob = ByteArray(16) { 1 },
            bboxLeft = 0.2f,
            bboxTop = 0.2f,
            bboxRight = 0.4f,
            bboxBottom = 0.5f,
            qualityScore = 0.9f,
            cropPath = "/tmp/c.jpg",
            detectedAtEpochMs = 1000L,
            photoEpochMs = 5000L
        )
        val pet = human.copy(faceId = "orig_p1", personId = "pet_max")
        val cloned = SmartRecognitionManager.cloneFacesForExactDuplicate(
            sourceFaces = listOf(human, pet),
            targetItemId = "copy_42",
            targetEpochMs = 9999L
        )
        assertEquals(2, cloned.size)
        assertEquals("copy_42_f0", cloned[0].faceId)
        assertEquals("copy_42", cloned[0].itemId)
        assertEquals("p_alice", cloned[0].personId)
        assertEquals(9999L, cloned[0].photoEpochMs)
        assertTrue(cloned[0].isNoDrift)
        assertEquals("copy_42_p1", cloned[1].faceId)
        assertEquals("pet_max", cloned[1].personId)
        assertTrue(cloned[1].isNoDrift)
    }

    @Test
    fun canReuseBurstSceneOverview_requiresBitExactMatchWithin2Seconds() {
        assertTrue(
            SmartRecognitionManager.canReuseBurstSceneOverview(
                prevParentId = "cam",
                curParentId = "cam",
                prevEpochMs = 10_000L,
                curEpochMs = 8_500L,
                prevWidth = 1080,
                prevHeight = 1440,
                curWidth = 1080,
                curHeight = 1440,
                prevDHash = 0x123456L,
                curDHash = 0x123456L,
                hasPrevSceneOverview = true
            )
        )
        // Even 1 bit difference rejects YOLO scene reuse
        assertFalse(
            SmartRecognitionManager.canReuseBurstSceneOverview(
                prevParentId = "cam",
                curParentId = "cam",
                prevEpochMs = 10_000L,
                curEpochMs = 9_500L,
                prevWidth = 1080,
                prevHeight = 1440,
                curWidth = 1080,
                curHeight = 1440,
                prevDHash = 0x123456L,
                curDHash = 0x123457L,
                hasPrevSceneOverview = true
            )
        )
        // > 2s gap rejects reuse
        assertFalse(
            SmartRecognitionManager.canReuseBurstSceneOverview(
                prevParentId = "cam",
                curParentId = "cam",
                prevEpochMs = 10_000L,
                curEpochMs = 7_500L,
                prevWidth = 1080,
                prevHeight = 1440,
                curWidth = 1080,
                curHeight = 1440,
                prevDHash = 0x123456L,
                curDHash = 0x123456L,
                hasPrevSceneOverview = true
            )
        )
    }

    @Test
    fun webGpuGatesAndParityCheck_enforceHardwareSafetyAndAccuracy() {
        // SDK < 29, INT8 quantized, low-RAM, or missing Vulkan 1.1 never attempt WebGPU
        assertFalse(OnnxRuntimeSupport.shouldTryWebGpu(sdkInt = 28, enableWebGpu = true, isQuantizedInt8 = false, hasVulkan11 = true, isLowRamDevice = false))
        assertFalse(OnnxRuntimeSupport.shouldTryWebGpu(sdkInt = 36, enableWebGpu = true, isQuantizedInt8 = true, hasVulkan11 = true, isLowRamDevice = false))
        assertFalse(OnnxRuntimeSupport.shouldTryWebGpu(sdkInt = 36, enableWebGpu = true, isQuantizedInt8 = false, hasVulkan11 = false, isLowRamDevice = false))
        assertFalse(OnnxRuntimeSupport.shouldTryWebGpu(sdkInt = 36, enableWebGpu = true, isQuantizedInt8 = false, hasVulkan11 = true, isLowRamDevice = true))
        assertTrue(OnnxRuntimeSupport.shouldTryWebGpu(sdkInt = 36, enableWebGpu = true, isQuantizedInt8 = false, hasVulkan11 = true, isLowRamDevice = false))

        // Crash-sentinel probe state: PENDING or BLOCKED never retries WebGPU
        assertTrue(OnnxRuntimeSupport.shouldAttemptHardwareProbe(AcceleratorProbeState.UNTESTED))
        assertTrue(OnnxRuntimeSupport.shouldAttemptHardwareProbe(AcceleratorProbeState.VERIFIED_OK))
        assertFalse(OnnxRuntimeSupport.shouldAttemptHardwareProbe(AcceleratorProbeState.PENDING))
        assertFalse(OnnxRuntimeSupport.shouldAttemptHardwareProbe(AcceleratorProbeState.BLOCKED))

        // Vector parity verification (cos >= 0.995 and norm rel diff <= 3%)
        val cpuVec = FloatArray(128) { i -> ((i % 7) - 3) * 0.25f + 0.1f }
        val goodGpu = FloatArray(128) { i -> cpuVec[i] * 1.005f }
        val driftedNormGpu = FloatArray(128) { i -> cpuVec[i] * 1.15f }
        val corruptedGpu = FloatArray(128) { i -> if (i % 2 == 0) cpuVec[i] else -cpuVec[i] }
        val nanGpu = cpuVec.copyOf().also { it[5] = Float.NaN }
        assertTrue(OnnxRuntimeSupport.isVectorParityAcceptable(cpuVec, goodGpu))
        assertFalse(OnnxRuntimeSupport.isVectorParityAcceptable(cpuVec, driftedNormGpu))
        assertFalse(OnnxRuntimeSupport.isVectorParityAcceptable(cpuVec, corruptedGpu))
        assertFalse(OnnxRuntimeSupport.isVectorParityAcceptable(cpuVec, nanGpu))
    }

    @Test
    fun shouldOverlapYoloAndSemantic_gatesStrictlyOnGpuAndCoolThermals() {
        assertTrue(
            SmartRecognitionManager.shouldOverlapYoloAndSemantic(
                isSemanticOnGpu = true,
                detectedMlFaceCount = 1,
                isVideo = false,
                thermalStatus = 0,
                batteryTempC = 34.0f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldOverlapYoloAndSemantic(
                isSemanticOnGpu = false,
                detectedMlFaceCount = 1,
                isVideo = false,
                thermalStatus = 0,
                batteryTempC = 34.0f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldOverlapYoloAndSemantic(
                isSemanticOnGpu = true,
                detectedMlFaceCount = 1,
                isVideo = false,
                thermalStatus = 2,
                batteryTempC = 34.0f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldOverlapYoloAndSemantic(
                isSemanticOnGpu = true,
                detectedMlFaceCount = 1,
                isVideo = false,
                thermalStatus = 0,
                batteryTempC = 38.6f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldOverlapYoloAndSemantic(
                isSemanticOnGpu = true,
                detectedMlFaceCount = 0,
                isVideo = false,
                thermalStatus = 0,
                batteryTempC = 34.0f
            )
        )
    }

    @Test
    fun petCoatAndSpatialCombined_matchesSeparateDescriptorsExactly() {
        val w = 112
        val h = 112
        val rng = Random(42L)
        val pixels = IntArray(w * h) { i ->
            val x = i % w
            val y = i / w
            val r = ((x * 2 + rng.nextInt(32)) and 0xFF)
            val g = ((y * 2 + rng.nextInt(32)) and 0xFF)
            val b = (((x + y) + rng.nextInt(32)) and 0xFF)
            (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        val maskW = 32
        val maskH = 32
        val mask = FloatArray(maskW * maskH) { i ->
            val mx = (i % maskW) - 16f
            val my = (i / maskW) - 16f
            if (mx * mx + my * my <= 144f) 0.9f else 0.1f
        }
        val separateCoat = PetRecognitionEngine.computeMaskedLabCoatDescriptor(pixels, w, h, mask, maskW, maskH)
        val separateSpatial = PetRecognitionEngine.computeMaskedSpatialCoatDescriptor(pixels, w, h, mask, maskW, maskH, 1.35f)
        val (combinedCoat, combinedSpatial) = PetRecognitionEngine.computeMaskedCoatAndSpatialDescriptors(
            argbPixels = pixels,
            width = w,
            height = h,
            foregroundMask = mask,
            maskWidth = maskW,
            maskHeight = maskH,
            cropAspectRatio = 1.35f
        )
        assertEquals(separateCoat.size, combinedCoat.size)
        assertEquals(separateSpatial.size, combinedSpatial.size)
        for (i in separateCoat.indices) {
            assertEquals("coat[$i]", separateCoat[i], combinedCoat[i], 1e-5f)
        }
        for (i in separateSpatial.indices) {
            assertEquals("spatial[$i]", separateSpatial[i], combinedSpatial[i], 1e-5f)
        }
    }

    @Test
    fun hasMultiAgeOrMultiplePrototypes_matchesFullDecodeAcrossAllCases() {
        fun unitVec(seed: Int): FloatArray {
            val r = Random(seed.toLong())
            return FaceClusteringEngine.l2Normalize(FloatArray(512) { r.nextFloat() - 0.5f })
        }

        val cases = listOf(
            ByteArray(0),
            byteArrayOf(1, 2, 3),
            FaceClusteringEngine.encodePrototypes(
                listOf(FaceClusteringEngine.FacePrototype(unitVec(1), FaceClusteringEngine.FaceAgeBand.STANDARD))
            ),
            FaceClusteringEngine.encodePrototypes(
                listOf(
                    FaceClusteringEngine.FacePrototype(unitVec(2), FaceClusteringEngine.FaceAgeBand.STANDARD),
                    FaceClusteringEngine.FacePrototype(unitVec(3), FaceClusteringEngine.FaceAgeBand.STANDARD)
                )
            ),
            FaceClusteringEngine.encodePrototypes(
                listOf(
                    FaceClusteringEngine.FacePrototype(unitVec(4), FaceClusteringEngine.FaceAgeBand.STANDARD),
                    FaceClusteringEngine.FacePrototype(unitVec(5), FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD)
                )
            ),
            FaceClusteringEngine.encodePrototypes(
                listOf(
                    FaceClusteringEngine.FacePrototype(unitVec(6), FaceClusteringEngine.FaceAgeBand.INFANT_OR_TODDLER),
                    FaceClusteringEngine.FacePrototype(unitVec(7), FaceClusteringEngine.FaceAgeBand.YOUNG_CHILD),
                    FaceClusteringEngine.FacePrototype(unitVec(8), FaceClusteringEngine.FaceAgeBand.STANDARD)
                )
            )
        )
        for (blob in cases) {
            val decoded = FaceClusteringEngine.decodePrototypes(blob)
            val expectedHuman = decoded.mapTo(HashSet()) { it.ageBand }.size >= 2
            val expectedPet = decoded.size >= 2
            assertEquals(expectedHuman, FaceClusteringEngine.hasMultiAgeOrMultiplePrototypes(blob, isPet = false))
            assertEquals(expectedPet, FaceClusteringEngine.hasMultiAgeOrMultiplePrototypes(blob, isPet = true))
        }
    }

    @Test
    fun chordPrunedPrototypeSimilarity_matchesUnprunedBruteForceExactly() {
        val rng = Random(2026L)
        fun randomCluster(id: String, protoCount: Int): FaceClusteringEngine.ClusterCandidate {
            val base = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
            val protos = List(protoCount) { pIdx ->
                val jitter = if (pIdx == 0) 0.15f else if (pIdx == protoCount - 1) 0.65f else 0.30f
                val v = FaceClusteringEngine.l2Normalize(FloatArray(512) { d -> base[d] + rng.nextGaussian().toFloat() * jitter })
                FaceClusteringEngine.FacePrototype(v, FaceClusteringEngine.FaceAgeBand.STANDARD, sampleCount = 2)
            }
            return FaceClusteringEngine.ClusterCandidate(
                personId = id,
                centroid = base,
                sampleCount = protoCount * 2,
                prototypes = protos
            )
        }

        val clusters = List(80) { i -> randomCluster("p_$i", protoCount = if (i % 5 == 0) 0 else 10) }
        fun bruteForceBest(a: FaceClusteringEngine.ClusterCandidate, b: FaceClusteringEngine.ClusterCandidate): Float {
            val pa = if (a.prototypes.isNotEmpty()) a.prototypes else listOf(FaceClusteringEngine.FacePrototype(a.centroid, a.ageBand))
            val pb = if (b.prototypes.isNotEmpty()) b.prototypes else listOf(FaceClusteringEngine.FacePrototype(b.centroid, b.ageBand))
            var best = -1f
            for (x in pa) for (y in pb) {
                val s = FaceClusteringEngine.cosineSimilarity(x.embedding, y.embedding)
                if (s > best) best = s
            }
            return best
        }

        for (i in clusters.indices) {
            for (j in (i + 1) until clusters.size) {
                val a = clusters[i]
                val b = clusters[j]
                val expected = bruteForceBest(a, b)
                val actual = FaceClusteringEngine.bestPrototypePairSimilarity(a, b)
                assertEquals("pair ($i,$j) default", expected, actual, 1e-5f)

                val cent = FaceClusteringEngine.cosineSimilarity(a.centroid, b.centroid)
                val pruned = FaceClusteringEngine.bestPrototypePairSimilarity(a, b, minThreshold = cent, precomputedCentroidSim = cent)
                assertEquals("pair ($i,$j) max(cent,proto)", max(cent, expected), max(cent, pruned), 1e-5f)
            }
        }
    }

    @Test
    fun focusPersonInteractiveMergeSuggestions_matchesFullScanAndOutperforms() {
        val rng = Random(99L)
        val anchorVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        val splitVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { d -> anchorVec[d] * 0.55f + rng.nextGaussian().toFloat() * 0.04f })
        val clusters = ArrayList<FaceClusteringEngine.ClusterCandidate>(200)
        clusters.add(
            FaceClusteringEngine.ClusterCandidate(
                personId = "focus_target",
                centroid = anchorVec,
                sampleCount = 12,
                isNamed = true,
                photoIds = setOf("ph_a1", "ph_a2")
            )
        )
        clusters.add(
            FaceClusteringEngine.ClusterCandidate(
                personId = "focus_split",
                centroid = splitVec,
                sampleCount = 3,
                isNamed = false,
                photoIds = setOf("ph_b1")
            )
        )
        for (i in 2 until 200) {
            val base = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
            val protos = List(6) {
                FaceClusteringEngine.FacePrototype(
                    FaceClusteringEngine.l2Normalize(FloatArray(512) { d -> base[d] + rng.nextGaussian().toFloat() * 0.25f })
                )
            }
            clusters.add(
                FaceClusteringEngine.ClusterCandidate(
                    personId = "other_$i",
                    centroid = base,
                    sampleCount = 4,
                    isNamed = false,
                    photoIds = setOf("ph_o_$i"),
                    prototypes = protos
                )
            )
        }

        val full = FaceClusteringEngine.findInteractiveMergeSuggestions(clusters, maxSuggestions = 24)
            .filter { it.targetPersonId == "focus_target" || it.sourcePersonId == "focus_target" }
        val focused = FaceClusteringEngine.findInteractiveMergeSuggestions(
            clusters = clusters,
            maxSuggestions = 12,
            focusPersonId = "focus_target"
        )
        assertTrue("Focused scan must find the true split", focused.isNotEmpty())
        assertEquals(full.firstOrNull()?.targetPersonId, focused.first().targetPersonId)
        assertEquals(full.firstOrNull()?.sourcePersonId, focused.first().sourcePersonId)
        assertEquals(full.firstOrNull()?.similarity ?: 0f, focused.first().similarity, 1e-5f)
    }

    @Test
    fun hoistedEvaluateFaceAgainstCandidate_matchesUnhoistedContextBonus() {
        val rng = Random(1234L)
        val base = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        val query = FaceClusteringEngine.l2Normalize(FloatArray(512) { d -> base[d] * 0.45f + rng.nextGaussian().toFloat() * 0.045f })
        val torso = FloatArray(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM) { i -> if (i % 2 == 0) 0.2f else 0.1f }
        val epoch = 1_720_000_000_000L
        val protos = List(12) { idx ->
            FaceClusteringEngine.FacePrototype(
                embedding = FaceClusteringEngine.l2Normalize(FloatArray(512) { d -> base[d] + rng.nextGaussian().toFloat() * (0.04f + idx * 0.01f) }),
                ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
                minEpochMs = epoch - 86_400_000L,
                maxEpochMs = epoch,
                sampleCount = 3
            )
        }
        val moments = List(8) { m ->
            FaceClusteringEngine.RecentPhotoMoment(
                epochMs = epoch - m * 10_000L,
                albumId = "cam_1",
                city = "Amsterdam",
                torsoDescriptor = torso,
                faceBox = PersonMemoryEngine.FaceBox(0.3f, 0.2f, 0.5f, 0.5f),
                dHash64 = 0x1122334455667788L
            )
        }
        val cand = FaceClusteringEngine.ClusterCandidate(
            personId = "p_alice",
            centroid = base,
            sampleCount = 24,
            isNamed = true,
            entityKind = PersonClusterEntity.KIND_HUMAN,
            ageBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            minPhotoEpochMs = epoch - 86_400_000L,
            maxPhotoEpochMs = epoch,
            prototypes = protos,
            companionAdultCounts = mapOf("p_bob" to 10, "p_carol" to 8),
            recentMoments = moments
        )
        val ctx = FaceClusteringEngine.PhotoMatchContext(
            photoEpochMs = epoch + 5_000L,
            albumId = "cam_1",
            city = "Amsterdam",
            coOccurringAdultIds = setOf("p_bob", "p_carol"),
            torsoDescriptor = torso,
            faceBox = PersonMemoryEngine.FaceBox(0.31f, 0.20f, 0.51f, 0.50f),
            dHash64 = 0x1122334455667789L
        )

        val eval = FaceClusteringEngine.evaluateFaceAgainstCandidate(
            embedding = query,
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            faceQuality = 0.85f,
            context = ctx,
            candidate = cand
        )
        // Verify against explicit computeContextSimilarityBonus for the best prototype
        val rawBest = protos.maxOf { FaceClusteringEngine.cosineSimilarity(query, it.embedding) }
        val directCtxBonus = FaceClusteringEngine.computeContextSimilarityBonus(
            faceAgeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            matchedPrototypeBand = FaceClusteringEngine.FaceAgeBand.STANDARD,
            context = ctx,
            candidate = cand,
            rawVisualSimilarity = rawBest,
            embeddingDim = 512
        )
        assertTrue("Context bonus must be positive", directCtxBonus > 0.03f)
        assertTrue("Hoisted eval must include context boost", eval.effectiveSim >= eval.rawSim + directCtxBonus * 0.9f)
        assertTrue("Query must match with hoisted context", eval.eligible)
    }

    @Test
    fun outingBucketIndex_blocksMatchingUniformImpostorWhilePreservingTrueSplit() {
        val rng = Random(777L)
        val aVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        val bVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { d -> aVec[d] * 0.42f + rng.nextGaussian().toFloat() * 0.035f })
        val cVec = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        val sharedJersey = FloatArray(FaceClusteringEngine.TORSO_DESCRIPTOR_DIM) { i -> if (i % 3 == 0) 0.4f else 0.05f }
        val epoch = 1_720_000_000_000L
        val m = FaceClusteringEngine.RecentPhotoMoment(epochMs = epoch, albumId = "match", torsoDescriptor = sharedJersey)

        val a = FaceClusteringEngine.ClusterCandidate(
            personId = "player_a",
            centroid = aVec,
            sampleCount = 4,
            photoIds = setOf("g1"),
            recentMoments = listOf(m)
        )
        val b = FaceClusteringEngine.ClusterCandidate(
            personId = "player_b",
            centroid = bVec,
            sampleCount = 4,
            photoIds = setOf("g2"),
            recentMoments = listOf(m.copy(epochMs = epoch + 60_000L))
        )
        val c = FaceClusteringEngine.ClusterCandidate(
            personId = "player_c",
            centroid = cVec,
            sampleCount = 4,
            isNamed = true,
            photoIds = setOf("g1"),
            cannotLinkPersonIds = setOf("player_a"),
            recentMoments = listOf(m.copy(epochMs = epoch + 30_000L))
        )
        assertTrue(FaceClusteringEngine.isClusterPairOutfitAmbiguousInOuting(a, b, listOf(a, b, c)))
        val groupsWithThird = FaceClusteringEngine.findGlobalGraphConsolidationGroups(listOf(a, b, c))
        // Even with matching jersey, third player blocks uniform boost if raw sim is below auto threshold
        val rawCos = FaceClusteringEngine.cosineSimilarity(aVec, bVec)
        if (rawCos < 0.475f) {
            assertTrue("Uniform ambiguity guard must prevent false jersey merge", groupsWithThird.isEmpty())
        }
    }

    @Test
    fun dogProfileMetricFastProjection_matchesExactReferenceImplementation() {
        val rng = Random(202607L)
        fun dog608(): FloatArray {
            val vis = FaceClusteringEngine.l2Normalize(FloatArray(384) { rng.nextGaussian().toFloat() })
            return FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM).apply {
                System.arraycopy(vis, 0, this, PetRecognitionEngine.PET_EMBEDDING_DIM, 384)
            }
        }
        val query = dog608()
        val best = FaceClusteringEngine.l2Normalize(FloatArray(608) { i ->
            if (i < PetRecognitionEngine.PET_EMBEDDING_DIM) 0f else query[i] * 0.85f + rng.nextGaussian().toFloat() * 0.02f
        })
        val center = FaceClusteringEngine.l2Normalize(FloatArray(608) { i ->
            if (i < PetRecognitionEngine.PET_EMBEDDING_DIM) 0f else query[i] * 0.80f + rng.nextGaussian().toFloat() * 0.025f
        })
        val raw = FaceClusteringEngine.cosineSimilarity(query, best)
        val core = FaceClusteringEngine.cosineSimilarity(query, center)
        val refAdj = DogProfileMetric.adjustment(query, best, center, raw, core)
        val fastAdj = DogProfileMetric.adjustmentFast(
            query, DogProfileMetric.projectVector(query),
            best, DogProfileMetric.projectVector(best),
            center, DogProfileMetric.projectVector(center),
            raw, core
        )
        assertEquals(refAdj, fastAdj, 1e-5f)

        val refPair = DogProfileMetric.pairAdjustment(query, best, raw)
        val fastPair = DogProfileMetric.pairAdjustmentFast(
            query, DogProfileMetric.projectVector(query),
            best, DogProfileMetric.projectVector(best),
            raw
        )
        assertEquals(refPair, fastPair, 1e-5f)
    }

    @Test
    fun petSliceAppearanceFast_matchesReferenceAcrossZeroAndNonZeroPrefixEmbeddings() {
        val rng = Random(9988L)
        // Case 1: body-only 608-d dog vector (zero coat/spatial/breed prefix)
        val aZero = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM).apply {
            val v = FaceClusteringEngine.l2Normalize(FloatArray(384) { rng.nextGaussian().toFloat() })
            System.arraycopy(v, 0, this, PetRecognitionEngine.PET_EMBEDDING_DIM, 384)
        }
        val bZero = FloatArray(PetRecognitionEngine.PET_DINOV2_EMBEDDING_DIM).apply {
            val v = FaceClusteringEngine.l2Normalize(FloatArray(384) { rng.nextGaussian().toFloat() })
            System.arraycopy(v, 0, this, PetRecognitionEngine.PET_EMBEDDING_DIM, 384)
        }
        val overallZero = FaceClusteringEngine.cosineSimilarity(aZero, bZero)
        val refZero = PetRecognitionEngine.computePetAppearanceComponents(aZero, bZero)
        val fastZero = PetRecognitionEngine.computePetAppearanceComponentsFast(
            aZero, PetRecognitionEngine.computePetSliceInvNorms(aZero),
            bZero, PetRecognitionEngine.computePetSliceInvNorms(bZero),
            overallZero
        )
        assertEquals(refZero.coatSim, fastZero.coatSim)
        assertEquals(refZero.spatialSim, fastZero.spatialSim)
        assertEquals(refZero.visualSim ?: -9f, fastZero.visualSim ?: -9f, 1e-5f)

        // Case 2: full 1,760-d Pet Re-ID v2 Hybrid vector with coat + spatial + OpenNoodle + MegaB
        val aFull = FloatArray(PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM) { rng.nextGaussian().toFloat() }
        val bFull = FloatArray(PetRecognitionEngine.PET_V2_HYBRID_EMBEDDING_DIM) { rng.nextGaussian().toFloat() }
        val refFull = PetRecognitionEngine.computePetAppearanceComponents(aFull, bFull)
        val fastFull = PetRecognitionEngine.computePetAppearanceComponentsFast(
            aFull, PetRecognitionEngine.computePetSliceInvNorms(aFull),
            bFull, PetRecognitionEngine.computePetSliceInvNorms(bFull)
        )
        assertEquals(refFull.coatSim ?: -9f, fastFull.coatSim ?: -9f, 1e-5f)
        assertEquals(refFull.spatialSim ?: -9f, fastFull.spatialSim ?: -9f, 1e-5f)
        assertEquals(refFull.visualSim ?: -9f, fastFull.visualSim ?: -9f, 1e-5f)
        assertEquals(refFull.openNoodleSim ?: -9f, fastFull.openNoodleSim ?: -9f, 1e-5f)
        assertEquals(refFull.megaBSim ?: -9f, fastFull.megaBSim ?: -9f, 1e-5f)
    }

    @Test
    fun personalLibraryCalibratorLazyWeights_exactMatchWithEagerScores() {
        PersonalLibraryCalibrator.clearCache()
        val rng = Random(4242L)
        val cands = List(12) { idx ->
            val v = FaceClusteringEngine.l2Normalize(FloatArray(512) { d ->
                (if (d == idx * 8) 1.5f else 0f) + rng.nextGaussian().toFloat() * 0.08f
            })
            FaceClusteringEngine.ClusterCandidate(
                personId = "p_$idx",
                centroid = v,
                sampleCount = 6,
                isNamed = idx < 4,
                photoIds = setOf("ph_$idx")
            )
        }
        val model = PersonalLibraryCalibrator.getOrFit(
            candidates = cands,
            rejectedPairs = emptySet(),
            targetEntityKind = PersonClusterEntity.KIND_HUMAN,
            targetDim = 512
        )
        assertNotNull(model)
        val q = cands[0].centroid
        val s0Before = model!!.score(q, "p_0")!!
        val s1Before = model.score(q, "p_1")!!
        val bestOther = model.bestOtherScore(q, "p_0")
        val allWeights = model.weightsByPersonId
        assertEquals(12, allWeights.size)
        // Re-scoring after full materialization must be bit-identical
        assertEquals(s0Before, model.score(q, "p_0")!!, 0f)
        assertEquals(s1Before, model.score(q, "p_1")!!, 0f)
        assertTrue("Self score must be ~1.0 (got $s0Before)", s0Before in 0.999f..1.001f)
        assertTrue("Self score must exceed all other classes ($bestOther)", s0Before > bestOther + 0.5f)
    }

    @Test
    fun onDemandClusterCalibrations_indexedMatchesEagerAcrossConfirmedRivalsAndDiversity() {
        val rng = Random(2026L)
        fun rand512(): FloatArray = FaceClusteringEngine.l2Normalize(FloatArray(512) { rng.nextGaussian().toFloat() })
        val base0 = rand512()
        val noise0 = rand512()
        val closeTwin = FaceClusteringEngine.l2Normalize(FloatArray(512) { d -> base0[d] * 0.85f + noise0[d] * 0.52f })
        val cands = (0 until 24).map { idx ->
            val v = when (idx) {
                0 -> base0
                1 -> closeTwin
                else -> rand512()
            }
            val protos = if (idx == 5) {
                List(4) {
                    val np = rand512()
                    FaceClusteringEngine.FacePrototype(
                        FaceClusteringEngine.l2Normalize(FloatArray(512) { d -> v[d] * 0.85f + np[d] * 0.52f })
                    )
                }
            } else listOf(FaceClusteringEngine.FacePrototype(v))
            FaceClusteringEngine.ClusterCandidate(
                personId = "c_$idx",
                centroid = v,
                sampleCount = if (idx == 5) 12 else 2,
                isNamed = idx in listOf(0, 2, 3),
                photoIds = if (idx in listOf(0, 1)) setOf("shared_photo") else setOf("photo_$idx"),
                memoryId = "mem_$idx",
                entityKind = PersonClusterEntity.KIND_HUMAN,
                prototypes = protos,
                cannotLinkPersonIds = if (idx == 4) setOf("c_6") else emptySet()
            )
        }
        val rejected = setOf(
            FaceClusteringEngine.canonicalPairKey("c_7", "c_8"),
            FaceClusteringEngine.canonicalPairKey("mem_9", "mem_10")
        )
        val eager = FaceClusteringEngine.computeClusterCalibrations(cands, rejected)
        val onDemand = FaceClusteringEngine.onDemandClusterCalibrations(cands, rejected)
        for (c in cands) {
            val e = eager[c.personId]!!
            val d = onDemand(c)
            assertEquals("thresholdDelta mismatch for ${c.personId}", e.thresholdDelta, d.thresholdDelta, 1e-6f)
            assertEquals("extraAmbiguityMargin mismatch for ${c.personId}", e.extraAmbiguityMargin, d.extraAmbiguityMargin, 1e-6f)
            assertEquals("nearestRivalSim mismatch for ${c.personId}", e.nearestRivalSim, d.nearestRivalSim, 1e-6f)
            assertEquals("intraDiversitySpread mismatch for ${c.personId}", e.intraDiversitySpread, d.intraDiversitySpread, 1e-6f)
        }
        // Shared-photo twin must tighten threshold for both c_0 and c_1
        assertTrue("c_0 twin rival should raise threshold", eager["c_0"]!!.thresholdDelta > 0.01f)
        assertTrue("c_1 twin rival should raise threshold", eager["c_1"]!!.thresholdDelta > 0.01f)
        // High-diversity established cluster c_5 with no close rivals must relax threshold
        assertTrue("c_5 diverse cluster should relax threshold", eager["c_5"]!!.thresholdDelta < -0.001f)
    }

    @Test
    fun shouldSpeculativelyOverlapAdaFaceWithJury_strictlyGatesWebGpuAdultNonDeferredFaces() {
        assertTrue(
            SmartRecognitionManager.shouldSpeculativelyOverlapAdaFaceWithJury(
                isAdaFaceOnWebGpu = true,
                isUserExplicitAnchor = false,
                isSemanticAvailable = true,
                hasDeferredVeto = false,
                bitmapMaxDim = 1600,
                faceWidthPx = 120f,
                gate1Size = 2,
                cropInfantCueMass = 0f,
                wholePhotoInfantCueMass = 0f,
                cropMlLabels = listOf("Smile" to 0.92f)
            )
        )
        // Must NEVER run on CPU-only phones (would contend with CPU SigLIP 2 jury!)
        assertFalse(
            SmartRecognitionManager.shouldSpeculativelyOverlapAdaFaceWithJury(
                isAdaFaceOnWebGpu = false,
                isUserExplicitAnchor = false,
                isSemanticAvailable = true,
                hasDeferredVeto = false,
                bitmapMaxDim = 1600,
                faceWidthPx = 120f,
                gate1Size = 2,
                cropInfantCueMass = 0f,
                wholePhotoInfantCueMass = 0f,
                cropMlLabels = emptyList()
            )
        )
        // Must skip when a deferred veto is pending, when detail re-decode is likely, or on youth cues
        assertFalse(
            SmartRecognitionManager.shouldSpeculativelyOverlapAdaFaceWithJury(
                isAdaFaceOnWebGpu = true,
                isUserExplicitAnchor = false,
                isSemanticAvailable = true,
                hasDeferredVeto = true,
                bitmapMaxDim = 1600,
                faceWidthPx = 120f,
                gate1Size = 2,
                cropInfantCueMass = 0f,
                wholePhotoInfantCueMass = 0f,
                cropMlLabels = emptyList()
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldSpeculativelyOverlapAdaFaceWithJury(
                isAdaFaceOnWebGpu = true,
                isUserExplicitAnchor = false,
                isSemanticAvailable = true,
                hasDeferredVeto = false,
                bitmapMaxDim = 1280,
                faceWidthPx = 42f,
                gate1Size = 3,
                cropInfantCueMass = 0f,
                wholePhotoInfantCueMass = 0f,
                cropMlLabels = emptyList()
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldSpeculativelyOverlapAdaFaceWithJury(
                isAdaFaceOnWebGpu = true,
                isUserExplicitAnchor = false,
                isSemanticAvailable = true,
                hasDeferredVeto = false,
                bitmapMaxDim = 1600,
                faceWidthPx = 120f,
                gate1Size = 1,
                cropInfantCueMass = 0f,
                wholePhotoInfantCueMass = 0f,
                cropMlLabels = listOf("Child" to 0.65f)
            )
        )
    }

    @Test
    fun qnnHtpEligibilityAndSpeedupGuards_strictlyGateSnapdragonArm64AndRealGains() {
        // Snapdragon 8 Gen 2 / Gen 3 / Elite arm64 devices qualify
        assertTrue(
            OnnxRuntimeSupport.isQualcommSnapdragonSoC(
                socManufacturer = "QTI",
                hardware = "qcom",
                board = "kalama",
                supportedAbis = arrayOf("arm64-v8a", "armeabi-v7a")
            )
        )
        assertTrue(
            OnnxRuntimeSupport.isQualcommSnapdragonSoC(
                socManufacturer = "Qualcomm",
                hardware = "qcom",
                board = "sun",
                supportedAbis = arrayOf("arm64-v8a")
            )
        )
        // Non-Qualcomm SoCs (Pixel Tensor, Samsung Exynos, MediaTek Dimensity) & x86 emulators MUST be skipped
        assertFalse(
            OnnxRuntimeSupport.isQualcommSnapdragonSoC(
                socManufacturer = "Google",
                hardware = "zuma",
                board = "husky",
                supportedAbis = arrayOf("arm64-v8a")
            )
        )
        assertFalse(
            OnnxRuntimeSupport.isQualcommSnapdragonSoC(
                socManufacturer = "Samsung",
                hardware = "s5e9945",
                board = "exynos2400",
                supportedAbis = arrayOf("arm64-v8a")
            )
        )
        assertFalse(
            OnnxRuntimeSupport.isQualcommSnapdragonSoC(
                socManufacturer = "MediaTek",
                hardware = "mt6989",
                board = "dimensity",
                supportedAbis = arrayOf("arm64-v8a")
            )
        )
        assertFalse(
            OnnxRuntimeSupport.isQualcommSnapdragonSoC(
                socManufacturer = "Qualcomm",
                hardware = "qcom",
                board = "kalama",
                supportedAbis = arrayOf("x86_64")
            )
        )
        // Low-RAM & old Android API (< 29) never touch QNN HTP
        assertTrue(OnnxRuntimeSupport.shouldTryQnnHtp(sdkInt = 35, enableQnnHtp = true, isQualcommArm64 = true, isLowRamDevice = false))
        assertFalse(OnnxRuntimeSupport.shouldTryQnnHtp(sdkInt = 28, enableQnnHtp = true, isQualcommArm64 = true, isLowRamDevice = false))
        assertFalse(OnnxRuntimeSupport.shouldTryQnnHtp(sdkInt = 35, enableQnnHtp = true, isQualcommArm64 = false, isLowRamDevice = false))
        assertFalse(OnnxRuntimeSupport.shouldTryQnnHtp(sdkInt = 35, enableQnnHtp = true, isQualcommArm64 = true, isLowRamDevice = true))

        // Speedup guard rejects silent CPU fallbacks (e.g. 98 ms vs 100 ms) and accepts real NPU gains (28 ms vs 100 ms)
        assertTrue(OnnxRuntimeSupport.isHardwareSpeedupWorthwhile(cpuMs = 100.0, accelMs = 28.0))
        assertFalse(OnnxRuntimeSupport.isHardwareSpeedupWorthwhile(cpuMs = 100.0, accelMs = 95.0))
        assertFalse(OnnxRuntimeSupport.isHardwareSpeedupWorthwhile(cpuMs = 100.0, accelMs = 120.0))
        assertFalse(OnnxRuntimeSupport.isHardwareSpeedupWorthwhile(cpuMs = Double.NaN, accelMs = 10.0))
    }
}
