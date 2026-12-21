package com.luminagallery.drive

import com.luminagallery.drive.data.local.entity.DetectedFaceEntity
import com.luminagallery.drive.data.repository.ai.FaceClusteringEngine
import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport
import com.luminagallery.drive.data.repository.ai.OnnxRuntimeSupport.AcceleratorProbeState
import com.luminagallery.drive.data.repository.ai.PhotoExifSignalExtractor
import com.luminagallery.drive.data.repository.ai.ScrfdFaceDecoder
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.Companion.ScanMemoryPressureLevel
import com.luminagallery.drive.data.repository.sync.SmartLibraryScanWorker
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
                faceRelWidth = 0.08f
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
        // Medium 14% portrait without depth relief must run wide crop (prevents framed paintings slipping through)
        assertFalse(
            SmartRecognitionManager.shouldAllowSiglipTightFastPath(
                hasStrongLivingCorroboration = true,
                yoloPersonScore = 0.85f,
                depthProves3dRelief = false,
                hasDepthMap = false,
                isDepthFlatPlane = false,
                isFlushOrRecessedInWall = false,
                faceRelWidth = 0.14f,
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
                faceRelWidth = 0.08f,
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
                thermalStatus = 1,
                batteryTempC = 34.0f
            )
        )
        assertFalse(
            SmartRecognitionManager.shouldOverlapYoloAndSemantic(
                isSemanticOnGpu = true,
                detectedMlFaceCount = 1,
                isVideo = false,
                thermalStatus = 0,
                batteryTempC = 38.0f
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
}
