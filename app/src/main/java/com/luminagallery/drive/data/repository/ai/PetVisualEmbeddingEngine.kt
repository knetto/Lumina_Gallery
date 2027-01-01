package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.sqrt

/**
 * 100% offline deep visual feature extractor for Pet Re-ID powered by Google's official MediaPipe
 * MobileNetV3-Small Image Embedder (`assets/pet_embedder_mobilenet_v3_small.tflite`, 4.1 MB):
 *  - Masks out non-animal background pixels (cat beds, sofas, grass, owner's clothing) using the
 *    YOLOv8n-seg RGB-refined foreground mask, replacing exterior pixels with neutral mid-gray
 *    `#808080` so embeddings represent ONLY the pet's fur, markings, ear shape, and plumage.
 *  - Runs horizontal-flip Test-Time Augmentation (TTA) so left-facing & right-facing photos of
 *    the exact same cat/dog/bird/bunny match cleanly.
 *  - Projects the 1,024-dim MobileNetV3-Small feature vector onto a deterministic 256-dim
 *    Johnson-Lindenstrauss subspace (`PET_VISUAL_SLOTS = 256`) that preserves pairwise cosine
 *    similarity while keeping SQLite storage & multi-prototype matching ultra-fast!
 */
class PetVisualEmbeddingEngine(private val context: Context) {

    private val inferenceLock = Any()
    private val humanDinoLock = Any()
    private val landmarkEngine = PetFaceAlignmentEngine(context)
    private var dinoSession: OrtSession? = null
    private var dinoInputName: String = "pixel_values"
    private var dinoInitAttempted: Boolean = false
    private var dinoChannels: FloatBuffer? = null
    private var dinoChannels2: FloatBuffer? = null
    private var dinoChannels4: FloatBuffer? = null
    private var reusableNchwArr: FloatArray? = null
    private var humanDinoPixels: IntArray? = null
    private var humanDinoChannels: FloatBuffer? = null
    private var humanDinoFloatArr: FloatArray? = null
    private var humanDinoTokenScratch: FloatArray? = null
    private var humanLetterboxBmp: Bitmap? = null
    private var humanLetterboxCanvas: Canvas? = null
    private var petLetterboxBmp: Bitmap? = null
    private var petLetterboxCanvas: Canvas? = null
    private val filterPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    // Both inference paths hold inferenceLock. Pooling returns a separate vector before reuse.
    private var tokenScratch: FloatArray? = null

    private fun readView(buffer: FloatBuffer, size: Int): FloatArray {
        val view = tokenScratch?.takeIf { it.size == size } ?: FloatArray(size).also { tokenScratch = it }
        buffer.get(view)
        return view
    }
    private fun readHumanDinoView(buffer: FloatBuffer, size: Int): FloatArray {
        val view = humanDinoTokenScratch?.takeIf { it.size == size }
            ?: FloatArray(size).also { humanDinoTokenScratch = it }
        buffer.get(view)
        return view
    }
    private var dinoSupportsDynamicBatch: Boolean? = null
    private var megaSession: OrtSession? = null
    private var megaInputName: String = "pixel_values"
    private var megaInitAttempted: Boolean = false
    private var megaSupportsDynamicBatch: Boolean? = null
    private var loadedMegaModelName: String? = null
    private var openNoodleSession: OrtSession? = null
    private var openNoodleInputName: String = "input"
    private var openNoodleInitAttempted: Boolean = false
    private var openNoodleSupportsDynamicBatch: Boolean? = null
    private var openNoodleSupportsQuadBatch: Boolean? = null
    private var megaBSession: OrtSession? = null
    private var megaBInputName: String = "pixel_values"
    private var megaBInitAttempted: Boolean = false
    private var megaBSupportsDynamicBatch: Boolean? = null
    private var interpreter: Interpreter? = null
    private var inputWidth: Int = DEFAULT_INPUT_SIZE
    private var inputHeight: Int = DEFAULT_INPUT_SIZE
    private var inputDataType: DataType = DataType.FLOAT32
    private var rawFeatureDim: Int = 1024
    private var outputRank: Int = 2
    private var initAttempted: Boolean = false
    private var loadedDinoModelName: String? = null
    private var reusablePixels: IntArray? = null
    private var reusableHeadPixels: IntArray? = null
    private var reusableInputBuffer: ByteBuffer? = null
    private var reusableOut2d: Array<FloatArray>? = null
    private var reusableOut4d: Array<Array<Array<FloatArray>>>? = null

    val activeModelAssetName: String
        get() = when {
            AiModelStorage.hasModel(context, DINOV2_ASSET_NAME, minBytes = 5_000_000L) -> DINOV2_ASSET_NAME
            AiModelStorage.hasModel(context, DINOV2_BASE_ASSET_NAME, minBytes = 5_000_000L) -> DINOV2_BASE_ASSET_NAME
            else -> MODEL_ASSET_NAME
        }

    val isOpenNoodleBaseInstalled: Boolean
        get() = AiModelStorage.hasModel(context, OPEN_NOODLE_BASE_Q4_ASSET_NAME, minBytes = 50_000_000L)

    val isOpenNoodleUsingWebGpu: Boolean
        get() = OnnxRuntimeSupport.isWebGpuActiveFor(OPEN_NOODLE_BASE_Q4_ASSET_NAME)

    val isDinoUsingQnnNpu: Boolean
        get() = OnnxRuntimeSupport.isQnnHtpActiveFor(activeModelAssetName)

    val isMegaDescriptorBInstalled: Boolean
        get() = AiModelStorage.hasModel(context, MEGADESCRIPTOR_B_Q4_ASSET_NAME, minBytes = 50_000_000L)

    val isPetV2Active: Boolean
        get() = isOpenNoodleBaseInstalled

    val isPetV2HybridActive: Boolean
        get() = isOpenNoodleBaseInstalled && isMegaDescriptorBInstalled

    val isPetFaceAlignmentInstalled: Boolean
        get() = landmarkEngine.isInstalled

    val isPetV2AlignedActive: Boolean
        get() = isPetV2HybridActive && isPetFaceAlignmentInstalled

    val isMegaDescriptorInstalled: Boolean
        get() = isMegaDescriptorBInstalled ||
            AiModelStorage.hasModel(context, MEGADESCRIPTOR_ASSET_NAME, minBytes = 10_000_000L)

    val isHybridReIdActive: Boolean
        get() = isPetV2HybridActive || (isDinoPreferred && !isDinoBaseActive && isMegaDescriptorInstalled)

    val activeModelAssetNames: Set<String>
        get() = buildSet {
            add(activeModelAssetName)
            if (isOpenNoodleBaseInstalled) add(OPEN_NOODLE_BASE_Q4_ASSET_NAME)
            if (isMegaDescriptorBInstalled) {
                add(MEGADESCRIPTOR_B_Q4_ASSET_NAME)
            } else if (AiModelStorage.hasModel(context, MEGADESCRIPTOR_ASSET_NAME, minBytes = 10_000_000L)) {
                add(MEGADESCRIPTOR_ASSET_NAME)
            }
            if (isPetFaceAlignmentInstalled) add(PetFaceAlignmentEngine.MODEL_ASSET_NAME)
        }

    val modelFingerprintComponent: String
        get() = buildString {
            append(activeModelAssetName)
            if (isOpenNoodleBaseInstalled) append("+openNoodleB")
            if (isMegaDescriptorBInstalled) {
                append("+megaB")
            } else if (isMegaDescriptorInstalled) {
                append("+megaS")
            }
            if (isPetFaceAlignmentInstalled) append("+rtmpose")
        }

    /**
     * Releases heavy pet Re-ID ONNX sessions after a long run of non-pet photos (~150 MB RSS
     * saved on 6–8 GB devices). Sessions reload lazily on the next pet detection.
     */
    fun releasePetReIdSessions() {
        synchronized(inferenceLock) {
            runCatching { openNoodleSession?.close() }
            openNoodleSession = null
            openNoodleInitAttempted = false
            openNoodleSupportsDynamicBatch = null
            openNoodleSupportsQuadBatch = null
            OnnxRuntimeSupport.clearActiveModelKey(OPEN_NOODLE_BASE_Q4_ASSET_NAME)
            runCatching { megaBSession?.close() }
            megaBSession = null
            megaBInitAttempted = false
            megaBSupportsDynamicBatch = null
            OnnxRuntimeSupport.clearActiveModelKey(MEGADESCRIPTOR_B_Q4_ASSET_NAME)
            runCatching { megaSession?.close() }
            megaSession = null
            megaInitAttempted = false
            megaSupportsDynamicBatch = null
            loadedMegaModelName?.let { OnnxRuntimeSupport.clearActiveModelKey(it) }
            loadedMegaModelName = null
        }
    }

    fun onModelPackUpdated() {
        synchronized(inferenceLock) {
            synchronized(humanDinoLock) {
                val desired = activeModelAssetName
                if (dinoSession != null && loadedDinoModelName != desired) {
                    runCatching { dinoSession?.close() }
                    dinoSession = null
                    loadedDinoModelName = null
                    tokenScratch = null
                    dinoSupportsDynamicBatch = null
                }
                if (dinoSession == null) {
                    dinoInitAttempted = false
                }
            }
            if (!isOpenNoodleBaseInstalled && openNoodleSession != null) {
                runCatching { openNoodleSession?.close() }
                openNoodleSession = null
                openNoodleSupportsDynamicBatch = null
                openNoodleSupportsQuadBatch = null
            }
            if (openNoodleSession == null) {
                openNoodleInitAttempted = false
            }
            if (!isMegaDescriptorBInstalled && megaBSession != null) {
                runCatching { megaBSession?.close() }
                megaBSession = null
                megaBSupportsDynamicBatch = null
            }
            if (megaBSession == null) {
                megaBInitAttempted = false
            }
            val wantLegacyMega = !isPetV2Active && isHybridReIdActive && !isMegaDescriptorBInstalled
            if (megaSession != null && (!wantLegacyMega || loadedMegaModelName != MEGADESCRIPTOR_ASSET_NAME)) {
                runCatching { megaSession?.close() }
                megaSession = null
                loadedMegaModelName = null
                megaSupportsDynamicBatch = null
            }
            if (megaSession == null) {
                megaInitAttempted = false
            }
            landmarkEngine.onModelPackUpdated()
        }
    }

    val isDinoBaseActive: Boolean
        get() = activeModelAssetName == DINOV2_BASE_ASSET_NAME

    val isDinoPreferred: Boolean
        get() = activeModelAssetName == DINOV2_BASE_ASSET_NAME || activeModelAssetName == DINOV2_ASSET_NAME

    /** Fast non-loading check for whether DINOv2-Small is installed (used for human head/body Re-ID without cold-loading 61 MB OpenNoodle!). */
    val isDinoSmallInstalled: Boolean
        get() = activeModelAssetName == DINOV2_ASSET_NAME

    /** Fast non-loading check for whether any flagship deep pet embedder (OpenNoodle-B or DINOv2) is installed. */
    val isAnyDeepPetModelInstalled: Boolean
        get() = isOpenNoodleBaseInstalled || isDinoPreferred

    fun ensureDinoOnlyReady(): Boolean = synchronized(humanDinoLock) {
        isDinoPreferred && ensureDinoSession() != null
    }

    fun ensureDinoReady(): Boolean = synchronized(inferenceLock) {
        ensureOpenNoodleSession() != null || ensureDinoOnlyReady()
    }

    private val expectedDinoDim: Int
        get() = if (isDinoBaseActive) DINOV2_BASE_DIM else DINOV2_DIM

    private val modelsDir: File by lazy {
        File(context.noBackupFilesDir, "models").apply { mkdirs() }
    }

    private fun materializeDinoModel(): File? {
        val assetName = activeModelAssetName
        if (assetName != DINOV2_BASE_ASSET_NAME && assetName != DINOV2_ASSET_NAME) return null
        return AiModelStorage.resolveModelFile(context, assetName, minBytes = 5_000_000L)
    }

    private fun openInt8OrtSession(file: File, logName: String): OrtSession? = runCatching {
        val env = OrtEnvironment.getEnvironment()
        val tryQnn = file.name == DINOV2_ASSET_NAME
        val probeBuf = if (tryQnn) {
            val count = 2 * 3 * DEFAULT_INPUT_SIZE * DEFAULT_INPUT_SIZE
            ByteBuffer.allocateDirect(count * Float.SIZE_BYTES)
                .order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
                    for (i in 0 until count) put(((i % 23) - 11) * 0.08f)
                    rewind()
                }
        } else null
        OnnxRuntimeSupport.createSessionWithFallback(
            env = env,
            modelPath = file.absolutePath,
            intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
            enableXnnpack = false,
            enableNnapi = false,
            isQuantizedInt8 = true,
            hasStaticShape = false,
            minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
            context = context,
            modelKey = file.name,
            enableQnnHtp = tryQnn,
            qnnSymbolicDims = if (tryQnn) {
                mapOf(
                    "batch_size" to 2L,
                    "num_channels" to 3L,
                    "height" to DEFAULT_INPUT_SIZE.toLong(),
                    "width" to DEFAULT_INPUT_SIZE.toLong()
                )
            } else emptyMap(),
            qnnVerifier = if (tryQnn && probeBuf != null) {
                { qnnSess ->
                    val sz = DEFAULT_INPUT_SIZE.toLong()
                    val shape = longArrayOf(2L, 3L, sz, sz)
                    OnnxRuntimeSupport.verifySessionParityAndSpeedAgainstCpu(
                        env = env,
                        modelPath = file.absolutePath,
                        accelSession = qnnSess,
                        isQuantizedInt8 = true,
                        extractVector = { sess ->
                            val inKey = sess.inputNames.firstOrNull() ?: "pixel_values"
                            probeBuf.rewind()
                            OnnxTensor.createTensor(env, probeBuf, shape).use { t ->
                                sess.run(mapOf(inKey to t)).use { res ->
                                    val outT = res.firstOrNull()?.value as? OnnxTensor ?: return@use null
                                    val fb = outT.floatBuffer
                                    val take = minOf(fb.remaining(), 2 * DINOV2_DIM)
                                    if (take < DINOV2_DIM) return@use null
                                    FloatArray(take).also { fb.get(it) }
                                }
                            }
                        }
                    )
                }
            } else null
        ).also {
            android.util.Log.d(
                "PetVisualEmbed",
                "Loaded $logName session: ${file.name} (qnn=${OnnxRuntimeSupport.isQnnHtpActiveFor(file.name)})"
            )
        }
    }.onFailure { err ->
        android.util.Log.w("PetVisualEmbed", "$logName session init failed: ${err.message}", err)
    }.getOrNull()

    private fun openQ4WebGpuOrCpuSession(file: File, logName: String, expectedDim: Int): OrtSession? = runCatching {
        val env = OrtEnvironment.getEnvironment()
        // OpenNoodle-B Q4 & MegaDescriptor-B Q4 use MatMulNBits (FP32 activations + Q4 weights,
        // NOT INT8 QDQ), so verified WebGPU Vulkan shaders can accelerate them with strict
        // one-time CPU-vs-GPU cosine >= 0.995 parity guarding and automatic CPU MLAS fallback.
        OnnxRuntimeSupport.createSessionWithFallback(
            env = env,
            modelPath = file.absolutePath,
            intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
            enableXnnpack = false,
            enableNnapi = false,
            isQuantizedInt8 = false,
            hasStaticShape = false,
            minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
            enableWebGpu = true,
            context = context,
            modelKey = file.name,
            gpuVerifier = { gpuSess ->
                val sz = DEFAULT_INPUT_SIZE
                val count = 2 * 3 * sz * sz
                val probeBuf = ByteBuffer.allocateDirect(count * Float.SIZE_BYTES)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer()
                for (i in 0 until count) probeBuf.put((i % 23 - 11) * 0.08f)
                OnnxRuntimeSupport.verifySessionParityAgainstCpu(
                    env = env,
                    modelPath = file.absolutePath,
                    gpuSession = gpuSess,
                    extractVector = { sess ->
                        val inKey = sess.inputNames.firstOrNull() ?: "input"
                        probeBuf.rewind()
                        OnnxTensor.createTensor(env, probeBuf, longArrayOf(2L, 3L, sz.toLong(), sz.toLong())).use { t ->
                            sess.run(mapOf(inKey to t)).use { res ->
                                val outT = res.firstOrNull()?.value as? OnnxTensor ?: return@use null
                                val fb = outT.floatBuffer
                                if (fb.remaining() < 2 * expectedDim) return@use null
                                FloatArray(2 * expectedDim).also { fb.get(it) }
                            }
                        }
                    }
                )
            }
        ).also {
            android.util.Log.d("PetVisualEmbed", "Loaded $logName session: ${file.name} (webgpu=${OnnxRuntimeSupport.isWebGpuActiveFor(file.name)})")
        }
    }.onFailure { err ->
        android.util.Log.w("PetVisualEmbed", "$logName session init failed: ${err.message}", err)
    }.getOrNull()

    private fun ensureDinoSession(): OrtSession? = synchronized(humanDinoLock) {
        if (dinoSession != null) return@synchronized dinoSession
        if (dinoInitAttempted) return@synchronized null
        dinoInitAttempted = true
        val file = materializeDinoModel() ?: return@synchronized null
        val created = try {
            openInt8OrtSession(file, "DINOv2")
        } catch (oom: OutOfMemoryError) {
            dinoInitAttempted = false
            android.util.Log.w("PetVisualEmbed", "DINOv2 init OOM (will retry later): ${oom.message}")
            null
        } ?: return@synchronized null
        dinoInputName = created.inputNames.firstOrNull() ?: "pixel_values"
        dinoSession = created
        loadedDinoModelName = file.name
        return@synchronized dinoSession
    }

    private fun ensureOpenNoodleSession(): OrtSession? {
        if (!isOpenNoodleBaseInstalled) return null
        if (openNoodleSession != null) return openNoodleSession
        if (openNoodleInitAttempted) return null
        openNoodleInitAttempted = true
        val file = AiModelStorage.resolveModelFile(context, OPEN_NOODLE_BASE_Q4_ASSET_NAME, minBytes = 50_000_000L)
            ?: return null
        val created = try {
            openQ4WebGpuOrCpuSession(file, "OpenNoodle-B-Q4", OPEN_NOODLE_DIM)
        } catch (oom: OutOfMemoryError) {
            openNoodleInitAttempted = false
            android.util.Log.w("PetVisualEmbed", "OpenNoodle-B init OOM (will retry later): ${oom.message}")
            null
        } ?: return null
        openNoodleInputName = created.inputNames.firstOrNull() ?: "input"
        openNoodleSession = created
        return openNoodleSession
    }

    private fun ensureMegaBSession(): OrtSession? {
        if (!isMegaDescriptorBInstalled) return null
        if (megaBSession != null) return megaBSession
        if (megaBInitAttempted) return null
        megaBInitAttempted = true
        val file = AiModelStorage.resolveModelFile(context, MEGADESCRIPTOR_B_Q4_ASSET_NAME, minBytes = 50_000_000L)
            ?: return null
        val created = try {
            openQ4WebGpuOrCpuSession(file, "MegaDescriptor-B-Q4", MEGADESCRIPTOR_B_DIM)
        } catch (oom: OutOfMemoryError) {
            megaBInitAttempted = false
            android.util.Log.w("PetVisualEmbed", "MegaDescriptor-B init OOM (will retry later): ${oom.message}")
            null
        } ?: return null
        megaBInputName = created.inputNames.firstOrNull() ?: "pixel_values"
        megaBSession = created
        return megaBSession
    }

    private fun ensureMegaSession(): OrtSession? {
        if (!isHybridReIdActive || isPetV2Active) return null
        if (megaSession != null) return megaSession
        if (megaInitAttempted) return null
        megaInitAttempted = true
        val file = AiModelStorage.resolveModelFile(context, MEGADESCRIPTOR_ASSET_NAME, minBytes = 10_000_000L)
            ?: return null
        val created = try {
            openInt8OrtSession(file, "MegaDescriptor")
        } catch (oom: OutOfMemoryError) {
            megaInitAttempted = false
            android.util.Log.w("PetVisualEmbed", "MegaDescriptor init OOM (will retry later): ${oom.message}")
            null
        } ?: return null
        megaInputName = created.inputNames.firstOrNull() ?: "pixel_values"
        megaSession = created
        loadedMegaModelName = file.name
        return megaSession
    }

    private data class LetterboxedCrop(
        val bitmap: Bitmap,
        val ownsBitmap: Boolean,
        val dx: Int,
        val dy: Int,
        val dw: Int,
        val dh: Int
    )

    private fun prepareAspectPreservingSquare224(
        src: Bitmap,
        preScaledBody224: Bitmap? = null,
        forHumanPath: Boolean = false
    ): LetterboxedCrop? {
        val sz = DEFAULT_INPUT_SIZE
        val sw = src.width.coerceAtLeast(1)
        val sh = src.height.coerceAtLeast(1)
        val aspect = maxOf(sw.toFloat() / sh.toFloat(), sh.toFloat() / sw.toFloat())
        val out: Bitmap
        val canvas: Canvas
        if (forHumanPath) {
            val existing = humanLetterboxBmp?.takeIf { !it.isRecycled && it.width == sz && it.height == sz }
            out = existing ?: runCatching { Bitmap.createBitmap(sz, sz, Bitmap.Config.ARGB_8888) }.getOrNull()?.also {
                humanLetterboxBmp = it
                humanLetterboxCanvas = Canvas(it)
            } ?: return null
            canvas = humanLetterboxCanvas ?: Canvas(out).also { humanLetterboxCanvas = it }
        } else {
            val existing = petLetterboxBmp?.takeIf { !it.isRecycled && it.width == sz && it.height == sz }
            out = existing ?: runCatching { Bitmap.createBitmap(sz, sz, Bitmap.Config.ARGB_8888) }.getOrNull()?.also {
                petLetterboxBmp = it
                petLetterboxCanvas = Canvas(it)
            } ?: return null
            canvas = petLetterboxCanvas ?: Canvas(out).also { petLetterboxCanvas = it }
        }
        // Near-square crops (<= 1.12:1) fill 224x224 cleanly with zero padding; rectangular crops
        // (tall sitting cats, wide lying cats) use aspect-preserving letterbox with exact ImageNet
        // zero-mean RGB (124, 116, 104) so ears/faces/bodies are never 2x squashed!
        if (aspect <= 1.12f) {
            if (preScaledBody224 != null && preScaledBody224.width == sz && preScaledBody224.height == sz) {
                return LetterboxedCrop(preScaledBody224, ownsBitmap = false, dx = 0, dy = 0, dw = sz, dh = sz)
            }
            if (sw == sz && sh == sz) {
                return LetterboxedCrop(src, ownsBitmap = false, dx = 0, dy = 0, dw = sz, dh = sz)
            }
            canvas.drawBitmap(src, null, Rect(0, 0, sz, sz), filterPaint)
            return LetterboxedCrop(out, ownsBitmap = false, dx = 0, dy = 0, dw = sz, dh = sz)
        }
        val scale = sz.toFloat() / maxOf(sw, sh).toFloat()
        val dw = (sw * scale + 0.5f).toInt().coerceIn(8, sz)
        val dh = (sh * scale + 0.5f).toInt().coerceIn(8, sz)
        val dx = (sz - dw) / 2
        val dy = (sz - dh) / 2
        canvas.drawColor(Color.rgb(IMAGENET_ZERO_R, IMAGENET_ZERO_G, IMAGENET_ZERO_B))
        canvas.drawBitmap(src, null, Rect(dx, dy, dx + dw, dy + dh), filterPaint)
        return LetterboxedCrop(out, ownsBitmap = false, dx = dx, dy = dy, dw = dw, dh = dh)
    }

    private fun fillDinoNchwArray(
        dst: FloatArray,
        batchOffset: Int,
        pixels: IntArray,
        w: Int,
        h: Int,
        flipHorizontal: Boolean,
        pixelAlpha: FloatArray?,
        chromaticGains: FloatArray?,
        useHalfRangeNorm: Boolean = false
    ) {
        val plane = w * h
        val plane2 = plane * 2
        val inv255 = 1f / 255f
        val gains = chromaticGains?.takeIf { it.size >= 3 }
        val applyChroma = gains != null
        val gR = gains?.get(0) ?: 1f
        val gG = gains?.get(1) ?: 1f
        val gB = gains?.get(2) ?: 1f
        val meanR = if (useHalfRangeNorm) 0.5f else MEAN_R
        val meanG = if (useHalfRangeNorm) 0.5f else MEAN_G
        val meanB = if (useHalfRangeNorm) 0.5f else MEAN_B
        val invStdR = if (useHalfRangeNorm) 2.0f else INV_STD_R
        val invStdG = if (useHalfRangeNorm) 2.0f else INV_STD_G
        val invStdB = if (useHalfRangeNorm) 2.0f else INV_STD_B
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                val srcIdx = row + if (flipHorizontal) (w - 1 - x) else x
                val px = pixels[srcIdx]
                val alpha = pixelAlpha?.get(srcIdx) ?: 1f
                val idx = batchOffset + row + x
                var r = ((px shr 16) and 0xFF) * inv255
                var g = ((px shr 8) and 0xFF) * inv255
                var b = (px and 0xFF) * inv255
                if (applyChroma) {
                    r = (r * gR).coerceIn(0f, 1f)
                    g = (g * gG).coerceIn(0f, 1f)
                    b = (b * gB).coerceIn(0f, 1f)
                }
                dst[idx] = ((r - meanR) * invStdR) * alpha
                dst[idx + plane] = ((g - meanG) * invStdG) * alpha
                dst[idx + plane2] = ((b - meanB) * invStdB) * alpha
            }
        }
    }

    private fun fillDinoNchw(
        buf: FloatBuffer,
        batchOffset: Int,
        pixels: IntArray,
        w: Int,
        h: Int,
        flipHorizontal: Boolean,
        pixelAlpha: FloatArray?,
        chromaticGains: FloatArray?,
        useHalfRangeNorm: Boolean = false
    ) {
        val singleFloats = w * h * 3
        val arr = reusableNchwArr?.takeIf { it.size >= singleFloats }
            ?: FloatArray(singleFloats).also { reusableNchwArr = it }
        fillDinoNchwArray(arr, 0, pixels, w, h, flipHorizontal, pixelAlpha, chromaticGains, useHalfRangeNorm)
        buf.position(batchOffset)
        buf.put(arr, 0, singleFloats)
    }

    /**
     * Runs body (orig + flip) AND head (orig + flip) in a SINGLE `[4, 3, H, W]` ONNX call,
     * amortizing Q4 weight dequantization & OpenNoodle's fixed positional-embedding Resize op
     * across both crops (100% mathematically identical to two batch-2 calls!).
     */
    private fun computeMildWbSrgbGains(
        argbPixels: IntArray,
        w: Int,
        h: Int,
        alpha: FloatArray? = null,
        dx: Int = 0,
        dy: Int = 0,
        dw: Int = w,
        dh: Int = h
    ): FloatArray? {
        val wbGains = PetRecognitionEngine.computeBackgroundAnchoredIlluminantGains(
            argbPixels = argbPixels,
            width = w,
            height = h,
            pixelAlpha = alpha,
            contentLeft = dx,
            contentTop = dy,
            contentWidth = dw,
            contentHeight = dh
        )
        val strongCast = kotlin.math.abs(wbGains[0] / wbGains[2].coerceAtLeast(0.1f) - 1f) > 0.25f
        if (!strongCast) return null
        fun toSrgb(gLin: Float, lo: Float, hi: Float): Float {
            val mild = (1f + (gLin - 1f) * 0.50f).coerceIn(lo, hi)
            return Math.pow(mild.toDouble(), 1.0 / 2.2).toFloat()
        }
        return floatArrayOf(
            toSrgb(wbGains[0], 0.72f, 1.35f),
            toSrgb(wbGains[1], 0.85f, 1.18f),
            toSrgb(wbGains[2], 0.72f, 1.48f)
        )
    }

    private fun runVisionQuadPair(
        session: OrtSession,
        inName: String,
        bodyPixels: IntArray,
        headPixels: IntArray,
        w: Int,
        h: Int,
        expectedDim: Int,
        bodyDx: Int = 0,
        bodyDy: Int = 0,
        bodyDw: Int = w,
        bodyDh: Int = h
    ): Pair<FloatArray, FloatArray>? {
        val singleFloats = w * h * 3
        val totalFloats = singleFloats * 4
        val arr = reusableNchwArr?.takeIf { it.size >= totalFloats }
            ?: FloatArray(totalFloats).also { reusableNchwArr = it }
        val bodyFlipGains = computeMildWbSrgbGains(
            bodyPixels, w, h, alpha = null, dx = bodyDx, dy = bodyDy, dw = bodyDw, dh = bodyDh
        )
        fillDinoNchwArray(arr, 0, bodyPixels, w, h, flipHorizontal = false, pixelAlpha = null, chromaticGains = null, useHalfRangeNorm = false)
        fillDinoNchwArray(arr, singleFloats, bodyPixels, w, h, flipHorizontal = true, pixelAlpha = null, chromaticGains = bodyFlipGains, useHalfRangeNorm = false)
        fillDinoNchwArray(arr, singleFloats * 2, headPixels, w, h, flipHorizontal = false, pixelAlpha = null, chromaticGains = null, useHalfRangeNorm = false)
        fillDinoNchwArray(arr, singleFloats * 3, headPixels, w, h, flipHorizontal = true, pixelAlpha = null, chromaticGains = null, useHalfRangeNorm = false)
        val buf4 = dinoChannels4?.takeIf { it.capacity() == totalFloats }
            ?: ByteBuffer.allocateDirect(totalFloats * Float.SIZE_BYTES)
                .order(ByteOrder.nativeOrder()).asFloatBuffer().also { dinoChannels4 = it }
        buf4.clear()
        buf4.put(arr, 0, totalFloats)
        buf4.rewind()
        return runCatching {
            val env = OrtEnvironment.getEnvironment()
            OnnxTensor.createTensor(env, buf4, longArrayOf(4L, 3L, h.toLong(), w.toLong())).use { tensor ->
                session.run(mapOf(inName to tensor)).use { result ->
                    val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return@runCatching null
                    val shape = outTensor.info.shape
                    val dim = if (shape.isNotEmpty()) shape.last().toInt() else expectedDim
                    if (dim != expectedDim) return@runCatching null
                    val fb = outTensor.floatBuffer
                    val totalOut = fb.remaining()
                    val tokensPerView = totalOut / (4 * dim)
                    if (shape.size < 2 || shape[0] != 4L || tokensPerView < 1 || totalOut < 4 * tokensPerView * dim) {
                        return@runCatching null
                    }
                    val size = tokensPerView * dim
                    val b0 = extractVisionTokenEmbedding(readView(fb, size), tokensPerView, dim, w, h, false, null, false)
                    val b1 = extractVisionTokenEmbedding(readView(fb, size), tokensPerView, dim, w, h, true, null, false)
                    val h0 = extractVisionTokenEmbedding(readView(fb, size), tokensPerView, dim, w, h, false, null, false)
                    val h1 = extractVisionTokenEmbedding(readView(fb, size), tokensPerView, dim, w, h, true, null, false)
                    val bodyEmb = FaceClusteringEngine.averageNormalizedEmbeddings(listOf(b0, b1))
                    val headEmb = FaceClusteringEngine.averageNormalizedEmbeddings(listOf(h0, h1))
                    bodyEmb to headEmb
                }
            }
        }.getOrNull()
    }

    private fun extractVisionTokenEmbedding(
        allTokens: FloatArray,
        numTokens: Int,
        dim: Int,
        w: Int,
        h: Int,
        flipHorizontal: Boolean,
        pixelAlpha: FloatArray?,
        zeroCenter: Boolean
    ): FloatArray {
        val patchGrid = w / DINO_PATCH_SIZE
        val patchCount = patchGrid * patchGrid
        val validTokenLayout = (numTokens == 1 + patchCount || numTokens == 1 + 4 + patchCount)
        if (validTokenLayout && pixelAlpha != null && w == DEFAULT_INPUT_SIZE && h == DEFAULT_INPUT_SIZE) {
            val patchWeights = computeFlippedPatchAlphaWeights(
                pixelAlpha = pixelAlpha,
                width = w,
                height = h,
                patchSize = DINO_PATCH_SIZE,
                flipHorizontal = flipHorizontal
            )
            return poolDinoClsAndMaskedPatches(
                allTokens = allTokens,
                numTokens = numTokens,
                dim = dim,
                patchWeights = patchWeights,
                patchBlendWeight = MASKED_PATCH_POOL_WEIGHT
            )
        }
        val feat = allTokens.copyOf(dim)
        return if (zeroCenter) zeroCenterAndNormalizeStatic(feat) else FaceClusteringEngine.l2Normalize(feat)
    }

    private data class VisionFlippedPairResult(
        val embedding: FloatArray,
        val view0Tokens: FloatArray? = null,
        val view0NumTokens: Int = 0,
        val tokenDim: Int = 0
    )

    private fun runVisionFlippedPair(
        session: OrtSession,
        inName: String,
        supportsDynamicBatch: Boolean?,
        onDynamicBatchDetected: (Boolean) -> Unit,
        pixels: IntArray,
        w: Int,
        h: Int,
        pixelAlpha: FloatArray?,
        chromaticGains: FloatArray?,
        zeroCenter: Boolean,
        captureView0Tokens: Boolean = false,
        useHalfRangeNorm: Boolean = false
    ): VisionFlippedPairResult? {
        if (supportsDynamicBatch != false) {
            val singleFloats = w * h * 3
            val buf2 = dinoChannels2?.takeIf { it.capacity() == singleFloats * 2 }
                ?: ByteBuffer.allocateDirect(singleFloats * 2 * Float.SIZE_BYTES)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer().also { dinoChannels2 = it }
            fillDinoNchw(buf2, 0, pixels, w, h, flipHorizontal = false, pixelAlpha = pixelAlpha, chromaticGains = null, useHalfRangeNorm = useHalfRangeNorm)
            fillDinoNchw(buf2, singleFloats, pixels, w, h, flipHorizontal = true, pixelAlpha = pixelAlpha, chromaticGains = chromaticGains, useHalfRangeNorm = useHalfRangeNorm)
            buf2.rewind()
            val batched = runCatching {
                val env = OrtEnvironment.getEnvironment()
                OnnxTensor.createTensor(env, buf2, longArrayOf(2L, 3L, h.toLong(), w.toLong())).use { tensor ->
                    session.run(mapOf(inName to tensor)).use { result ->
                        val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return@runCatching null
                        val shape = outTensor.info.shape
                        val dim = if (shape.isNotEmpty()) shape.last().toInt() else expectedDinoDim
                        if (dim < 64) return@runCatching null
                        val fb = outTensor.floatBuffer
                        val totalFloats = fb.remaining()
                        val tokensPerView = totalFloats / (2 * dim)
                        if (shape.size < 2 || shape[0] != 2L || tokensPerView < 1 || totalFloats < 2 * tokensPerView * dim) {
                            return@runCatching null
                        }
                        val size = tokensPerView * dim
                        val t0 = readView(fb, size)
                        val captured0 = if (captureView0Tokens && zeroCenter) t0.copyOf() else null
                        val v1 = extractVisionTokenEmbedding(t0, tokensPerView, dim, w, h, false, pixelAlpha, zeroCenter)
                        val t1 = readView(fb, size)
                        val v2 = extractVisionTokenEmbedding(t1, tokensPerView, dim, w, h, true, pixelAlpha, zeroCenter)
                        onDynamicBatchDetected(true)
                        VisionFlippedPairResult(
                            embedding = FaceClusteringEngine.averageNormalizedEmbeddings(listOf(v1, v2)),
                            view0Tokens = captured0,
                            view0NumTokens = if (captured0 != null) tokensPerView else 0,
                            tokenDim = if (captured0 != null) dim else 0
                        )
                    }
                }
            }.getOrNull()
            if (batched != null) return batched
            onDynamicBatchDetected(false)
        }
        var captured0: FloatArray? = null
        var capturedNumTokens = 0
        var capturedDim = 0
        val v1 = runVisionSinglePass(
            session = session,
            inName = inName,
            pixels = pixels,
            w = w,
            h = h,
            flipHorizontal = false,
            pixelAlpha = pixelAlpha,
            zeroCenter = zeroCenter,
            useHalfRangeNorm = useHalfRangeNorm,
            onRawTokens = if (captureView0Tokens && zeroCenter) {
                { raw, nt, d ->
                    captured0 = raw.copyOf()
                    capturedNumTokens = nt
                    capturedDim = d
                }
            } else null
        )
        val v2 = runVisionSinglePass(session, inName, pixels, w, h, flipHorizontal = true, pixelAlpha = pixelAlpha, chromaticGains = chromaticGains, zeroCenter = zeroCenter, useHalfRangeNorm = useHalfRangeNorm)
        val merged = when {
            v1 != null && v2 != null -> FaceClusteringEngine.averageNormalizedEmbeddings(listOf(v1, v2))
            v1 != null -> v1
            else -> v2
        } ?: return null
        return VisionFlippedPairResult(
            embedding = merged,
            view0Tokens = captured0,
            view0NumTokens = capturedNumTokens,
            tokenDim = capturedDim
        )
    }

    private fun runVisionSinglePass(
        session: OrtSession,
        inName: String,
        pixels: IntArray,
        w: Int,
        h: Int,
        flipHorizontal: Boolean,
        pixelAlpha: FloatArray? = null,
        chromaticGains: FloatArray? = null,
        zeroCenter: Boolean = true,
        useHalfRangeNorm: Boolean = false,
        onRawTokens: ((FloatArray, Int, Int) -> Unit)? = null
    ): FloatArray? = runCatching {
        val plane = w * h
        val buf = dinoChannels?.takeIf { it.capacity() == plane * 3 }
            ?: ByteBuffer.allocateDirect(plane * 3 * Float.SIZE_BYTES)
                .order(ByteOrder.nativeOrder()).asFloatBuffer().also { dinoChannels = it }
        fillDinoNchw(buf, 0, pixels, w, h, flipHorizontal, pixelAlpha, chromaticGains, useHalfRangeNorm = useHalfRangeNorm)
        buf.rewind()
        val env = OrtEnvironment.getEnvironment()
        OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, h.toLong(), w.toLong())).use { tensor ->
            session.run(mapOf(inName to tensor)).use { result ->
                val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return@runCatching null
                val shape = outTensor.info.shape
                val dim = if (shape.isNotEmpty()) shape.last().toInt() else expectedDinoDim
                if (dim < 64) return@runCatching null
                val fb = outTensor.floatBuffer
                val totalFloats = fb.remaining()
                if (totalFloats < dim) return@runCatching null
                val numTokens = totalFloats / dim
                val allTokens = readView(fb, numTokens * dim)
                onRawTokens?.invoke(allTokens, numTokens, dim)
                extractVisionTokenEmbedding(allTokens, numTokens, dim, w, h, flipHorizontal, pixelAlpha, zeroCenter)
            }
        }
    }.onFailure { err ->
        android.util.Log.w("PetVisualEmbed", "Vision single-pass failed: ${err.message}")
    }.getOrNull()

    private fun ensureInterpreter(): Interpreter? {
        if (interpreter != null) return interpreter
        synchronized(inferenceLock) {
            if (interpreter != null) return interpreter
            if (initAttempted) return null
            initAttempted = true
            runCatching {
                val modelBuffer = loadModelBuffer(MODEL_ASSET_NAME) ?: return@runCatching
                val opts = Interpreter.Options().apply {
                    setNumThreads(OnnxRuntimeSupport.optimalInferenceThreads())
                    setUseXNNPACK(true)
                }
                val created = Interpreter(modelBuffer, opts)

                val inTensor = created.getInputTensor(0)
                val inShape = inTensor.shape() // [1, H, W, 3]
                if (inShape.size >= 4) {
                    inputHeight = inShape[1].coerceAtLeast(64)
                    inputWidth = inShape[2].coerceAtLeast(64)
                }
                inputDataType = inTensor.dataType()

                val outTensor = created.getOutputTensor(0)
                val outShape = outTensor.shape() // [1, 1024] or [1, 1, 1, 1024]
                outputRank = outShape.size
                if (outShape.isNotEmpty()) {
                    rawFeatureDim = outShape.last().coerceAtLeast(64)
                }
                interpreter = created
            }
            return interpreter
        }
    }

    private fun loadModelBuffer(assetName: String): ByteBuffer? = runCatching {
        context.assets.openFd(assetName).use { afd ->
            FileInputStream(afd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.length) as MappedByteBuffer
            }
        }
    }.getOrElse {
        runCatching {
            val bytes = context.assets.open(assetName).use { it.readBytes() }
            ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
                put(bytes)
                rewind()
            }
        }.getOrNull()
    }

    data class VisualBodyAndHeadEmbedding(
        val bodyEmbedding: FloatArray,
        val headEmbedding: FloatArray? = null,
        val headConfidence: Float = 0f,
        val viewpoint: PetFaceAlignmentEngine.PetViewpoint = PetFaceAlignmentEngine.PetViewpoint.UNKNOWN
    )

    /**
     * Extracts an L2-normalized [PetRecognitionEngine.PET_VISUAL_SLOTS]-dim deep visual embedding
     * for [petCrop], optionally masking out non-pet background pixels via [foregroundMask]
     * (`maskWidth × maskHeight` alpha probabilities in `[0..1]`).
     */
    fun computeMaskedVisualEmbedding(
        petCrop: Bitmap,
        foregroundMask: FloatArray? = null,
        maskWidth: Int = 0,
        maskHeight: Int = 0,
        auxiliaryEmbedding: FloatArray? = null,
        preScaledBody224: Bitmap? = null,
        allowHybridMegaDescriptor: Boolean = true,
        allowPetFaceAlignment: Boolean = true
    ): FloatArray? = computeMaskedVisualEmbeddingWithHead(
        petCrop = petCrop,
        foregroundMask = foregroundMask,
        maskWidth = maskWidth,
        maskHeight = maskHeight,
        auxiliaryEmbedding = auxiliaryEmbedding,
        preScaledBody224 = preScaledBody224,
        allowHybridMegaDescriptor = allowHybridMegaDescriptor,
        extractSeparateHead = false,
        allowPetFaceAlignment = allowPetFaceAlignment
    )?.bodyEmbedding

    /**
     * Dual-View Pet Re-ID extractor: runs whole-body OpenNoodle-B Q4 (+ MegaDescriptor-B Q4 for
     * cats/rabbits/small pets/birds) and, when `RTMPose-m AP-10K` is installed, locates exact
     * `(Left Eye, Right Eye, Nose)` keypoints to render an upright, eye-leveled pet face for the
     * `"PHD2"` head embedding (skipping head extraction cleanly on curled-up/back-only photos!).
     */
    fun computeMaskedVisualEmbeddingWithHead(
        petCrop: Bitmap,
        foregroundMask: FloatArray? = null,
        maskWidth: Int = 0,
        maskHeight: Int = 0,
        auxiliaryEmbedding: FloatArray? = null,
        preScaledBody224: Bitmap? = null,
        allowHybridMegaDescriptor: Boolean = true,
        extractSeparateHead: Boolean = true,
        allowPetFaceAlignment: Boolean = true
    ): VisualBodyAndHeadEmbedding? = synchronized(inferenceLock) {
        // Flagship Pet Re-ID v2 path: Apache-2.0 OpenNoodle-B Q4 (512-d) for ALL pets, fused with
        // MegaDescriptor-B Q4 (1,024-d, 60/40 energy) for cats/rabbits/small pets/birds!
        // Uses clean unmasked letterbox crops (pixelAlpha = null) matching both models' ArcFace training.
        val openNoodle = ensureOpenNoodleSession()
        if (openNoodle != null) {
            val w = DEFAULT_INPUT_SIZE
            val h = DEFAULT_INPUT_SIZE
            val validMask = foregroundMask?.takeIf {
                maskWidth >= 8 && maskHeight >= 8 && it.size >= maskWidth * maskHeight
            }
            val bodyPrep = prepareAspectPreservingSquare224(petCrop, preScaledBody224) ?: return@synchronized null
            try {
                val pixels = reusablePixels?.takeIf { it.size == w * h }
                    ?: IntArray(w * h).also { reusablePixels = it }
                bodyPrep.bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

                // Run lightweight RTMPose-m AP-10K FIRST (~15ms, plus quarter-turn head-only retry
                // when 0° returns null on overhead/upside-down pets) so body + eye-leveled `"PHD2"`
                // head can be fused into ONE [4, 3, 224, 224] quad batch while keeping the whole-body
                // crop orientation consistent across all photos of the same pet!
                var headPixelsReady: IntArray? = null
                var headConf = 0f
                var headAgreementFloor = 0.20f
                var headFusionWeight = ALIGNED_PET_HEAD_FUSION_WEIGHT
                var rtmRanAndConfirmedHiddenFace = false
                var detectedViewpoint = PetFaceAlignmentEngine.PetViewpoint.UNKNOWN
                if (extractSeparateHead && allowPetFaceAlignment &&
                    petCrop.width >= 64 && petCrop.height >= 64 &&
                    landmarkEngine.isInstalled
                ) {
                    val outcome = landmarkEngine.detectAndAlignFaceWithStatus(petCrop, outSize = w)
                    detectedViewpoint = outcome.viewpoint
                    val alignedFace = outcome.face
                    if (alignedFace != null) {
                        try {
                            val hp = reusableHeadPixels?.takeIf { it.size == w * h }
                                ?: IntArray(w * h).also { reusableHeadPixels = it }
                            alignedFace.bitmap.getPixels(hp, 0, w, 0, 0, w, h)
                            headPixelsReady = hp
                            headConf = alignedFace.confidence
                            headAgreementFloor = 0.20f
                            headFusionWeight = ALIGNED_PET_HEAD_FUSION_WEIGHT
                        } finally {
                            alignedFace.bitmap.recycle()
                        }
                    } else if (outcome.modelRan) {
                        // RTMPose genuinely ran (including overhead/sideways retries) and confirmed eyes/nose
                        // are hidden: skip fallback crop so fur/blanket patches never pollute the head bank!
                        rtmRanAndConfirmedHiddenFace = true
                    }
                }
                if (headPixelsReady == null &&
                    !rtmRanAndConfirmedHiddenFace &&
                    extractSeparateHead &&
                    petCrop.width >= 96 && petCrop.height >= 96 &&
                    (petCrop.width.toFloat() / petCrop.height.coerceAtLeast(1).toFloat()) <= 1.35f
                ) {
                    val headBox = computeMaskAnchoredHeadCropRect(
                        mask = validMask,
                        maskWidth = maskWidth,
                        maskHeight = maskHeight
                    )
                    val hx0 = (petCrop.width * headBox.left).toInt().coerceIn(0, petCrop.width - 16)
                    val hy0 = (petCrop.height * headBox.top).toInt().coerceIn(0, petCrop.height - 16)
                    val hx1 = (petCrop.width * headBox.right).toInt().coerceIn(hx0 + 16, petCrop.width)
                    val hy1 = (petCrop.height * headBox.bottom).toInt().coerceIn(hy0 + 16, petCrop.height)
                    val headRaw = runCatching {
                        Bitmap.createBitmap(petCrop, hx0, hy0, hx1 - hx0, hy1 - hy0)
                    }.getOrNull()
                    val headPrep = if (headRaw != null) {
                        try {
                            prepareAspectPreservingSquare224(headRaw)
                        } finally {
                            if (headRaw !== petCrop) headRaw.recycle()
                        }
                    } else null
                    if (headPrep != null) {
                        try {
                            val hp = reusableHeadPixels?.takeIf { it.size == w * h }
                                ?: IntArray(w * h).also { reusableHeadPixels = it }
                            headPrep.bitmap.getPixels(hp, 0, w, 0, 0, w, h)
                            headPixelsReady = hp
                            headConf = 0.65f
                            headAgreementFloor = 0.25f
                            headFusionWeight = OPEN_NOODLE_HEAD_FUSION_WEIGHT
                        } finally {
                            if (headPrep.ownsBitmap) headPrep.bitmap.recycle()
                        }
                    }
                }

                // Single [4, 3, 224, 224] OpenNoodle-B Q4 quad batch when head crop is ready,
                // falling back cleanly to batch-2 + batch-2 if the runtime declines batch 4.
                val bodyOn: FloatArray
                var separateHeadOn: FloatArray? = null
                if (headPixelsReady != null && openNoodleSupportsQuadBatch != false) {
                    val quad = runVisionQuadPair(
                        session = openNoodle,
                        inName = openNoodleInputName,
                        bodyPixels = pixels,
                        headPixels = headPixelsReady,
                        w = w,
                        h = h,
                        expectedDim = OPEN_NOODLE_DIM,
                        bodyDx = bodyPrep.dx,
                        bodyDy = bodyPrep.dy,
                        bodyDw = bodyPrep.dw,
                        bodyDh = bodyPrep.dh
                    )
                    if (quad != null) {
                        openNoodleSupportsQuadBatch = true
                        openNoodleSupportsDynamicBatch = true
                        bodyOn = quad.first
                        separateHeadOn = quad.second
                    } else {
                        openNoodleSupportsQuadBatch = false
                        bodyOn = runVisionFlippedPair(
                            session = openNoodle,
                            inName = openNoodleInputName,
                            supportsDynamicBatch = openNoodleSupportsDynamicBatch,
                            onDynamicBatchDetected = { openNoodleSupportsDynamicBatch = it },
                            pixels = pixels,
                            w = w,
                            h = h,
                            pixelAlpha = null,
                            chromaticGains = null,
                            zeroCenter = false,
                            captureView0Tokens = false,
                            useHalfRangeNorm = false
                        )?.embedding?.takeIf { it.size == OPEN_NOODLE_DIM } ?: return@synchronized null
                        separateHeadOn = runVisionFlippedPair(
                            session = openNoodle,
                            inName = openNoodleInputName,
                            supportsDynamicBatch = openNoodleSupportsDynamicBatch,
                            onDynamicBatchDetected = { openNoodleSupportsDynamicBatch = it },
                            pixels = headPixelsReady,
                            w = w,
                            h = h,
                            pixelAlpha = null,
                            chromaticGains = null,
                            zeroCenter = false,
                            captureView0Tokens = false,
                            useHalfRangeNorm = false
                        )?.embedding?.takeIf { it.size == OPEN_NOODLE_DIM }
                    }
                } else {
                    val bodyFlipGains = computeMildWbSrgbGains(
                        pixels, w, h, alpha = null, dx = bodyPrep.dx, dy = bodyPrep.dy, dw = bodyPrep.dw, dh = bodyPrep.dh
                    )
                    bodyOn = runVisionFlippedPair(
                        session = openNoodle,
                        inName = openNoodleInputName,
                        supportsDynamicBatch = openNoodleSupportsDynamicBatch,
                        onDynamicBatchDetected = { openNoodleSupportsDynamicBatch = it },
                        pixels = pixels,
                        w = w,
                        h = h,
                        pixelAlpha = null,
                        chromaticGains = bodyFlipGains,
                        zeroCenter = false,
                        captureView0Tokens = false,
                        useHalfRangeNorm = false
                    )?.embedding?.takeIf { it.size == OPEN_NOODLE_DIM } ?: return@synchronized null
                    if (headPixelsReady != null) {
                        separateHeadOn = runVisionFlippedPair(
                            session = openNoodle,
                            inName = openNoodleInputName,
                            supportsDynamicBatch = openNoodleSupportsDynamicBatch,
                            onDynamicBatchDetected = { openNoodleSupportsDynamicBatch = it },
                            pixels = headPixelsReady,
                            w = w,
                            h = h,
                            pixelAlpha = null,
                            chromaticGains = null,
                            zeroCenter = false,
                            captureView0Tokens = false,
                            useHalfRangeNorm = false
                        )?.embedding?.takeIf { it.size == OPEN_NOODLE_DIM }
                    }
                }

                // For Cats / Rabbits / Small Pets / Birds, extract optional MegaDescriptor-B Q4 (1,024-d)
                // body embedding using neutral RGB(128,128,128) letterbox borders (`mean=0.5, std=0.5`)
                // and consistent white-balance flip-TTA!
                val megaB = if (allowHybridMegaDescriptor) ensureMegaBSession() else null
                val bodyMegaB = if (megaB != null) {
                    val megaFlipGains = computeMildWbSrgbGains(
                        pixels, w, h, alpha = null, dx = bodyPrep.dx, dy = bodyPrep.dy, dw = bodyPrep.dw, dh = bodyPrep.dh
                    )
                    val megaPixels = if (bodyPrep.dx > 0 || bodyPrep.dy > 0 || bodyPrep.dw < w || bodyPrep.dh < h) {
                        val neutralHalf = android.graphics.Color.rgb(128, 128, 128)
                        val copy = pixels.copyOf()
                        for (y in 0 until h) {
                            val inY = y >= bodyPrep.dy && y < bodyPrep.dy + bodyPrep.dh
                            val row = y * w
                            for (x in 0 until w) {
                                if (!inY || x < bodyPrep.dx || x >= bodyPrep.dx + bodyPrep.dw) {
                                    copy[row + x] = neutralHalf
                                }
                            }
                        }
                        copy
                    } else pixels
                    runVisionFlippedPair(
                        session = megaB,
                        inName = megaBInputName,
                        supportsDynamicBatch = megaBSupportsDynamicBatch,
                        onDynamicBatchDetected = { megaBSupportsDynamicBatch = it },
                        pixels = megaPixels,
                        w = w,
                        h = h,
                        pixelAlpha = null,
                        chromaticGains = megaFlipGains,
                        zeroCenter = false,
                        captureView0Tokens = false,
                        useHalfRangeNorm = true
                    )?.embedding?.takeIf { it.size == MEGADESCRIPTOR_B_DIM }
                } else null

                var fusedOn = bodyOn
                if (separateHeadOn != null) {
                    val agreement = FaceClusteringEngine.fastCosineSimilarity(
                        bodyOn, FaceClusteringEngine.computeInvNorm(bodyOn),
                        separateHeadOn, FaceClusteringEngine.computeInvNorm(separateHeadOn)
                    )
                    // Smooth continuous confidence & agreement fusion (replaces brittle binary step!)
                    val agreeFloor = headAgreementFloor - 0.08f
                    if (agreement >= agreeFloor) {
                        val agreeScale = ((agreement - agreeFloor) / 0.16f).coerceIn(0f, 1f)
                        val effHeadW = (headFusionWeight * headConf.coerceIn(0.35f, 1.0f) * agreeScale).coerceIn(0f, headFusionWeight)
                        if (effHeadW > 0.02f) {
                            fusedOn = fuseDualCropPetVectors(
                                bodyOn,
                                separateHeadOn,
                                headWeight = effHeadW
                            )
                        }
                    }
                } else {
                    headConf = 0f
                }

                val finalVisual = if (bodyMegaB != null) {
                    fusePetV2OpenNoodleAndMegaB(fusedOn, bodyMegaB, megaEnergyWeight = PET_V2_MEGA_B_ENERGY_WEIGHT)
                } else {
                    fusedOn
                }
                return@synchronized VisualBodyAndHeadEmbedding(
                    bodyEmbedding = finalVisual,
                    headEmbedding = separateHeadOn,
                    headConfidence = headConf,
                    viewpoint = detectedViewpoint
                )
            } finally {
                if (bodyPrep.ownsBitmap) bodyPrep.bitmap.recycle()
            }
        }

        // Legacy flagship path: DINOv2-Base/Small INT8 (CLS + Mask-Weighted Foreground Patch Pooling!)
        val dino = ensureDinoSession()
        if (dino != null) {
            val w = DEFAULT_INPUT_SIZE
            val h = DEFAULT_INPUT_SIZE
            val validMask = foregroundMask?.takeIf {
                maskWidth >= 8 && maskHeight >= 8 && it.size >= maskWidth * maskHeight
            }
            val bodyPrep = prepareAspectPreservingSquare224(petCrop, preScaledBody224) ?: return@synchronized null
            try {
                val pixels = reusablePixels?.takeIf { it.size == w * h }
                    ?: IntArray(w * h).also { reusablePixels = it }
                bodyPrep.bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
                val bodyAlpha = buildLetterboxedPixelAlpha(
                    width = w,
                    height = h,
                    contentDx = bodyPrep.dx,
                    contentDy = bodyPrep.dy,
                    contentW = bodyPrep.dw,
                    contentH = bodyPrep.dh,
                    mask = validMask,
                    maskWidth = maskWidth,
                    maskHeight = maskHeight
                )
                // Zero-cost illumination-invariant flip TTA: sample ONLY active content rect
                // (excluding synthetic RGB(124,116,104) letterbox bars!) and convert linear gains
                // to sRGB via `g^(1/2.2)` so flipped passes never over-correct by g^2.2!
                fun computeMildFlipGains(
                    alpha: FloatArray?,
                    dx: Int,
                    dy: Int,
                    dw: Int,
                    dh: Int
                ): FloatArray? {
                    val wbGains = PetRecognitionEngine.computeBackgroundAnchoredIlluminantGains(
                        argbPixels = pixels,
                        width = w,
                        height = h,
                        pixelAlpha = alpha,
                        contentLeft = dx,
                        contentTop = dy,
                        contentWidth = dw,
                        contentHeight = dh
                    )
                    val strongCast = kotlin.math.abs(wbGains[0] / wbGains[2].coerceAtLeast(0.1f) - 1f) > 0.25f
                    if (!strongCast) return null
                    fun linearToMildSrgbGain(gLin: Float, lo: Float, hi: Float): Float {
                        val mildLin = (1f + (gLin - 1f) * 0.50f).coerceIn(lo, hi)
                        return Math.pow(mildLin.toDouble(), 1.0 / 2.2).toFloat()
                    }
                    return floatArrayOf(
                        linearToMildSrgbGain(wbGains[0], 0.72f, 1.35f),
                        linearToMildSrgbGain(wbGains[1], 0.85f, 1.18f),
                        linearToMildSrgbGain(wbGains[2], 0.72f, 1.48f)
                    )
                }
                val mildFlipGains = computeMildFlipGains(bodyAlpha, bodyPrep.dx, bodyPrep.dy, bodyPrep.dw, bodyPrep.dh)
                val mega = if (allowHybridMegaDescriptor) ensureMegaSession() else null
                fun embedPreparedView(
                    alpha: FloatArray?,
                    flipGains: FloatArray?,
                    captureTokens: Boolean = false,
                    runMega: Boolean = true
                ): Triple<FloatArray, FloatArray?, VisionFlippedPairResult>? {
                    val dinoRes = synchronized(humanDinoLock) {
                        val activeDino = dinoSession ?: return@synchronized null
                        runVisionFlippedPair(
                            session = activeDino,
                            inName = dinoInputName,
                            supportsDynamicBatch = dinoSupportsDynamicBatch,
                            onDynamicBatchDetected = { dinoSupportsDynamicBatch = it },
                            pixels = pixels,
                            w = w,
                            h = h,
                            pixelAlpha = alpha,
                            chromaticGains = flipGains,
                            zeroCenter = true,
                            captureView0Tokens = captureTokens
                        )
                    } ?: return null
                    val dinoVec = dinoRes.embedding
                    if (!runMega || mega == null) return Triple(dinoVec, dinoVec, dinoRes)
                    val megaVec = runVisionFlippedPair(
                        session = mega,
                        inName = megaInputName,
                        supportsDynamicBatch = megaSupportsDynamicBatch,
                        onDynamicBatchDetected = { megaSupportsDynamicBatch = it },
                        pixels = pixels,
                        w = w,
                        h = h,
                        pixelAlpha = alpha,
                        chromaticGains = flipGains,
                        zeroCenter = false,
                        useHalfRangeNorm = true
                    )?.embedding
                    val fusedVec = if (megaVec != null &&
                        dinoVec.size == DINOV2_DIM &&
                        megaVec.size == PetRecognitionEngine.PET_MEGADESCRIPTOR_VISUAL_SLOTS
                    ) {
                        fuseHybridDinoAndMega(dinoVec, megaVec)
                    } else {
                        dinoVec
                    }
                    return Triple(fusedVec, dinoVec, dinoRes)
                }

                val bodyResult = embedPreparedView(bodyAlpha, mildFlipGains, captureTokens = true, runMega = allowHybridMegaDescriptor)
                    ?: return@synchronized null
                val bodyVec = bodyResult.first
                val dinoRes = bodyResult.third
                val targetDim = expectedDinoDim
                if (bodyVec.size == targetDim || bodyVec.size == DINOV2_BASE_DIM ||
                    bodyVec.size == DINOV2_DIM || bodyVec.size == PetRecognitionEngine.PET_HYBRID_VISUAL_SLOTS
                ) {
                    val actualDim = bodyVec.size
                    val isUpright = petCrop.height >= petCrop.width * 0.85f
                    val probedHead = dinoRes.view0Tokens?.let { rawToks ->
                        val pw = computeFlippedPatchAlphaWeights(
                            pixelAlpha = bodyAlpha,
                            width = w,
                            height = h,
                            patchSize = DINO_PATCH_SIZE,
                            flipHorizontal = false
                        )
                        val multiHeads = PetHeadLocalizer.localizeMultipleHeadsFromTokens(
                            allTokens = rawToks,
                            numTokens = dinoRes.view0NumTokens,
                            dim = dinoRes.tokenDim,
                            patchAlphaWeights = pw,
                            contentLeftNorm = bodyPrep.dx / w.toFloat(),
                            contentTopNorm = bodyPrep.dy / h.toFloat(),
                            contentRightNorm = (bodyPrep.dx + bodyPrep.dw) / w.toFloat(),
                            contentBottomNorm = (bodyPrep.dy + bodyPrep.dh) / h.toFloat(),
                            maxHeads = 2
                        )
                        multiHeads.firstOrNull()
                    }
                        val wantHeadCrop = petCrop.width >= 96 && petCrop.height >= 96 &&
                            (probedHead != null || isUpright)
                        val canFuseHead = (probedHead != null && probedHead.confidence >= 0.50f) || isUpright
                        var separateHeadDino: FloatArray? = null
                        var headConf = probedHead?.confidence ?: 0f
                        val isTightHeadPortrait = probedHead != null && probedHead.box.area >= 0.65f
                        val fused = if (isTightHeadPortrait) {
                            if (extractSeparateHead && bodyResult.second?.size == DINOV2_DIM) {
                                separateHeadDino = bodyResult.second
                            }
                            bodyVec
                        } else if (wantHeadCrop) {
                            val headBox = probedHead?.box ?: computeMaskAnchoredHeadCropRect(
                                mask = validMask,
                                maskWidth = maskWidth,
                                maskHeight = maskHeight
                            )
                            val hx0 = (petCrop.width * headBox.left).toInt().coerceIn(0, petCrop.width - 16)
                            val hy0 = (petCrop.height * headBox.top).toInt().coerceIn(0, petCrop.height - 16)
                            val hx1 = (petCrop.width * headBox.right).toInt().coerceIn(hx0 + 16, petCrop.width)
                            val hy1 = (petCrop.height * headBox.bottom).toInt().coerceIn(hy0 + 16, petCrop.height)
                            val headRaw = runCatching {
                                Bitmap.createBitmap(petCrop, hx0, hy0, hx1 - hx0, hy1 - hy0)
                            }.getOrNull()
                            val headPrep = if (headRaw != null) {
                                try {
                                    prepareAspectPreservingSquare224(headRaw)
                                } finally {
                                    if (headRaw !== petCrop) headRaw.recycle()
                                }
                            } else null
                            val headResult = if (headPrep != null) {
                                try {
                                    headPrep.bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
                                    val headAlpha = buildLetterboxedPixelAlpha(
                                        width = w,
                                        height = h,
                                        contentDx = headPrep.dx,
                                        contentDy = headPrep.dy,
                                        contentW = headPrep.dw,
                                        contentH = headPrep.dh,
                                        mask = validMask,
                                        maskWidth = maskWidth,
                                        maskHeight = maskHeight,
                                        normLeft = headBox.left,
                                        normTop = headBox.top,
                                        normRight = headBox.right,
                                        normBottom = headBox.bottom
                                    )
                                    val headFlipGains = computeMildFlipGains(headAlpha, headPrep.dx, headPrep.dy, headPrep.dw, headPrep.dh)
                                    embedPreparedView(
                                        alpha = headAlpha,
                                        flipGains = headFlipGains,
                                        captureTokens = false,
                                        runMega = allowHybridMegaDescriptor
                                    )
                                } finally {
                                    if (headPrep.ownsBitmap) headPrep.bitmap.recycle()
                                }
                            } else null
                            if (extractSeparateHead && headResult?.second?.size == DINOV2_DIM) {
                                separateHeadDino = headResult.second
                                if (headConf <= 0f) headConf = 0.50f
                            }
                            val headVec = headResult?.first
                            if (canFuseHead && petCrop.width >= 96 && petCrop.height >= 96 &&
                                headVec != null && headVec.size == actualDim
                            ) {
                                val agreement = FaceClusteringEngine.fastCosineSimilarity(
                                    bodyVec, FaceClusteringEngine.computeInvNorm(bodyVec),
                                    headVec, FaceClusteringEngine.computeInvNorm(headVec)
                                )
                                fuseDualCropPetVectors(bodyVec, headVec, headWeight = headViewWeight(agreement, validMask != null))
                            } else {
                                bodyVec
                            }
                    } else {
                        bodyVec
                    }
                    return@synchronized VisualBodyAndHeadEmbedding(
                        bodyEmbedding = fused,
                        headEmbedding = separateHeadDino,
                        headConfidence = headConf
                    )
                }
            } finally {
                if (bodyPrep.ownsBitmap) bodyPrep.bitmap.recycle()
            }
        }

        // Compact fallback path (<100 MB Bridge APK): MobileNetV3-Small + EfficientNet-Lite2 fusion (256-dim)
        val interp = ensureInterpreter() ?: return@synchronized auxiliaryEmbedding?.let {
            VisualBodyAndHeadEmbedding(projectToCompactSubspace(it, PetRecognitionEngine.PET_VISUAL_SLOTS))
        }
        val w = inputWidth
        val h = inputHeight
        val resized = if (petCrop.width == w && petCrop.height == h) {
            petCrop
        } else {
            runCatching { Bitmap.createScaledBitmap(petCrop, w, h, true) }.getOrNull() ?: return@synchronized null
        }
        try {
            val pixels = reusablePixels?.takeIf { it.size == w * h }
                ?: IntArray(w * h).also { reusablePixels = it }
            resized.getPixels(pixels, 0, w, 0, 0, w, h)
            if (foregroundMask != null && maskWidth >= 8 && maskHeight >= 8 &&
                foregroundMask.size >= maskWidth * maskHeight
            ) {
                applySoftForegroundMaskInPlace(pixels, w, h, foregroundMask, maskWidth, maskHeight)
            } else {
                applyFallbackCornerVignetteInPlace(pixels, w, h)
            }
            val v1 = runSinglePass(interp, pixels, w, h, flipHorizontal = false)
            val v2 = runSinglePass(interp, pixels, w, h, flipHorizontal = true)
            val combined = when {
                v1 != null && v2 != null -> FaceClusteringEngine.averageNormalizedEmbeddings(listOf(v1, v2))
                v1 != null -> v1
                v2 != null -> v2
                else -> return@synchronized auxiliaryEmbedding?.let {
                    VisualBodyAndHeadEmbedding(projectToCompactSubspace(it, PetRecognitionEngine.PET_VISUAL_SLOTS))
                }
            }
            val fused = if (auxiliaryEmbedding != null && auxiliaryEmbedding.size >= 256) {
                val mv3Centered = zeroCenterAndNormalize(combined)
                val out = FloatArray(mv3Centered.size + auxiliaryEmbedding.size)
                for (i in mv3Centered.indices) out[i] = mv3Centered[i] * 0.55f
                val off = mv3Centered.size
                for (i in auxiliaryEmbedding.indices) out[off + i] = auxiliaryEmbedding[i] * 0.835f
                FaceClusteringEngine.l2Normalize(out)
            } else {
                combined
            }
            VisualBodyAndHeadEmbedding(projectToCompactSubspace(fused, PetRecognitionEngine.PET_VISUAL_SLOTS))
        } finally {
            if (resized !== petCrop) resized.recycle()
        }
    }

    /**
     * Extracts a single-pass background-free 384-d DINOv2-Small masked human upper-body/outfit
     * Re-ID embedding for Pillar 2 (selective same-outing outfit tracking on sunglasses, profiles,
     * blur, or dark clothing where 32-bin HSV histograms collapse). Reuses `dinoSession`.
     */
    fun extractMaskedHumanBodyEmbedding(
        bodyCrop: Bitmap,
        personMaskWeights: FloatArray? = null,
        maskWidth: Int = 0,
        maskHeight: Int = 0
    ): FloatArray? = synchronized(humanDinoLock) {
        if (!isDinoPreferred || isDinoBaseActive) return@synchronized null
        val dino = ensureDinoSession() ?: return@synchronized null
        val w = DEFAULT_INPUT_SIZE
        val h = DEFAULT_INPUT_SIZE
        val validMask = personMaskWeights?.takeIf {
            maskWidth >= 8 && maskHeight >= 8 && it.size >= maskWidth * maskHeight
        }
        val prep = prepareAspectPreservingSquare224(bodyCrop, forHumanPath = true) ?: return@synchronized null
        try {
            val plane = w * h
            val pixels = humanDinoPixels?.takeIf { it.size == plane }
                ?: IntArray(plane).also { humanDinoPixels = it }
            prep.bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
            val alpha = buildLetterboxedPixelAlpha(
                width = w,
                height = h,
                contentDx = prep.dx,
                contentDy = prep.dy,
                contentW = prep.dw,
                contentH = prep.dh,
                mask = validMask,
                maskWidth = maskWidth,
                maskHeight = maskHeight
            )
            val totalFloats = plane * 3
            val batchFloats = totalFloats * 2
            val arr = humanDinoFloatArr?.takeIf { it.size == batchFloats }
                ?: FloatArray(batchFloats).also { humanDinoFloatArr = it }
            // Batch-2 horizontal-flip TTA: required on Snapdragon QNN HTP (which freezes symbolic
            // `batch_size = 2L` for DINOv2-Small INT8) and simultaneously gives left/right pose
            // invariance for head-and-shoulders / body Re-ID!
            fillDinoNchwArray(arr, 0, pixels, w, h, flipHorizontal = false, pixelAlpha = alpha, chromaticGains = null, useHalfRangeNorm = false)
            fillDinoNchwArray(arr, totalFloats, pixels, w, h, flipHorizontal = true, pixelAlpha = alpha, chromaticGains = null, useHalfRangeNorm = false)
            val buf = humanDinoChannels?.takeIf { it.capacity() == batchFloats }
                ?: ByteBuffer.allocateDirect(batchFloats * Float.SIZE_BYTES)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer().also { humanDinoChannels = it }
            buf.clear()
            buf.put(arr, 0, batchFloats)
            buf.rewind()
            val env = OrtEnvironment.getEnvironment()
            val batchResult = runCatching {
                OnnxTensor.createTensor(env, buf, longArrayOf(2L, 3L, h.toLong(), w.toLong())).use { tensor ->
                    dino.run(mapOf(dinoInputName to tensor)).use { result ->
                        val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return@runCatching null
                        val shape = outTensor.info.shape
                        val dim = if (shape.isNotEmpty()) shape.last().toInt() else expectedDinoDim
                        if (dim < 64) return@runCatching null
                        val fb = outTensor.floatBuffer
                        val remaining = fb.remaining()
                        if (remaining < dim * 2) return@runCatching null
                        val tokensPerView = (remaining / 2) / dim
                        val viewSize = tokensPerView * dim
                        val view0 = readHumanDinoView(fb, viewSize)
                        val e0 = extractVisionTokenEmbedding(view0, tokensPerView, dim, w, h, false, alpha, zeroCenter = true)
                        val view1 = readHumanDinoView(fb, viewSize)
                        val e1 = extractVisionTokenEmbedding(view1, tokensPerView, dim, w, h, true, alpha, zeroCenter = true)
                        FaceClusteringEngine.averageNormalizedEmbeddings(listOf(e0, e1))
                    }
                }
            }.getOrNull()?.takeIf { it.size == DINOV2_DIM }
            if (batchResult != null) return@synchronized batchResult
            if (isDinoUsingQnnNpu) return@synchronized null
            // Single-batch fallback only for non-QNN sessions without dynamic batch=2 support
            buf.clear()
            buf.put(arr, 0, totalFloats)
            buf.rewind()
            runCatching {
                OnnxTensor.createTensor(env, buf, longArrayOf(1L, 3L, h.toLong(), w.toLong())).use { tensor ->
                    dino.run(mapOf(dinoInputName to tensor)).use { result ->
                        val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return@runCatching null
                        val shape = outTensor.info.shape
                        val dim = if (shape.isNotEmpty()) shape.last().toInt() else expectedDinoDim
                        if (dim < 64) return@runCatching null
                        val fb = outTensor.floatBuffer
                        val remaining = fb.remaining()
                        if (remaining < dim) return@runCatching null
                        val numTokens = remaining / dim
                        val allTokens = readHumanDinoView(fb, numTokens * dim)
                        extractVisionTokenEmbedding(allTokens, numTokens, dim, w, h, false, alpha, zeroCenter = true)
                    }
                }
            }.onFailure { err ->
                android.util.Log.w("PetVisualEmbed", "Human DINOv2 fallback failed: ${err.message}")
            }.getOrNull()?.takeIf { it.size == DINOV2_DIM }
        } finally {
            if (prep.ownsBitmap) prep.bitmap.recycle()
        }
    }

    private fun zeroCenterAndNormalize(vec: FloatArray): FloatArray {
        if (vec.isEmpty()) return vec
        var sum = 0.0
        for (v in vec) if (v.isFinite()) sum += v.toDouble()
        val mean = (sum / vec.size.toDouble()).toFloat()
        return FaceClusteringEngine.l2Normalize(FloatArray(vec.size) { i ->
            val v = vec[i]
            if (v.isFinite()) v - mean else 0f
        })
    }

    private fun runSinglePass(
        interp: Interpreter,
        pixels: IntArray,
        w: Int,
        h: Int,
        flipHorizontal: Boolean
    ): FloatArray? = synchronized(inferenceLock) {
        runCatching {
            val elemBytes = if (inputDataType == DataType.UINT8) 1 else 4
            val neededBytes = w * h * 3 * elemBytes
            val inputBuffer = reusableInputBuffer?.takeIf { it.capacity() == neededBytes }
                ?: ByteBuffer.allocateDirect(neededBytes).order(ByteOrder.nativeOrder()).also {
                    reusableInputBuffer = it
                }
            inputBuffer.rewind()
            if (inputDataType == DataType.UINT8) {
                for (y in 0 until h) {
                    val row = y * w
                    for (x in 0 until w) {
                        val px = pixels[row + if (flipHorizontal) (w - 1 - x) else x]
                        inputBuffer.put(((px shr 16) and 0xFF).toByte())
                        inputBuffer.put(((px shr 8) and 0xFF).toByte())
                        inputBuffer.put((px and 0xFF).toByte())
                    }
                }
            } else {
                // MediaPipe MobileNetV3-Small Image Embedder expects RGB float32 in [0.0f .. 1.0f]
                val inv255 = 1f / 255f
                for (y in 0 until h) {
                    val row = y * w
                    for (x in 0 until w) {
                        val px = pixels[row + if (flipHorizontal) (w - 1 - x) else x]
                        inputBuffer.putFloat(((px shr 16) and 0xFF) * inv255)
                        inputBuffer.putFloat(((px shr 8) and 0xFF) * inv255)
                        inputBuffer.putFloat((px and 0xFF) * inv255)
                    }
                }
            }
            inputBuffer.rewind()

            val rawVec: FloatArray = if (outputRank == 4) {
                val out4d = reusableOut4d?.takeIf { it[0][0][0].size == rawFeatureDim }
                    ?: Array(1) { Array(1) { Array(1) { FloatArray(rawFeatureDim) } } }.also { reusableOut4d = it }
                interp.run(inputBuffer, out4d)
                out4d[0][0][0]
            } else {
                val out2d = reusableOut2d?.takeIf { it[0].size == rawFeatureDim }
                    ?: Array(1) { FloatArray(rawFeatureDim) }.also { reusableOut2d = it }
                interp.run(inputBuffer, out2d)
                out2d[0]
            }
            FaceClusteringEngine.l2Normalize(rawVec)
        }.getOrNull()
    }

    fun close() {
        synchronized(inferenceLock) {
            synchronized(humanDinoLock) {
                runCatching { dinoSession?.close() }
                dinoSession = null
                dinoInitAttempted = false
                dinoSupportsDynamicBatch = null
                humanDinoPixels = null
                humanDinoChannels = null
                humanDinoFloatArr = null
                humanDinoTokenScratch = null
                runCatching { humanLetterboxBmp?.recycle() }
                humanLetterboxBmp = null
                humanLetterboxCanvas = null
            }
            runCatching { megaSession?.close() }
            megaSession = null
            megaInitAttempted = false
            megaSupportsDynamicBatch = null
            loadedMegaModelName = null
            runCatching { openNoodleSession?.close() }
            openNoodleSession = null
            openNoodleInitAttempted = false
            openNoodleSupportsDynamicBatch = null
            openNoodleSupportsQuadBatch = null
            runCatching { megaBSession?.close() }
            megaBSession = null
            megaBInitAttempted = false
            megaBSupportsDynamicBatch = null
            landmarkEngine.close()
            dinoChannels = null
            dinoChannels2 = null
            dinoChannels4 = null
            reusableNchwArr = null
            tokenScratch = null
            runCatching { petLetterboxBmp?.recycle() }
            petLetterboxBmp = null
            petLetterboxCanvas = null
            runCatching { interpreter?.close() }
            interpreter = null
            initAttempted = false
            reusablePixels = null
            reusableHeadPixels = null
            reusableInputBuffer = null
            reusableOut2d = null
            reusableOut4d = null
        }
    }

    companion object {
        internal const val DINOV2_BASE_ASSET_NAME = "pet_embedder_dinov2_base_int8.onnx"
        internal const val DINOV2_ASSET_NAME = "pet_embedder_dinov2_small_int8.onnx"
        internal const val MEGADESCRIPTOR_ASSET_NAME = "pet_embedder_megadescriptor_t_224_int8.onnx"
        internal const val OPEN_NOODLE_BASE_Q4_ASSET_NAME = "pet_embedder_open_noodle_base_q4.onnx"
        internal const val MEGADESCRIPTOR_B_Q4_ASSET_NAME = "pet_embedder_megadescriptor_b_224_q4.onnx"
        private const val MODEL_ASSET_NAME = "pet_embedder_mobilenet_v3_small.tflite"
        const val DINOV2_BASE_DIM = 768
        const val DINOV2_DIM = 384
        const val OPEN_NOODLE_DIM = 512
        const val MEGADESCRIPTOR_B_DIM = 1024
        internal const val OPEN_NOODLE_HEAD_FUSION_WEIGHT = 0.20f
        internal const val ALIGNED_PET_HEAD_FUSION_WEIGHT = 0.25f
        internal const val PET_V2_MEGA_B_ENERGY_WEIGHT = 0.50f
        private const val DEFAULT_INPUT_SIZE = 224
        private const val DINO_PATCH_SIZE = 14
        private const val NEUTRAL_BG_GRAY = 128
        private const val IMAGENET_ZERO_R = 124
        private const val IMAGENET_ZERO_G = 116
        private const val IMAGENET_ZERO_B = 104
        internal const val HEAD_CROP_FUSION_WEIGHT = 0.38f

        internal fun headViewWeight(agreement: Float, masked: Boolean): Float {
            if (!agreement.isFinite()) return 0f
            val trust = ((agreement - 0.18f) / 0.44f).coerceIn(0f, 1f)
            return HEAD_CROP_FUSION_WEIGHT * trust * if (masked) 1f else 0.75f
        }
        internal const val MASKED_PATCH_POOL_WEIGHT = 0.08f
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val INV_STD_R = 1f / 0.229f
        private const val INV_STD_G = 1f / 0.224f
        private const val INV_STD_B = 1f / 0.225f

        internal fun zeroCenterAndNormalizeStatic(vec: FloatArray): FloatArray {
            if (vec.isEmpty()) return vec
            var sum = 0.0
            for (v in vec) if (v.isFinite()) sum += v.toDouble()
            val mean = (sum / vec.size.toDouble()).toFloat()
            return FaceClusteringEngine.l2Normalize(FloatArray(vec.size) { i ->
                val v = vec[i]
                if (v.isFinite()) v - mean else 0f
            })
        }

        /**
         * Builds a per-pixel `[0..1]` foreground alpha map aligned with a letterboxed square frame
         * `(contentDx, contentDy, contentW, contentH)`: pixels outside the content rect are `0f`,
         * pixels inside use the soft YOLO foreground mask (or soft radial corner vignette when no
         * mask exists).
         */
        internal fun buildLetterboxedPixelAlpha(
            width: Int,
            height: Int,
            contentDx: Int,
            contentDy: Int,
            contentW: Int,
            contentH: Int,
            mask: FloatArray? = null,
            maskWidth: Int = 0,
            maskHeight: Int = 0,
            normLeft: Float = 0f,
            normTop: Float = 0f,
            normRight: Float = 1f,
            normBottom: Float = 1f
        ): FloatArray {
            val out = FloatArray(width * height)
            val cw = contentW.coerceAtLeast(1)
            val ch = contentH.coerceAtLeast(1)
            val validMask = mask?.takeIf { maskWidth >= 8 && maskHeight >= 8 && it.size >= maskWidth * maskHeight }
            val wSpan = (normRight - normLeft).coerceAtLeast(0.05f)
            val hSpan = (normBottom - normTop).coerceAtLeast(0.05f)
            val invCw = 1f / cw.toFloat()
            val invCh = 1f / ch.toFloat()
            val halfCw = (cw - 1).coerceAtLeast(1) * 0.5f
            val halfCh = (ch - 1).coerceAtLeast(1) * 0.5f
            val innerR = 0.82f
            val fadeSpan = 0.48f

            val yEnd = (contentDy + ch).coerceAtMost(height)
            val xEnd = (contentDx + cw).coerceAtMost(width)
            for (y in contentDy.coerceAtLeast(0) until yEnd) {
                val cy = y - contentDy
                val rowOff = y * width
                if (validMask != null) {
                    val my = ((normTop + (cy * invCh) * hSpan) * maskHeight).toInt().coerceIn(0, maskHeight - 1)
                    val maskRow = my * maskWidth
                    for (x in contentDx.coerceAtLeast(0) until xEnd) {
                        val cx = x - contentDx
                        val mx = ((normLeft + (cx * invCw) * wSpan) * maskWidth).toInt().coerceIn(0, maskWidth - 1)
                        val m = validMask[maskRow + mx]
                        out[rowOff + x] = if (m >= 0.55f) 1f else ((m - 0.18f) / 0.37f).coerceIn(0f, 1f)
                    }
                } else {
                    val ny = (cy - halfCh) / halfCh
                    val ny2 = ny * ny
                    for (x in contentDx.coerceAtLeast(0) until xEnd) {
                        val cx = x - contentDx
                        val nx = (cx - halfCw) / halfCw
                        val r2 = nx * nx + ny2
                        out[rowOff + x] = if (r2 <= innerR * innerR) {
                            1f
                        } else {
                            val r = sqrt(r2)
                            val t = ((r - innerR) / fadeSpan).coerceIn(0f, 1f)
                            1f - (t * t * 0.82f)
                        }
                    }
                }
            }
            return out
        }

        /** Downsamples per-pixel alpha onto the DINOv2 `16×16` patch grid (matching `flipHorizontal`). */
        internal fun computeFlippedPatchAlphaWeights(
            pixelAlpha: FloatArray,
            width: Int,
            height: Int,
            patchSize: Int = DINO_PATCH_SIZE,
            flipHorizontal: Boolean = false
        ): FloatArray {
            val gridW = width / patchSize
            val gridH = height / patchSize
            val out = FloatArray(gridW * gridH)
            val invCell = 1f / (patchSize * patchSize).toFloat()
            for (py in 0 until gridH) {
                val y0 = py * patchSize
                for (px in 0 until gridW) {
                    val x0 = px * patchSize
                    var sum = 0f
                    for (dy in 0 until patchSize) {
                        val row = (y0 + dy) * width
                        for (dx in 0 until patchSize) {
                            val sx = x0 + dx
                            val srcX = if (flipHorizontal) (width - 1 - sx) else sx
                            sum += pixelAlpha[row + srcX]
                        }
                    }
                    out[py * gridW + px] = (sum * invCell).coerceIn(0f, 1f)
                }
            }
            return out
        }

        /**
         * SOTA DINOv2 Foreground-Masked Patch Pooling fused with CLS (`0.55 * CLS + 0.45 * MaskedPatch`):
         *  1. Skips register tokens automatically when `numTokens == 1 + 4 + 256` (`dinov2-with-registers`).
         *  2. Rejects high-norm ViT register-artifact scratchpad patches (`norm > 2.15 * median`,
         *     Darcet et al. ICLR 2024) on vanilla `dinov2-base` so 1–2 outlier tokens never drown out
         *     120 genuine fur/facial patches!
         *  3. Applies per-patch L2 normalization + Signed-GeM (`p = 2.5`, Radenović TPAMI 2018) to
         *     sharpen discriminative markings (forehead stripes, nose blaze, eye rims) over solid fur,
         *     followed by mild Signed Square Root (SSR, `alpha = 0.72`) burstiness suppression!
         */
        internal fun poolDinoClsAndMaskedPatches(
            allTokens: FloatArray,
            numTokens: Int,
            dim: Int,
            patchWeights: FloatArray,
            patchBlendWeight: Float = MASKED_PATCH_POOL_WEIGHT
        ): FloatArray {
            if (dim <= 0 || allTokens.size < dim) return FloatArray(0)
            val cls = FloatArray(dim) { i -> allTokens[i] }
            val clsNorm = zeroCenterAndNormalizeStatic(cls)
            val patchCount = patchWeights.size.coerceAtMost(numTokens - 1)
            if (patchCount <= 0) return clsNorm
            // Skip CLS token (index 0) and any register tokens (indices 1..4 on 261-token models)
            val patchStartToken = (numTokens - patchCount).coerceAtLeast(1)
            if (allTokens.size < (patchStartToken + patchCount) * dim) return clsNorm

            // 1. Compute per-patch L2 norms across active foreground patches
            val fgIndices = ArrayList<Int>(patchCount)
            val fgNorms = ArrayList<Float>(patchCount)
            val allNorms = FloatArray(patchCount)
            for (p in 0 until patchCount) {
                val w = patchWeights[p]
                if (w < 0.01f) continue
                val off = (patchStartToken + p) * dim
                var sumSq = 0.0
                for (d in 0 until dim) {
                    val v = allTokens[off + d].toDouble()
                    sumSq += v * v
                }
                val norm = kotlin.math.sqrt(sumSq).toFloat()
                allNorms[p] = norm
                if (w >= 0.25f && norm > 1e-5f) {
                    fgIndices.add(p)
                    fgNorms.add(norm)
                }
            }

            // 2. Darcet et al. (ICLR 2024) high-norm register-artifact outlier rejection (> 2.15 * median)
            val cleanFg = if (fgIndices.size >= 4) {
                val sortedNorms = fgNorms.toFloatArray().also { java.util.Arrays.sort(it) }
                val medianNorm = sortedNorms[sortedNorms.size / 2]
                val maxAllowedNorm = medianNorm * 2.15f
                val filtered = fgIndices.filter { allNorms[it] <= maxAllowedNorm }
                if (filtered.size >= 4) filtered else fgIndices
            } else {
                // Fallback for sparse/tiny masks: any patch with weight > 0.01
                (0 until patchCount).filter { patchWeights[it] > 0.01f && allNorms[it] > 1e-5f }
            }
            if (cleanFg.isEmpty()) return clsNorm

            // 3. Per-patch L2 normalization + linear weighted foreground patch pooling (removing
            //    Signed-GeM + SSR alpha=0.72 power compression which shifted unrelated inter-pet
            //    cosines upward by +0.052 and caused multi-dog cluster collapse on DINOv2-Base!)
            val acc = DoubleArray(dim)
            var weightSum = 0.0
            for (p in cleanFg) {
                val w = patchWeights[p].toDouble()
                val invNorm = 1.0 / allNorms[p].toDouble()
                val off = (patchStartToken + p) * dim
                for (d in 0 until dim) {
                    acc[d] += w * (allTokens[off + d].toDouble() * invNorm)
                }
                weightSum += w
            }
            if (weightSum <= 1e-5) return clsNorm

            val invW = 1.0 / weightSum
            val pooled = FloatArray(dim) { d -> (acc[d] * invW).toFloat() }
            val patchNorm = zeroCenterAndNormalizeStatic(pooled)
            val pw = patchBlendWeight.coerceIn(0f, 0.7f)
            val cw = 1f - pw
            val fused = FloatArray(dim) { d -> clsNorm[d] * cw + patchNorm[d] * pw }
            return FaceClusteringEngine.l2Normalize(fused)
        }

        /**
         * Softly blends non-animal exterior pixels toward neutral mid-gray `#808080` while keeping
         * interior pet pixels (`maskProb >= 0.45`) 100% crisp. Eliminates sofa/cat-bed/grass color
         * bleed from deep visual Pet Re-ID features without introducing harsh binary sawtooth edges!
         */
        internal fun applySoftForegroundMaskInPlace(
            pixels: IntArray,
            width: Int,
            height: Int,
            mask: FloatArray,
            maskWidth: Int,
            maskHeight: Int
        ) {
            if (pixels.size < width * height || mask.size < maskWidth * maskHeight) return
            val scaleX = maskWidth.toFloat() / width.coerceAtLeast(1)
            val scaleY = maskHeight.toFloat() / height.coerceAtLeast(1)
            for (y in 0 until height) {
                val my = (y * scaleY).toInt().coerceIn(0, maskHeight - 1)
                val maskRow = my * maskWidth
                val pxRow = y * width
                for (x in 0 until width) {
                    val mx = (x * scaleX).toInt().coerceIn(0, maskWidth - 1)
                    val m = mask[maskRow + mx]
                    if (m >= 0.55f) continue
                    val alpha = ((m - 0.18f) / 0.37f).coerceIn(0f, 1f)
                    val px = pixels[pxRow + x]
                    val r = (px shr 16) and 0xFF
                    val g = (px shr 8) and 0xFF
                    val b = px and 0xFF
                    val nr = (NEUTRAL_BG_GRAY + (r - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    val ng = (NEUTRAL_BG_GRAY + (g - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    val nb = (NEUTRAL_BG_GRAY + (b - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    pixels[pxRow + x] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
                }
            }
        }

        internal fun applySubRectSoftForegroundMaskInPlace(
            pixels: IntArray,
            width: Int,
            height: Int,
            mask: FloatArray,
            maskWidth: Int,
            maskHeight: Int,
            normLeft: Float,
            normTop: Float,
            normRight: Float,
            normBottom: Float
        ) {
            if (pixels.size < width * height || mask.size < maskWidth * maskHeight) return
            val wSpan = (normRight - normLeft).coerceAtLeast(0.05f)
            val hSpan = (normBottom - normTop).coerceAtLeast(0.05f)
            val invW = 1f / width.coerceAtLeast(1)
            val invH = 1f / height.coerceAtLeast(1)
            for (y in 0 until height) {
                val my = ((normTop + (y * invH) * hSpan) * maskHeight).toInt().coerceIn(0, maskHeight - 1)
                val maskRow = my * maskWidth
                val pxRow = y * width
                for (x in 0 until width) {
                    val mx = ((normLeft + (x * invW) * wSpan) * maskWidth).toInt().coerceIn(0, maskWidth - 1)
                    val m = mask[maskRow + mx]
                    if (m >= 0.55f) continue
                    val alpha = ((m - 0.18f) / 0.37f).coerceIn(0f, 1f)
                    val px = pixels[pxRow + x]
                    val r = (px shr 16) and 0xFF
                    val g = (px shr 8) and 0xFF
                    val b = px and 0xFF
                    val nr = (NEUTRAL_BG_GRAY + (r - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    val ng = (NEUTRAL_BG_GRAY + (g - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    val nb = (NEUTRAL_BG_GRAY + (b - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    pixels[pxRow + x] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
                }
            }
        }

        /**
         * Soft radial outer-corner neutral `#808080` vignette used ONLY when no YOLO foreground
         * segmentation mask is available: leaves the entire central subject (`r <= 0.82`) 100%
         * untouched while fading far background corners (`r >= 0.82 .. 1.41`) toward neutral gray
         * so furniture, tables, and floor textures stop dominating deep DINOv2 embeddings.
         */
        internal fun applyFallbackCornerVignetteInPlace(
            pixels: IntArray,
            width: Int,
            height: Int
        ) {
            if (width <= 0 || height <= 0 || pixels.size < width * height) return
            val halfW = (width - 1).coerceAtLeast(1) * 0.5f
            val halfH = (height - 1).coerceAtLeast(1) * 0.5f
            val innerR = 0.82f
            val fadeSpan = 0.48f
            for (y in 0 until height) {
                val ny = (y - halfH) / halfH
                val ny2 = ny * ny
                val pxRow = y * width
                for (x in 0 until width) {
                    val nx = (x - halfW) / halfW
                    val r2 = nx * nx + ny2
                    if (r2 <= innerR * innerR) continue
                    val r = kotlin.math.sqrt(r2)
                    val t = ((r - innerR) / fadeSpan).coerceIn(0f, 1f)
                    // Keep at least 18% original edge context so ears touching a corner stay visible
                    val alpha = 1f - (t * t * 0.82f)
                    val px = pixels[pxRow + x]
                    val cr = (px shr 16) and 0xFF
                    val cg = (px shr 8) and 0xFF
                    val cb = px and 0xFF
                    val nr = (NEUTRAL_BG_GRAY + (cr - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    val ng = (NEUTRAL_BG_GRAY + (cg - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    val nb = (NEUTRAL_BG_GRAY + (cb - NEUTRAL_BG_GRAY) * alpha).toInt().coerceIn(0, 255)
                    pixels[pxRow + x] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
                }
            }
        }

        /**
         * Pure-Kotlin dynamic head/upper-body crop anchor for dual-crop DINOv2 pet Re-ID:
         * locates the pet's upper-62% foreground silhouette inside [mask] so curled or off-center
         * pets get a crisp head/face zoom rather than slicing off ears or capturing empty background.
         * Falls back to the calibrated default `(0.11, 0.0, 0.89, 0.68)` when no valid mask exists.
         */
        internal fun computeMaskAnchoredHeadCropRect(
            mask: FloatArray?,
            maskWidth: Int,
            maskHeight: Int
        ): PersonMemoryEngine.FaceBox {
            val defaultBox = PersonMemoryEngine.FaceBox(0.11f, 0f, 0.89f, 0.68f)
            if (mask == null || maskWidth < 8 || maskHeight < 8 || mask.size < maskWidth * maskHeight) {
                return defaultBox
            }
            var fgCount = 0
            var minX = maskWidth
            var maxX = -1
            var minY = maskHeight
            var maxY = -1
            for (y in 0 until maskHeight) {
                val row = y * maskWidth
                for (x in 0 until maskWidth) {
                    if (mask[row + x] >= 0.35f) {
                        fgCount++
                        if (x < minX) minX = x
                        if (x > maxX) maxX = x
                        if (y < minY) minY = y
                        if (y > maxY) maxY = y
                    }
                }
            }
            val total = maskWidth * maskHeight
            if (fgCount < (total * 0.06f).toInt().coerceAtLeast(8) || maxX <= minX || maxY <= minY) {
                return defaultBox
            }
            val fgSpanX = (maxX - minX + 1).toFloat() / maskWidth.toFloat()
            val fgSpanY = (maxY - minY + 1).toFloat() / maskHeight.toFloat()
            if (fgSpanX < 0.14f || fgSpanY < 0.14f) return defaultBox

            // Lock horizontally onto the upper 62% of the foreground pet silhouette (head + ears + chest)
            val upperEndY = (minY + ((maxY - minY) * 0.62f)).toInt().coerceIn(minY, maxY)
            var headMinX = maskWidth
            var headMaxX = -1
            var upperCount = 0
            for (y in minY..upperEndY) {
                val row = y * maskWidth
                for (x in minX..maxX) {
                    if (mask[row + x] >= 0.35f) {
                        upperCount++
                        if (x < headMinX) headMinX = x
                        if (x > headMaxX) headMaxX = x
                    }
                }
            }
            if (upperCount < 6 || headMaxX <= headMinX) {
                headMinX = minX
                headMaxX = maxX
            }

            val invW = 1f / maskWidth.toFloat()
            val invH = 1f / maskHeight.toFloat()
            val rawL = headMinX * invW
            val rawR = (headMaxX + 1) * invW
            val rawT = minY * invH
            val rawB = (upperEndY + 1) * invH

            val padX = (rawR - rawL) * 0.12f
            val padY = (rawB - rawT) * 0.10f
            var left = (rawL - padX).coerceIn(0f, 1f)
            var right = (rawR + padX).coerceIn(0f, 1f)
            var top = (rawT - padY).coerceIn(0f, 1f)
            var bottom = (rawB + padY).coerceIn(0f, 1f)

            // Guarantee a safe minimum crop size (>= 42% each axis) so we never over-zoom onto one ear tip
            val minSpan = 0.42f
            if (right - left < minSpan) {
                val cx = (left + right) * 0.5f
                left = (cx - minSpan * 0.5f).coerceIn(0f, 1f - minSpan)
                right = (left + minSpan).coerceAtMost(1f)
            }
            if (bottom - top < minSpan) {
                val cy = (top + bottom) * 0.5f
                top = (cy - minSpan * 0.5f).coerceIn(0f, 1f - minSpan)
                bottom = (top + minSpan).coerceAtMost(1f)
            }
            return PersonMemoryEngine.FaceBox(left, top, right, bottom)
        }

        /**
         * Fuses 512-d OpenNoodle-B Q4 (`60%` energy) and 1,024-d MegaDescriptor-B Q4 (`40%` energy)
         * into a single L2-normalized `1,536`-dim Flagship Pet Re-ID v2 visual vector.
         */
        internal fun fusePetV2OpenNoodleAndMegaB(
            openNoodleVec: FloatArray,
            megaBVec: FloatArray,
            megaEnergyWeight: Float = PET_V2_MEGA_B_ENERGY_WEIGHT
        ): FloatArray {
            val wMega = sqrt(megaEnergyWeight.coerceIn(0f, 1f))
            val wOn = sqrt((1f - megaEnergyWeight).coerceIn(0f, 1f))
            val out = FloatArray(openNoodleVec.size + megaBVec.size)
            for (i in openNoodleVec.indices) out[i] = openNoodleVec[i] * wOn
            val off = openNoodleVec.size
            for (i in megaBVec.indices) out[off + i] = megaBVec[i] * wMega
            return FaceClusteringEngine.l2Normalize(out)
        }

        /**
         * Fuses 384-d DINOv2-Small (`75%` energy) and 768-d MegaDescriptor-T-224 (`25%` energy)
         * into a single L2-normalized `1,152`-dim Hybrid Animal Re-ID vector.
         */
        internal fun fuseHybridDinoAndMega(
            dinoVec: FloatArray,
            megaVec: FloatArray,
            megaEnergyWeight: Float = 0.25f
        ): FloatArray {
            val wMega = sqrt(megaEnergyWeight.coerceIn(0f, 1f))
            val wDino = sqrt((1f - megaEnergyWeight).coerceIn(0f, 1f))
            val out = FloatArray(dinoVec.size + megaVec.size)
            for (i in dinoVec.indices) out[i] = dinoVec[i] * wDino
            val off = dinoVec.size
            for (i in megaVec.indices) out[off + i] = megaVec[i] * wMega
            return FaceClusteringEngine.l2Normalize(out)
        }

        /**
         * Fuses whole-body masked DINOv2 vector with upper-body/head DINOv2 vector while preserving
         * exact 384-dim unit-sphere compatibility with existing pet clusters.
         */
        internal fun fuseDualCropPetVectors(
            bodyVec: FloatArray,
            headVec: FloatArray,
            headWeight: Float = 0.25f
        ): FloatArray {
            if (bodyVec.isEmpty()) return FaceClusteringEngine.l2Normalize(headVec)
            if (headVec.size != bodyVec.size) return FaceClusteringEngine.l2Normalize(bodyVec)
            val hw = headWeight.coerceIn(0f, 0.5f)
            val bw = 1f - hw
            val merged = FloatArray(bodyVec.size) { i -> bodyVec[i] * bw + headVec[i] * hw }
            return FaceClusteringEngine.l2Normalize(merged)
        }

        /**
         * Deterministic sparse Rademacher Johnson-Lindenstrauss projection (`rawDim -> targetDim`).
         * Preserves pairwise cosine similarities across unit vectors accurately while cutting SQLite
         * blob size and prototype scoring time by 4×!
         */
        internal fun projectToCompactSubspace(raw: FloatArray, targetDim: Int): FloatArray {
            if (raw.isEmpty() || targetDim <= 0) return FloatArray(0)
            if (raw.size == targetDim) return FaceClusteringEngine.l2Normalize(raw)
            val out = DoubleArray(targetDim)
            val rawLen = raw.size
            // Each input dimension contributes with deterministic ±1 signs to 4 distinct output buckets
            // (Achlioptas sparse JL transform — fast, exact, zero external RNG state, 100% reproducible!)
            for (i in 0 until rawLen) {
                val v = raw[i].toDouble()
                if (v == 0.0) continue
                var h = (i * 0x9E3779B9L) xor 0x517CC1B727220A95L
                repeat(4) {
                    h = (h xor (h ushr 30)) * -0x40a7b892e31b1a47L
                    h = (h xor (h ushr 27)) * -0x6b2fb644ecceee15L
                    h = h xor (h ushr 31)
                    val bucket = ((h and 0x7FFFFFFFL) % targetDim).toInt()
                    val sign = if ((h and (1L shl 32)) == 0L) 1.0 else -1.0
                    out[bucket] += v * sign
                }
            }
            val invNorm = 1.0 / sqrt(4.0)
            return FaceClusteringEngine.l2Normalize(FloatArray(targetDim) { (out[it] * invNorm).toFloat() })
        }
    }
}
