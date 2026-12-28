package com.luminagallery.drive.data.repository.ai

import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import android.util.Base64
import android.util.Log
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.put
import okhttp3.Dispatcher
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.BufferedReader
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStreamReader
import java.net.ServerSocket
import java.util.concurrent.TimeUnit
import kotlin.math.roundToInt

/**
 * Manages an isolated on-device `llama.cpp` (`libllama_server.so` + `libmtmd.so`) loopback
 * inference process for optional Pass-2 `Qwen3.5-2B` Set-of-Mark group vs. bystander reasoning.
 *
 * Isolating `llama-server` into its own native child process ensures that calling `stopSession()`
 * returns 100% of the ~1.6–2.3 GB model RSS back to Android immediately after Pass 2 finishes,
 * preventing native heap fragmentation or LMK kills alongside ONNX/TFLite sessions.
 */
internal class QwenRoleReasonerEngine(private val context: Context) {

    private val jsonParser = Json { ignoreUnknownKeys = true }
    private val sessionLock = Any()

    private val loopbackClient: OkHttpClient by lazy {
        val dispatcher = Dispatcher().apply {
            maxRequests = 8
            maxRequestsPerHost = 4
        }
        OkHttpClient.Builder()
            .dispatcher(dispatcher)
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(150, TimeUnit.SECONDS)
            .writeTimeout(15, TimeUnit.SECONDS)
            .retryOnConnectionFailure(false)
            .build()
    }

    private val healthClient: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(2, TimeUnit.SECONDS)
            .readTimeout(3, TimeUnit.SECONDS)
            .writeTimeout(2, TimeUnit.SECONDS)
            .retryOnConnectionFailure(false)
            .build()
    }

    @Volatile
    private var activeProcess: Process? = null

    @Volatile
    private var activePort: Int = -1

    @Volatile
    private var activeUsingVulkan: Boolean = false

    @Volatile
    var activeParallelSlots: Int = 1
        private set

    @Volatile
    private var vulkanGpuFailedForSession: Boolean = false

    @Volatile
    private var parallel2SlotFailedForSession: Boolean = false

    /** Set by [requestStop]; the review pass must end instead of loading the model again. */
    @Volatile
    var stopRequested: Boolean = false
        private set

    /** True when [requestStop] was triggered by an interactive viewer rescan rather than low RAM. */
    @Volatile
    var preemptedByViewer: Boolean = false
        private set

    private var logDrainThread: Thread? = null
    private val recentLogs = ArrayDeque<String>(32)

    fun isRuntimeBinaryPresent(): Boolean {
        if (!Build.SUPPORTED_ABIS.any { it.equals("arm64-v8a", ignoreCase = true) }) return false
        val serverBin = File(context.applicationInfo.nativeLibraryDir, SERVER_LIB_NAME)
        return serverBin.isFile && serverBin.canExecute()
    }

    fun isDeviceEligible(): Boolean {
        if (!isRuntimeBinaryPresent()) return false
        val am = context.getSystemService(ActivityManager::class.java) ?: return false
        if (am.isLowRamDevice) return false
        val info = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        return info.totalMem >= QwenRoleReasonerCore.MIN_DEVICE_TOTAL_RAM_BYTES
    }

    fun resolveInstalledModelPair(): Pair<File, File>? {
        val dir = AiModelStorage.modelsDir(context)
        val model = File(dir, MODEL_FILE_NAME).takeIf { it.isFile && it.length() == MODEL_BYTES } ?: return null
        val mmprojQ8 = File(dir, MMPROJ_Q8_FILE_NAME).takeIf { it.isFile && it.length() == MMPROJ_Q8_BYTES }
        val mmprojF16 = File(dir, MMPROJ_FILE_NAME).takeIf { it.isFile && it.length() == MMPROJ_BYTES }
        val mmproj = mmprojQ8 ?: mmprojF16 ?: return null
        return model to mmproj
    }

    fun isModelPackInstalled(): Boolean = resolveInstalledModelPair() != null

    val isReady: Boolean
        get() = isDeviceEligible() && isModelPackInstalled()

    /** Call once at the start of a review pass, before [startSession]. */
    fun clearStopRequest() {
        stopRequested = false
        preemptedByViewer = false
    }

    /**
     * Ends the native process immediately without waiting for a running photo. Safe on the main
     * thread: [evaluatePhoto] holds this object's lock for up to 90 s, so this must never lock.
     */
    fun requestStop(preemptedByViewer: Boolean = false) {
        if (preemptedByViewer) this.preemptedByViewer = true
        stopRequested = true
        runCatching { activeProcess?.destroyForcibly() }
    }

    data class EvaluatedPhotoProbs(
        val probs: Map<Int, Float>,
        val realLogprobKeys: Set<Int>
    )

    private fun legacyVulkanBlockFlagFile(): File = File(
        AiModelStorage.modelsDir(context),
        "qwen_vulkan_disabled_${Build.FINGERPRINT.hashCode().toUInt().toString(16)}.flag"
    )

    private fun vulkanBlockFlagFile(): File = File(
        AiModelStorage.modelsDir(context),
        "qwen_vulkan_disabled_v2_${Build.FINGERPRINT.hashCode().toUInt().toString(16)}.flag"
    )

    private fun cleanupLegacyVulkanFlagIfPresent() {
        runCatching {
            val legacy = legacyVulkanBlockFlagFile()
            if (legacy.isFile) legacy.delete()
        }
    }

    private fun markVulkanDisabledForBuild(reason: String) {
        vulkanGpuFailedForSession = true
        runCatching { vulkanBlockFlagFile().writeText(reason) }
    }

    fun isVulkanGpuAvailable(): Boolean {
        cleanupLegacyVulkanFlagIfPresent()
        if (vulkanGpuFailedForSession || vulkanBlockFlagFile().isFile) return false
        val nativeDir = context.applicationInfo.nativeLibraryDir
        if (!File(nativeDir, VULKAN_BACKEND_LIB_NAME).isFile) return false
        return runCatching {
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.N &&
                context.packageManager.hasSystemFeature(
                    PackageManager.FEATURE_VULKAN_HARDWARE_VERSION,
                    VULKAN_MIN_VERSION_1_1
                )
        }.getOrDefault(false)
    }

    val isActiveUsingVulkan: Boolean
        get() = activeUsingVulkan

    fun startSession(allowParallelBatching: Boolean = true): Boolean = synchronized(sessionLock) {
        if (stopRequested) return false
        val existing = activeProcess
        if (existing != null && existing.isAlive && activePort > 0 && isServerHealthy(activePort)) {
            return true
        }
        stopSession()

        if (!isDeviceEligible()) return false
        val (modelFile, mmprojFile) = resolveInstalledModelPair() ?: return false
        val nativeDir = context.applicationInfo.nativeLibraryDir
        val serverBin = File(nativeDir, SERVER_LIB_NAME)
        if (!serverBin.isFile || !serverBin.canExecute()) return false
        val cores = Runtime.getRuntime().availableProcessors()
        val vulkanThreads = (cores / 2).coerceIn(2, 6)
        val cpuThreads = (cores - 2).coerceIn(4, 6)

        val am = context.getSystemService(ActivityManager::class.java)
        val memInfo = am?.let { m -> ActivityManager.MemoryInfo().also { m.getMemoryInfo(it) } }
        val tryVulkan = isVulkanGpuAvailable()
        val requestedSlots = if (allowParallelBatching && !parallel2SlotFailedForSession && memInfo != null) {
            QwenRoleReasonerCore.recommendedParallelSlots(
                totalMemBytes = memInfo.totalMem,
                availMemBytes = memInfo.availMem,
                useVulkanGpu = tryVulkan
            )
        } else {
            1
        }

        if (launchServerProcess(
                serverBin, modelFile, mmprojFile, nativeDir,
                threads = if (tryVulkan) vulkanThreads else cpuThreads,
                useVulkanGpu = tryVulkan, parallelSlots = requestedSlots
            )
        ) {
            return true
        }
        if (requestedSlots > 1 && tryVulkan && !vulkanGpuFailedForSession && !stopRequested) {
            Log.w(TAG, "Vulkan 2-slot boot failed — retrying with 1 slot (-np 1)")
            parallel2SlotFailedForSession = true
            if (launchServerProcess(
                    serverBin, modelFile, mmprojFile, nativeDir, vulkanThreads,
                    useVulkanGpu = true, parallelSlots = 1
                )
            ) {
                return true
            }
        }
        if (tryVulkan && !stopRequested) {
            Log.w(TAG, "Vulkan GPU boot failed — falling back to CPU (--device none -ngl 0)")
            vulkanGpuFailedForSession = true
            return launchServerProcess(
                serverBin, modelFile, mmprojFile, nativeDir, cpuThreads,
                useVulkanGpu = false, parallelSlots = 1
            )
        }
        return false
    }

    private fun launchServerProcess(
        serverBin: File,
        modelFile: File,
        mmprojFile: File,
        nativeDir: String,
        threads: Int,
        useVulkanGpu: Boolean,
        parallelSlots: Int = 1
    ): Boolean {
        if (stopRequested) return false
        val port = runCatching { ServerSocket(0).use { it.localPort } }.getOrElse { return false }
        val slots = parallelSlots.coerceIn(1, 2)
        val args = QwenRoleReasonerCore.buildServerCommandArgs(
            serverPath = serverBin.absolutePath,
            modelPath = modelFile.absolutePath,
            mmprojPath = mmprojFile.absolutePath,
            port = port,
            threads = threads,
            useVulkanGpu = useVulkanGpu,
            parallelSlots = slots
        )
        val pb = ProcessBuilder(args)
        pb.redirectErrorStream(true)
        pb.environment()["LD_LIBRARY_PATH"] = nativeDir

        return try {
            synchronized(recentLogs) { recentLogs.clear() }
            val proc = pb.start()
            activeProcess = proc
            activePort = port
            activeUsingVulkan = useVulkanGpu
            activeParallelSlots = slots
            startLogDrain(proc)

            val deadline = System.currentTimeMillis() + SERVER_BOOT_TIMEOUT_MS
            while (System.currentTimeMillis() < deadline) {
                if (stopRequested || !proc.isAlive) {
                    Log.w(TAG, "llama-server stopped early (vulkan=$useVulkanGpu, slots=$slots): ${recentLogSummary()}")
                    stopSession()
                    return false
                }
                if (isServerHealthy(port)) {
                    if (useVulkanGpu && !runStartupLogprobsSelfTest(port)) {
                        if (stopRequested) {
                            stopSession()
                            return false
                        }
                        Log.w(TAG, "Vulkan GPU failed logprobs self-test — disabling Vulkan for this build and falling back to CPU")
                        markVulkanDisabledForBuild("failed startup logprobs self-test")
                        stopSession()
                        return false
                    }
                    val backend = if (useVulkanGpu) "Vulkan GPU (-ngl 99, -np $slots)" else "CPU (-ngl 0)"
                    Log.i(TAG, "Qwen3.5-2B session ready on 127.0.0.1:$port (threads=$threads, backend=$backend)")
                    return true
                }
                Thread.sleep(200L)
            }
            Log.w(TAG, "llama-server boot timed out (vulkan=$useVulkanGpu, slots=$slots): ${recentLogSummary()}")
            stopSession()
            false
        } catch (e: Exception) {
            Log.w(TAG, "Failed to launch Qwen3.5-2B session (vulkan=$useVulkanGpu, slots=$slots)", e)
            stopSession()
            false
        }
    }

    /** Thread-safe SoM JPEG encoder that can run on an async prefetch thread while the GPU infers. */
    fun prepareSetOfMarkJpeg(
        sourceBitmap: Bitmap,
        payload: QwenRoleReasonerCore.VlmPhotoReviewPayload
    ): ByteArray? {
        if (payload.faces.isEmpty() || sourceBitmap.isRecycled) return null
        val zoomed = QwenRoleReasonerCore.selectZoomedCropFaces(payload.faces, posterCue = payload.posterCue)
        return renderSetOfMarkJpeg(
            source = sourceBitmap,
            faces = payload.faces,
            posterCue = payload.posterCue,
            zoomedFaces = zoomed
        )
    }

    /**
     * One-shot text-only probe verifying `llama-server` returns real continuous `top_logprobs`
     * (catching broken Adreno Vulkan builds where `top_logprobs` is null / `0.95f` fallback).
     */
    private fun runStartupLogprobsSelfTest(port: Int): Boolean {
        val requestJson = buildJsonObject {
            put("model", "local")
            put("temperature", 0.0)
            put("max_tokens", 12)
            put("cache_prompt", false)
            put("logprobs", true)
            put("top_logprobs", 16)
            put("grammar", QwenRoleReasonerCore.buildRoleGrammar(1))
            put(
                "messages",
                buildJsonArray {
                    add(
                        buildJsonObject {
                            put("role", "system")
                            put("content", QwenRoleReasonerCore.SYSTEM_PROMPT)
                        }
                    )
                    add(
                        buildJsonObject {
                            put("role", "user")
                            put("content", "Classify face #1 (a person standing slightly behind a small group, partially turned, unclear whether they are with the group or passing by). Output ONLY compact JSON with key \"1\" set to \"S\" or \"B\".")
                        }
                    )
                }
            )
        }
        val req = Request.Builder()
            .url("http://127.0.0.1:$port/v1/chat/completions")
            .post(requestJson.toString().toRequestBody(JSON_MEDIA_TYPE))
            .build()
        val selfTestClient = loopbackClient.newBuilder()
            .callTimeout(30, TimeUnit.SECONDS)
            .build()
        return runCatching {
            selfTestClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return@use false
                val rawBody = resp.body?.string().orEmpty()
                if (rawBody.isBlank()) return@use false
                val root = jsonParser.parseToJsonElement(rawBody).jsonObject
                val firstChoice = root["choices"]?.jsonArray?.firstOrNull()?.jsonObject ?: return@use false
                val msg = firstChoice["message"]?.jsonObject ?: return@use false
                val content = (msg["content"] as? JsonPrimitive)?.contentOrNull.orEmpty()
                val lpContent: JsonArray? = runCatching {
                    firstChoice["logprobs"]?.jsonObject?.get("content")?.jsonArray
                }.getOrNull()
                val parsed = QwenRoleReasonerCore.parseJsonLogprobsDetailed(content, lpContent, expectedCount = 1)
                val ok = QwenRoleReasonerCore.isSelfTestLogprobsHealthy(parsed, expectedKey = 1)
                Log.i(TAG, "Qwen startup logprobs self-test: ok=$ok realKeys=${parsed.realLogprobKeys} probs=${parsed.probs}")
                ok
            }
        }.getOrDefault(false)
    }

    fun evaluatePhoto(
        sourceBitmap: Bitmap,
        payload: QwenRoleReasonerCore.VlmPhotoReviewPayload,
        focused: Boolean = false,
        galleryPriors: Map<Int, QwenRoleReasonerCore.FaceGalleryPrior> = emptyMap(),
        preRenderedJpegBytes: ByteArray? = null,
        allowTwoViewFlip: Boolean = true
    ): Map<Int, Float>? = evaluatePhotoDetailed(
        sourceBitmap = sourceBitmap,
        payload = payload,
        focused = focused,
        galleryPriors = galleryPriors,
        preRenderedJpegBytes = preRenderedJpegBytes,
        allowTwoViewFlip = allowTwoViewFlip
    )?.probs

    fun evaluatePhotoDetailed(
        sourceBitmap: Bitmap,
        payload: QwenRoleReasonerCore.VlmPhotoReviewPayload,
        focused: Boolean = false,
        galleryPriors: Map<Int, QwenRoleReasonerCore.FaceGalleryPrior> = emptyMap(),
        preRenderedJpegBytes: ByteArray? = null,
        allowTwoViewFlip: Boolean = true
    ): EvaluatedPhotoProbs? {
        if (payload.faces.isEmpty() || (preRenderedJpegBytes == null && sourceBitmap.isRecycled)) return null
        val port = activePort
        val proc = activeProcess
        if (proc == null || !proc.isAlive || port <= 0) {
            if (!startSession()) return null
        }
        val activePortNow = activePort
        if (activePortNow <= 0) return null

        val zoomedFaces = QwenRoleReasonerCore.selectZoomedCropFaces(payload.faces, posterCue = payload.posterCue)
        val hasStrip = zoomedFaces.isNotEmpty() || payload.hasZoomedCropStrip
        val jpegBytes = preRenderedJpegBytes
            ?: renderSetOfMarkJpeg(sourceBitmap, payload.faces, posterCue = payload.posterCue, zoomedFaces = zoomedFaces)
            ?: return null
        val firstPass = executeSingleSomCallDetailed(
            activePortNow = activePortNow,
            jpegBytes = jpegBytes,
            payload = payload.copy(hasZoomedCropStrip = hasStrip),
            focused = focused,
            galleryPriors = galleryPriors
        ) ?: return null
        val firstResult = EvaluatedPhotoProbs(firstPass.probs, firstPass.realLogprobKeys)

        val firstUsedDense = QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(payload)
        fun calibrateFirstPassSingleView(): EvaluatedPhotoProbs {
            if (focused) return firstResult
            val cal = HashMap<Int, Float>(firstPass.probs.size)
            for ((som, p1) in firstPass.probs) {
                cal[som] = if (som in firstPass.realLogprobKeys) {
                    QwenRoleReasonerCore.calibrateSingleViewPlatt(p1, firstUsedDense)
                } else p1
            }
            return EvaluatedPhotoProbs(cal, firstPass.realLogprobKeys)
        }

        // Selective 2-view horizontal-flip ensembling ONLY on uncertain / SRS-conflicting cases
        // (and only on Vulkan GPU so CPU fallback stays fast and single-pass, with Platt calibration!).
        if (!allowTwoViewFlip || !activeUsingVulkan || stopRequested || sourceBitmap.isRecycled || sourceBitmap.width < 64) {
            return calibrateFirstPassSingleView()
        }
        val needsFlip = payload.faces.any { f ->
            if (f.somNumber !in firstPass.realLogprobKeys) return@any false
            val p1 = firstPass.probs[f.somNumber] ?: return@any false
            val srsP = galleryPriors[f.faceIndex]?.setTransformerProb?.takeIf { it in 0f..1f } ?: f.setTransformerProb
            QwenRoleReasonerCore.needsSecondViewEnsemble(p1, srsP)
        }
        if (!needsFlip) return calibrateFirstPassSingleView()

        val flippedBitmap = runCatching {
            val m = android.graphics.Matrix().apply { postScale(-1f, 1f, sourceBitmap.width * 0.5f, sourceBitmap.height * 0.5f) }
            Bitmap.createBitmap(sourceBitmap, 0, 0, sourceBitmap.width, sourceBitmap.height, m, true)
        }.getOrNull() ?: return calibrateFirstPassSingleView()
        return try {
            val flippedFaces = QwenRoleReasonerCore.mirrorFacesHorizontally(payload.faces)
            val flippedZoomed = QwenRoleReasonerCore.selectZoomedCropFaces(flippedFaces, posterCue = payload.posterCue)
            val flippedJpeg = renderSetOfMarkJpeg(
                source = flippedBitmap,
                faces = flippedFaces,
                posterCue = payload.posterCue,
                zoomedFaces = flippedZoomed
            ) ?: return calibrateFirstPassSingleView()
            // Dual-polarity flip ensemble: run the OPPOSITE-polarity prompt on the mirrored view
            // (v1 Subject-biased + v4b Bystander-biased) and combine via DEV-fitted Platt logits!
            val secondPass = executeSingleSomCallDetailed(
                activePortNow = activePortNow,
                jpegBytes = flippedJpeg,
                payload = payload.copy(faces = flippedFaces, hasZoomedCropStrip = flippedZoomed.isNotEmpty()),
                focused = focused,
                galleryPriors = galleryPriors,
                forceDenseCrowdOverride = if (focused) null else !firstUsedDense
            ) ?: return calibrateFirstPassSingleView()
            val combined = HashMap<Int, Float>(firstPass.probs.size)
            val combinedRealKeys = HashSet<Int>(firstPass.realLogprobKeys.size)
            for ((som, p1) in firstPass.probs) {
                val p1Real = som in firstPass.realLogprobKeys
                val p2Real = som in secondPass.realLogprobKeys
                val p2 = secondPass.probs[som]
                // Never blend fallback 0.95/0.05 answers with each other into a fake 0.50 tie!
                if (p1Real && p2Real && p2 != null) {
                    combined[som] = if (focused) {
                        QwenRoleReasonerCore.combineTwoViewLogOdds(p1, p2)
                    } else {
                        val pV1 = if (firstUsedDense) p2 else p1
                        val pV4b = if (firstUsedDense) p1 else p2
                        QwenRoleReasonerCore.combineDualPolarityPlatt(pV1, pV4b)
                    }
                    combinedRealKeys.add(som)
                } else if (p1Real) {
                    combined[som] = if (focused) p1 else QwenRoleReasonerCore.calibrateSingleViewPlatt(p1, firstUsedDense)
                    combinedRealKeys.add(som)
                } else if (p2Real && p2 != null) {
                    combined[som] = if (focused) p2 else QwenRoleReasonerCore.calibrateSingleViewPlatt(p2, !firstUsedDense)
                    combinedRealKeys.add(som)
                } else {
                    combined[som] = p1
                }
            }
            EvaluatedPhotoProbs(combined, combinedRealKeys)
        } finally {
            if (flippedBitmap !== sourceBitmap && !flippedBitmap.isRecycled) flippedBitmap.recycle()
        }
    }

    private fun executeSingleSomCallDetailed(
        activePortNow: Int,
        jpegBytes: ByteArray,
        payload: QwenRoleReasonerCore.VlmPhotoReviewPayload,
        focused: Boolean,
        galleryPriors: Map<Int, QwenRoleReasonerCore.FaceGalleryPrior>,
        forceDenseCrowdOverride: Boolean? = null
    ): QwenRoleReasonerCore.ParsedRoleProbs? {
        val b64 = Base64.encodeToString(jpegBytes, Base64.NO_WRAP)
        val totalFaces = payload.faces.size
        val grammar = QwenRoleReasonerCore.buildRoleGrammar(totalFaces)
        val promptText = if (focused) {
            QwenRoleReasonerCore.focusedPromptWithContext(
                faces = payload.faces,
                galleryPriors = galleryPriors
            )
        } else {
            QwenRoleReasonerCore.buildUserPromptWithContext(
                faces = payload.faces,
                galleryPriors = galleryPriors,
                hasZoomedCropStrip = payload.hasZoomedCropStrip,
                useDenseCrowdPrompt = forceDenseCrowdOverride ?: QwenRoleReasonerCore.shouldUseDenseCrowdPrompt(payload)
            )
        }
        // Keep `cache_prompt = false` when running `-np 2` so Qwen3.5's hybrid Gated-DeltaNet
        // recurrent layers stay 100% isolated per slot (verified -3 fewer errors on Locked V2!).
        val usePromptCache = activeParallelSlots <= 1
        val requestJson = buildJsonObject {
            put("model", "local")
            put("temperature", 0.0)
            put("max_tokens", QwenRoleReasonerCore.maxCompletionTokensFor(totalFaces))
            put("cache_prompt", usePromptCache)
            put("logprobs", true)
            put("top_logprobs", 6)
            if (grammar.isNotEmpty()) put("grammar", grammar)
            put(
                "messages",
                buildJsonArray {
                    add(
                        buildJsonObject {
                            put("role", "system")
                            put("content", QwenRoleReasonerCore.SYSTEM_PROMPT)
                        }
                    )
                    add(
                        buildJsonObject {
                            put("role", "user")
                            put(
                                "content",
                                buildJsonArray {
                                    add(
                                        buildJsonObject {
                                            put("type", "image_url")
                                            put(
                                                "image_url",
                                                buildJsonObject {
                                                    put("url", "data:image/jpeg;base64,$b64")
                                                }
                                            )
                                        }
                                    )
                                    add(
                                        buildJsonObject {
                                            put("type", "text")
                                            put("text", promptText)
                                        }
                                    )
                                }
                            )
                        }
                    )
                }
            )
        }

        val req = Request.Builder()
            .url("http://127.0.0.1:$activePortNow/v1/chat/completions")
            .post(requestJson.toString().toRequestBody(JSON_MEDIA_TYPE))
            .build()

        return try {
            loopbackClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) {
                    Log.w(TAG, "VLM HTTP ${resp.code} on ${payload.itemId}")
                    return null
                }
                val rawBody = resp.body?.string().orEmpty()
                if (rawBody.isBlank()) return null
                val root = jsonParser.parseToJsonElement(rawBody).jsonObject
                val firstChoice = root["choices"]?.jsonArray?.firstOrNull()?.jsonObject ?: return null
                val msg = firstChoice["message"]?.jsonObject ?: return null
                val content = (msg["content"] as? JsonPrimitive)?.contentOrNull.orEmpty()
                val lpContent: JsonArray? = runCatching {
                    firstChoice["logprobs"]?.jsonObject?.get("content")?.jsonArray
                }.getOrNull()
                val parsed = QwenRoleReasonerCore.parseJsonLogprobsDetailed(
                    content = content,
                    logprobsContent = lpContent,
                    expectedCount = totalFaces
                )
                if (activeUsingVulkan && !stopRequested && !parsed.hasAnyRealLogprobs && parsed.probs.isNotEmpty()) {
                    val retryPort = synchronized(sessionLock) {
                        if (activeUsingVulkan && !stopRequested && activePort == activePortNow) {
                            Log.w(TAG, "Vulkan session returned fallback-only probabilities without real logprobs on ${payload.itemId} — disabling Vulkan for this build and retrying on CPU")
                            markVulkanDisabledForBuild("missing real logprobs during inference")
                            stopSession()
                            if (!stopRequested && startSession(allowParallelBatching = false) && activePort > 0) {
                                activePort
                            } else -1
                        } else if (!activeUsingVulkan && !stopRequested && activePort > 0) {
                            // Another concurrent -np 2 slot already restarted cleanly on CPU.
                            activePort
                        } else -1
                    }
                    if (retryPort > 0) {
                        return executeSingleSomCallDetailed(
                            activePortNow = retryPort,
                            jpegBytes = jpegBytes,
                            payload = payload,
                            focused = focused,
                            galleryPriors = galleryPriors,
                            forceDenseCrowdOverride = forceDenseCrowdOverride
                        )
                    }
                }
                parsed
            }
        } catch (e: Exception) {
            Log.w(TAG, "VLM inference error on ${payload.itemId}: ${e.message}")
            if (activeProcess?.isAlive != true) {
                if (activeUsingVulkan && !stopRequested) vulkanGpuFailedForSession = true
                stopSession()
            }
            null
        }
    }

    fun stopSession() = synchronized(sessionLock) {
        val proc = activeProcess
        activeProcess = null
        activePort = -1
        activeUsingVulkan = false
        activeParallelSlots = 1
        if (proc != null) {
            runCatching { proc.destroy() }
            runCatching {
                if (!proc.waitFor(2, TimeUnit.SECONDS)) {
                    proc.destroyForcibly()
                    proc.waitFor(1, TimeUnit.SECONDS)
                }
            }
        }
        runCatching { logDrainThread?.interrupt() }
        logDrainThread = null
    }

    private fun isServerHealthy(port: Int): Boolean = runCatching {
        val req = Request.Builder()
            .url("http://127.0.0.1:$port/health")
            .get()
            .build()
        healthClient.newCall(req).execute().use { it.isSuccessful }
    }.getOrDefault(false)

    private fun startLogDrain(proc: Process) {
        val t = Thread {
            runCatching {
                BufferedReader(InputStreamReader(proc.inputStream)).use { br ->
                    while (!Thread.currentThread().isInterrupted) {
                        val line = br.readLine() ?: break
                        synchronized(recentLogs) {
                            if (recentLogs.size >= 30) recentLogs.removeFirst()
                            recentLogs.addLast(line)
                        }
                    }
                }
            }
        }.apply {
            name = "LuminaQwenServerLogDrain"
            isDaemon = true
            start()
        }
        logDrainThread = t
    }

    private fun recentLogSummary(): String = synchronized(recentLogs) {
        recentLogs.takeLast(8).joinToString(" | ")
    }

    private fun renderSetOfMarkJpeg(
        source: Bitmap,
        faces: List<QwenRoleReasonerCore.VlmFaceEvidence>,
        posterCue: Boolean = false,
        zoomedFaces: List<QwenRoleReasonerCore.VlmFaceEvidence> = emptyList()
    ): ByteArray? {
        val srcW = source.width
        val srcH = source.height
        if (srcW < 32 || srcH < 32 || faces.isEmpty()) return null
        val maxEdge = QwenRoleReasonerCore.adaptiveResolutionForFaces(
            faces,
            posterCue = posterCue,
            isCpuFallback = !activeUsingVulkan && !isVulkanGpuAvailable()
        )
        val scale = minOf(1.0f, maxEdge.toFloat() / maxOf(srcW, srcH).toFloat())
        val nw = (srcW * scale).roundToInt().coerceAtLeast(16)
        val nh = (srcH * scale).roundToInt().coerceAtLeast(16)
        val stripH = if (zoomedFaces.isNotEmpty()) 140 else 0

        val canvasBitmap = Bitmap.createBitmap(nw, nh + stripH, Bitmap.Config.ARGB_8888)
        return try {
            val canvas = Canvas(canvasBitmap)
            val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG)
            canvas.drawBitmap(source, null, Rect(0, 0, nw, nh), bitmapPaint)

            val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                color = Color.BLACK
                strokeWidth = 2.8f
            }
            val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = 1.8f
            }
            val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.FILL
            }
            val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                typeface = Typeface.DEFAULT_BOLD
                textSize = if (faces.size >= 10) 12.5f else 14.5f
            }
            val placedBadges = ArrayList<RectF>(faces.size)
            val textBounds = Rect()

            val ordered = faces.sortedBy { it.somNumber }
            // Precompute all face rects so badge placement avoids covering ANY neighbor's face!
            val allFaceRects = ordered.map { f ->
                val fx0 = (f.left * nw).coerceIn(1f, (nw - 3).toFloat())
                val fy0 = (f.top * nh).coerceIn(1f, (nh - 3).toFloat())
                val fx1 = (f.right * nw).coerceIn(fx0 + 2f, (nw - 1).toFloat())
                val fy1 = (f.bottom * nh).coerceIn(fy0 + 2f, (nh - 1).toFloat())
                RectF(fx0, fy0, fx1, fy1)
            }
            for ((idx, f) in ordered.withIndex()) {
                val color = PALETTE[idx % PALETTE.size]
                val rawRect = allFaceRects[idx]
                val facePxW = rawRect.width()
                val facePxH = rawRect.height()
                // Outward-pad small faces by 2.0px with a crisp thin closed stroke so 100% of face
                // pixels stay visible while giving Qwen3.5-2B clear box boundaries at 768px.
                val pad = if (minOf(facePxW, facePxH) < 34f) 2.0f else 0.5f
                val x0 = (rawRect.left - pad).coerceIn(1f, (nw - 3).toFloat())
                val y0 = (rawRect.top - pad).coerceIn(1f, (nh - 3).toFloat())
                val x1 = (rawRect.right + pad).coerceIn(x0 + 2f, (nw - 1).toFloat())
                val y1 = (rawRect.bottom + pad).coerceIn(y0 + 2f, (nh - 1).toFloat())

                val isTiny = facePxW < 26f
                haloPaint.strokeWidth = if (isTiny) 2.4f else 3.0f
                canvas.drawRect(x0, y0, x1, y1, haloPaint)
                boxPaint.color = color
                boxPaint.strokeWidth = if (isTiny) 1.3f else 2.0f
                canvas.drawRect(x0, y0, x1, y1, boxPaint)

                val label = f.somNumber.toString()
                textPaint.getTextBounds(label, 0, label.length, textBounds)
                val padX = 3.5f
                val padY = 2.5f
                val bw = textBounds.width() + padX * 2f
                val bh = textBounds.height() + padY * 2f

                val candidates = arrayOf(
                    floatArrayOf(x0, y0 - bh - 1.5f),
                    floatArrayOf(x0, y1 + 2f),
                    floatArrayOf(x1 - bw, y0 - bh - 1.5f),
                    floatArrayOf(x1 - bw, y1 + 2f),
                    floatArrayOf(x0 - bw - 1.5f, y0),
                    floatArrayOf(x1 + 2f, y0)
                )
                // Pass 1: avoid BOTH previously placed badges AND all neighbor face rects
                var chosen: RectF? = null
                for (c in candidates) {
                    val cx = c[0].coerceIn(0f, (nw - bw).coerceAtLeast(0f))
                    val cy = c[1].coerceIn(0f, (nh - bh).coerceAtLeast(0f))
                    val rect = RectF(cx, cy, cx + bw, cy + bh)
                    if (placedBadges.none { RectF.intersects(it, rect) } &&
                        allFaceRects.none { RectF.intersects(it, rect) }
                    ) {
                        chosen = rect
                        break
                    }
                }
                // Pass 2: avoid previously placed badges only
                if (chosen == null) {
                    for (c in candidates) {
                        val cx = c[0].coerceIn(0f, (nw - bw).coerceAtLeast(0f))
                        val cy = c[1].coerceIn(0f, (nh - bh).coerceAtLeast(0f))
                        val rect = RectF(cx, cy, cx + bw, cy + bh)
                        if (placedBadges.none { RectF.intersects(it, rect) }) {
                            chosen = rect
                            break
                        }
                    }
                }
                val badge = chosen ?: run {
                    val cx = x0.coerceIn(0f, (nw - bw).coerceAtLeast(0f))
                    val cy = (if (y0 >= bh + 1.5f) y0 - bh - 1.5f else y1 + 2f).coerceIn(0f, (nh - bh).coerceAtLeast(0f))
                    RectF(cx, cy, cx + bw, cy + bh)
                }
                placedBadges.add(badge)

                fillPaint.color = color
                canvas.drawRect(badge, fillPaint)
                canvas.drawRect(badge, haloPaint.apply { strokeWidth = 1f })
                haloPaint.strokeWidth = 2.8f

                val lum = 0.299f * Color.red(color) + 0.587f * Color.green(color) + 0.114f * Color.blue(color)
                textPaint.color = if (lum > 155f) Color.BLACK else Color.WHITE
                canvas.drawText(
                    label,
                    badge.left + padX - textBounds.left,
                    badge.top + padY - textBounds.top,
                    textPaint
                )
            }

            // Native-resolution zoomed face-crop strip for small/edge/poster faces (`1.8×` padded crops)
            if (zoomedFaces.isNotEmpty() && stripH > 0) {
                val bgPaint = Paint().apply { color = Color.rgb(18, 18, 22); style = Paint.Style.FILL }
                canvas.drawRect(0f, nh.toFloat(), nw.toFloat(), (nh + stripH).toFloat(), bgPaint)
                val count = zoomedFaces.size.coerceAtMost(6)
                val gap = 6f
                val cellW = ((nw - gap * (count + 1)) / count.toFloat()).coerceAtLeast(32f)
                val cellH = (stripH - 12f).coerceAtLeast(32f)
                val cellSize = minOf(cellW, cellH)
                val startX = (nw - (cellSize * count + gap * (count - 1))) * 0.5f
                val cellTop = nh + (stripH - cellSize) * 0.5f
                val idxBySom = ordered.withIndex().associate { (idx, f) -> f.somNumber to idx }
                for (ci in 0 until count) {
                    val zf = zoomedFaces[ci]
                    val color = PALETTE[(idxBySom[zf.somNumber] ?: ci) % PALETTE.size]
                    val cx = ((zf.left + zf.right) * 0.5f) * srcW
                    val cy = ((zf.top + zf.bottom) * 0.5f) * srcH
                    val side = maxOf((zf.right - zf.left) * srcW, (zf.bottom - zf.top) * srcH) * 1.8f
                    val rL = (cx - side * 0.5f).toInt()
                    val rT = (cy - side * 0.5f).toInt()
                    val rR = (cx + side * 0.5f).toInt().coerceAtLeast(rL + 8)
                    val rB = (cy + side * 0.5f).toInt().coerceAtLeast(rT + 8)
                    val cropBmp = if (rL < 0 || rR > srcW || rT < 0 || rB > srcH) {
                        BorderReflectionHelper.extractMirrorPaddedRoi(source, rL, rT, rR, rB)
                    } else {
                        runCatching { Bitmap.createBitmap(source, rL, rT, rR - rL, rB - rT) }.getOrNull()
                    }
                    val leftX = startX + ci * (cellSize + gap)
                    val dst = RectF(leftX, cellTop, leftX + cellSize, cellTop + cellSize)
                    if (cropBmp != null) {
                        try {
                            canvas.drawBitmap(cropBmp, null, dst, bitmapPaint)
                        } finally {
                            cropBmp.recycle()
                        }
                    }
                    boxPaint.color = color
                    boxPaint.strokeWidth = 2.4f
                    canvas.drawRect(dst, boxPaint)
                    val lbl = zf.somNumber.toString()
                    textPaint.getTextBounds(lbl, 0, lbl.length, textBounds)
                    val bW = textBounds.width() + 7f
                    val bH = textBounds.height() + 5f
                    val bRect = RectF(dst.left + 2f, dst.top + 2f, dst.left + 2f + bW, dst.top + 2f + bH)
                    fillPaint.color = color
                    canvas.drawRect(bRect, fillPaint)
                    val lum = 0.299f * Color.red(color) + 0.587f * Color.green(color) + 0.114f * Color.blue(color)
                    textPaint.color = if (lum > 155f) Color.BLACK else Color.WHITE
                    canvas.drawText(lbl, bRect.left + 3.5f - textBounds.left, bRect.top + 2.5f - textBounds.top, textPaint)
                }
            }

            ByteArrayOutputStream(48 * 1024).use { bos ->
                canvasBitmap.compress(Bitmap.CompressFormat.JPEG, 88, bos)
                bos.toByteArray()
            }
        } finally {
            canvasBitmap.recycle()
        }
    }

    /**
     * Visual Pair Identity Judge using the active Qwen3.5-2B loopback session.
     * Renders up to 2 crops of [cropsA] on the left ("A") and up to 2 crops of [cropsB] on the right
     * ("B") onto a compact `448×240` side-by-side contact sheet and returns calibrated `P(same)`.
     */
    fun evaluateIdentityPair(
        cropsA: List<Bitmap>,
        cropsB: List<Bitmap>,
        isPet: Boolean,
        speciesLabel: String = "person"
    ): Float? {
        val validA = cropsA.filter { !it.isRecycled }.take(2)
        val validB = cropsB.filter { !it.isRecycled }.take(2)
        if (validA.isEmpty() || validB.isEmpty()) return null
        val port = activePort
        val proc = activeProcess
        if (proc == null || !proc.isAlive || port <= 0) {
            if (!startSession()) return null
        }
        val activePortNow = activePort
        if (activePortNow <= 0) return null

        val jpegBytes = renderIdentityPairSheetJpeg(validA, validB) ?: return null
        val b64 = Base64.encodeToString(jpegBytes, Base64.NO_WRAP)
        val noun = if (isPet) speciesLabel.ifBlank { "pet" } else "person"
        val userText = "Are the $noun crop(s) on the left (A) and right (B) the exact same individual $noun?"
        val requestJson = buildJsonObject {
            put("model", "local")
            put("temperature", 0.0)
            put("max_tokens", 12)
            put("cache_prompt", activeParallelSlots <= 1)
            put("logprobs", true)
            put("top_logprobs", 6)
            put("grammar", QwenRoleReasonerCore.PAIR_JUDGE_GRAMMAR.trim())
            put(
                "messages",
                buildJsonArray {
                    add(
                        buildJsonObject {
                            put("role", "system")
                            put("content", QwenRoleReasonerCore.PAIR_JUDGE_SYSTEM_PROMPT)
                        }
                    )
                    add(
                        buildJsonObject {
                            put("role", "user")
                            put(
                                "content",
                                buildJsonArray {
                                    add(
                                        buildJsonObject {
                                            put("type", "image_url")
                                            put(
                                                "image_url",
                                                buildJsonObject {
                                                    put("url", "data:image/jpeg;base64,$b64")
                                                }
                                            )
                                        }
                                    )
                                    add(
                                        buildJsonObject {
                                            put("type", "text")
                                            put("text", userText)
                                        }
                                    )
                                }
                            )
                        }
                    )
                }
            )
        }
        val req = Request.Builder()
            .url("http://127.0.0.1:$activePortNow/v1/chat/completions")
            .post(requestJson.toString().toRequestBody(JSON_MEDIA_TYPE))
            .build()
        return try {
            loopbackClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return null
                val rawBody = resp.body?.string().orEmpty()
                if (rawBody.isBlank()) return null
                val root = jsonParser.parseToJsonElement(rawBody).jsonObject
                val firstChoice = root["choices"]?.jsonArray?.firstOrNull()?.jsonObject ?: return null
                val msg = firstChoice["message"]?.jsonObject ?: return null
                val content = (msg["content"] as? JsonPrimitive)?.contentOrNull.orEmpty()
                val lpContent: JsonArray? = runCatching {
                    firstChoice["logprobs"]?.jsonObject?.get("content")?.jsonArray
                }.getOrNull()
                QwenRoleReasonerCore.parsePairJudgeLogprobsDetailed(content, lpContent)
                    ?.takeIf { it.usedRealLogprobs }
                    ?.prob
            }
        } catch (e: Exception) {
            Log.w(TAG, "Qwen pair judge failed: ${e.message}")
            if (activeProcess?.isAlive != true) {
                if (activeUsingVulkan && !stopRequested) vulkanGpuFailedForSession = true
                stopSession()
            }
            null
        }
    }

    private fun renderIdentityPairSheetJpeg(cropsA: List<Bitmap>, cropsB: List<Bitmap>): ByteArray? {
        val outW = 448
        val outH = 240
        val sheet = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        return try {
            val canvas = Canvas(sheet)
            canvas.drawColor(Color.rgb(24, 24, 28))
            val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
            val dividerPaint = Paint().apply { color = Color.rgb(90, 90, 100); strokeWidth = 4f }
            val labelBg = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(195, 0, 0, 0) }
            val labelText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.WHITE
                textSize = 22f
                typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            }

            fun drawSide(crops: List<Bitmap>, startX: Float, sideW: Float, label: String) {
                val pad = 8f
                val top = 34f
                val availH = outH - top - pad
                val availW = sideW - pad * 2f
                if (crops.size == 1) {
                    val bmp = crops[0]
                    val dst = fitCenterRect(bmp.width, bmp.height, startX + pad, top, availW, availH)
                    canvas.drawBitmap(bmp, null, dst, paint)
                } else {
                    val cellW = (availW - pad) * 0.5f
                    crops.take(2).forEachIndexed { idx, bmp ->
                        val cx = startX + pad + idx * (cellW + pad)
                        val dst = fitCenterRect(bmp.width, bmp.height, cx, top, cellW, availH)
                        canvas.drawBitmap(bmp, null, dst, paint)
                    }
                }
                canvas.drawRoundRect(RectF(startX + 8f, 6f, startX + 38f, 30f), 6f, 6f, labelBg)
                canvas.drawText(label, startX + 15f, 26f, labelText)
            }

            drawSide(cropsA, 0f, outW * 0.5f - 2f, "A")
            canvas.drawLine(outW * 0.5f, 0f, outW * 0.5f, outH.toFloat(), dividerPaint)
            drawSide(cropsB, outW * 0.5f + 2f, outW * 0.5f - 2f, "B")

            ByteArrayOutputStream(32 * 1024).use { bos ->
                sheet.compress(Bitmap.CompressFormat.JPEG, 88, bos)
                bos.toByteArray()
            }
        } finally {
            sheet.recycle()
        }
    }

    /**
     * Real-Person vs. Poster/Painting/Screen Verifier using the active Qwen3.5-2B loopback session.
     * Renders a contextual `384×384` crop around [normBox] (expanded ~2.4× to reveal frames, walls,
     * paper edges, or TV bezels) with a crisp red outline on the target face and returns calibrated
     * `P(real_person) in 0..1`.
     */
    fun evaluateRealVsPrintedFace(
        sourceBitmap: Bitmap,
        normBox: PersonMemoryEngine.FaceBox
    ): Float? {
        if (sourceBitmap.isRecycled || !normBox.isValidBox) return null
        val port = activePort
        val proc = activeProcess
        if (proc == null || !proc.isAlive || port <= 0) {
            if (!startSession()) return null
        }
        val activePortNow = activePort
        if (activePortNow <= 0) return null

        val jpegBytes = renderContextualFaceCropJpeg(sourceBitmap, normBox) ?: return null
        val b64 = Base64.encodeToString(jpegBytes, Base64.NO_WRAP)
        val requestJson = buildJsonObject {
            put("model", "local")
            put("temperature", 0.0)
            put("max_tokens", 12)
            put("cache_prompt", activeParallelSlots <= 1)
            put("logprobs", true)
            put("top_logprobs", 6)
            put("grammar", QwenRoleReasonerCore.POSTER_JUDGE_GRAMMAR.trim())
            put(
                "messages",
                buildJsonArray {
                    add(
                        buildJsonObject {
                            put("role", "system")
                            put("content", QwenRoleReasonerCore.POSTER_JUDGE_SYSTEM_PROMPT)
                        }
                    )
                    add(
                        buildJsonObject {
                            put("role", "user")
                            put(
                                "content",
                                buildJsonArray {
                                    add(
                                        buildJsonObject {
                                            put("type", "image_url")
                                            put(
                                                "image_url",
                                                buildJsonObject {
                                                    put("url", "data:image/jpeg;base64,$b64")
                                                }
                                            )
                                        }
                                    )
                                    add(
                                        buildJsonObject {
                                            put("type", "text")
                                            put("text", "Is the face inside the red rectangle a real live person (yes) or a printed poster/painting/screen/statue (no)?")
                                        }
                                    )
                                }
                            )
                        }
                    )
                }
            )
        }
        val req = Request.Builder()
            .url("http://127.0.0.1:$activePortNow/v1/chat/completions")
            .post(requestJson.toString().toRequestBody(JSON_MEDIA_TYPE))
            .build()
        return try {
            loopbackClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return null
                val rawBody = resp.body?.string().orEmpty()
                if (rawBody.isBlank()) return null
                val root = jsonParser.parseToJsonElement(rawBody).jsonObject
                val firstChoice = root["choices"]?.jsonArray?.firstOrNull()?.jsonObject ?: return null
                val msg = firstChoice["message"]?.jsonObject ?: return null
                val content = (msg["content"] as? JsonPrimitive)?.contentOrNull.orEmpty()
                val lpContent: JsonArray? = runCatching {
                    firstChoice["logprobs"]?.jsonObject?.get("content")?.jsonArray
                }.getOrNull()
                QwenRoleReasonerCore.parsePosterJudgeLogprobsDetailed(content, lpContent)
                    ?.takeIf { it.usedRealLogprobs }
                    ?.prob
            }
        } catch (e: Exception) {
            Log.w(TAG, "Qwen poster judge failed: ${e.message}")
            if (activeProcess?.isAlive != true) {
                if (activeUsingVulkan && !stopRequested) vulkanGpuFailedForSession = true
                stopSession()
            }
            null
        }
    }

    private fun renderContextualFaceCropJpeg(
        source: Bitmap,
        normBox: PersonMemoryEngine.FaceBox
    ): ByteArray? {
        val sw = source.width
        val sh = source.height
        if (sw < 16 || sh < 16) return null
        val fx0 = (normBox.left * sw).coerceIn(0f, (sw - 1).toFloat())
        val fy0 = (normBox.top * sh).coerceIn(0f, (sh - 1).toFloat())
        val fx1 = (normBox.right * sw).coerceIn(fx0 + 2f, sw.toFloat())
        val fy1 = (normBox.bottom * sh).coerceIn(fy0 + 2f, sh.toFloat())
        val fw = fx1 - fx0
        val fh = fy1 - fy0
        val ctxSize = maxOf(fw, fh) * 3.0f
        val cx = (fx0 + fx1) * 0.5f
        val cy = (fy0 + fy1) * 0.5f
        val left = (cx - ctxSize * 0.5f).roundToInt().coerceIn(0, (sw - 16).coerceAtLeast(0))
        val top = (cy - ctxSize * 0.5f).roundToInt().coerceIn(0, (sh - 16).coerceAtLeast(0))
        val right = (cx + ctxSize * 0.5f).roundToInt().coerceIn(left + 16, sw)
        val bottom = (cy + ctxSize * 0.5f).roundToInt().coerceIn(top + 16, sh)
        val cw = (right - left).coerceAtLeast(1)
        val ch = (bottom - top).coerceAtLeast(1)
        val maxEdge = 384
        val scale = minOf(maxEdge.toFloat() / maxOf(cw, ch).toFloat(), 1f)
        val outW = (cw * scale).roundToInt().coerceAtLeast(32)
        val outH = (ch * scale).roundToInt().coerceAtLeast(32)
        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        return try {
            val canvas = Canvas(out)
            val srcRect = Rect(left, top, right, bottom)
            val dstRect = RectF(0f, 0f, outW.toFloat(), outH.toFloat())
            canvas.drawBitmap(source, srcRect, dstRect, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
            val boxRect = RectF(
                ((fx0 - left) * scale).coerceIn(1f, (outW - 2).toFloat()),
                ((fy0 - top) * scale).coerceIn(1f, (outH - 2).toFloat()),
                ((fx1 - left) * scale).coerceIn(2f, (outW - 1).toFloat()),
                ((fy1 - top) * scale).coerceIn(2f, (outH - 1).toFloat())
            )
            val outline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                color = Color.rgb(255, 68, 68)
                strokeWidth = 3f
            }
            canvas.drawRect(boxRect, outline)
            ByteArrayOutputStream(24 * 1024).use { bos ->
                out.compress(Bitmap.CompressFormat.JPEG, 86, bos)
                bos.toByteArray()
            }
        } finally {
            out.recycle()
        }
    }

    private fun fitCenterRect(srcW: Int, srcH: Int, left: Float, top: Float, maxW: Float, maxH: Float): RectF {
        val sw = srcW.coerceAtLeast(1).toFloat()
        val sh = srcH.coerceAtLeast(1).toFloat()
        val scale = minOf(maxW / sw, maxH / sh)
        val dw = sw * scale
        val dh = sh * scale
        val x = left + (maxW - dw) * 0.5f
        val y = top + (maxH - dh) * 0.5f
        return RectF(x, y, x + dw, y + dh)
    }

    companion object {
        private const val TAG = "QwenRoleReasoner"
        private const val SERVER_LIB_NAME = "libllama_server.so"
        private const val VULKAN_BACKEND_LIB_NAME = "libggml-vulkan.so"
        private const val VULKAN_MIN_VERSION_1_1 = 0x401000
        private const val SERVER_BOOT_TIMEOUT_MS = 45_000L
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()

        const val MODEL_4B_FILE_NAME = "qwen35_4b_q4_0.gguf"
        const val MMPROJ_4B_FILE_NAME = "qwen35_4b_mmproj_f16.gguf"
        const val MIN_4B_TOTAL_RAM_BYTES = 11_500_000_000L

        /** Optional high-accuracy Qwen3.5-4B selection on >= 12 GB RAM devices when installed. */
        fun shouldPrefer4BTier(totalRamBytes: Long, has4BModel: Boolean, has4BMmproj: Boolean): Boolean =
            totalRamBytes >= MIN_4B_TOTAL_RAM_BYTES && has4BModel && has4BMmproj

        const val MODEL_FILE_NAME = "qwen35_2b_q4_0.gguf"
        const val MODEL_BYTES = 1_214_873_856L
        const val MODEL_SHA256 = "cd70221bebaee0503e0f6717e174250cd7825aa88438b3aabec9ad55731d9bb1"
        const val MODEL_DOWNLOAD_URL =
            "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_0.gguf"

        const val MMPROJ_FILE_NAME = "qwen35_2b_mmproj_f16.gguf"
        const val MMPROJ_BYTES = 668_227_264L
        const val MMPROJ_SHA256 = "7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7"
        const val MMPROJ_DOWNLOAD_URL =
            "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf"

        const val MMPROJ_Q8_FILE_NAME = "qwen35_2b_mmproj_q8_0.gguf"
        const val MMPROJ_Q8_BYTES = 361_518_784L
        const val MMPROJ_Q8_SHA256 = "3dc9c77a3323342e6a08b85cf715bf8d8d20704fb50723ba2458487703cb9c24"
        const val MMPROJ_Q8_DOWNLOAD_URL =
            "https://github.com/knetto/Lumina_Gallery/releases/download/ai-models-v2/qwen35_2b_mmproj_q8_0.gguf"

        val QWEN_PACK_SPECS: List<AiModelFileSpec> = listOf(
            AiModelFileSpec(
                fileName = MMPROJ_Q8_FILE_NAME,
                displayName = "Qwen3.5-2B Vision Projector (Q8_0)",
                sizeBytes = MMPROJ_Q8_BYTES,
                sha256 = MMPROJ_Q8_SHA256,
                downloadUrl = MMPROJ_Q8_DOWNLOAD_URL
            ),
            AiModelFileSpec(
                fileName = MODEL_FILE_NAME,
                displayName = "Qwen3.5-2B Reasoner (Q4_0)",
                sizeBytes = MODEL_BYTES,
                sha256 = MODEL_SHA256,
                downloadUrl = MODEL_DOWNLOAD_URL
            )
        )

        private val PALETTE = intArrayOf(
            Color.rgb(255, 59, 48),
            Color.rgb(0, 122, 255),
            Color.rgb(52, 199, 89),
            Color.rgb(255, 149, 0),
            Color.rgb(175, 82, 222),
            Color.rgb(0, 199, 190),
            Color.rgb(255, 45, 85),
            Color.rgb(255, 204, 0)
        )
    }
}
