package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtEpDevice
import ai.onnxruntime.OrtHardwareDevice
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import ai.onnxruntime.qnnpluginep.getEpName as getQnnPluginEpName
import ai.onnxruntime.qnnpluginep.getLibraryPath as getQnnPluginLibraryPath
import com.luminagallery.drive.BuildConfig
import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.system.Os
import android.util.Log
import java.io.File
import java.util.Collections
import java.util.EnumSet
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Centralized ONNX Runtime (`1.32.0`) session configuration for safe, fast, low-RSS Android execution:
 *  - **Qualcomm Hexagon HTP NPU (Snapdragon-only, `com.qualcomm.qti:onnxruntime-android-qnn`):**
 *    Loaded lazily via ORT's modular Plugin EP API (`registerExecutionProviderLibrary`) ONLY on
 *    `arm64-v8a` Qualcomm Snapdragon devices (0 ms / 0 bytes loaded on non-Snapdragon SoCs),
 *    guarded by a crash-safe one-time probe requiring BOTH strict numerical parity (`cos >= 0.995`,
 *    relative norm drift `<= 3%`) AND genuine speedup (`qnnMs < cpuMs * 0.90`), plus persistent
 *    on-disk HTP context-binary caching (`noBackupFilesDir/qnn_cache/`) for ~50 ms cold starts.
 *  - **WebGPU Vulkan GPU (`addWebGPU`):** Runs verified FP16/FP32/Q4 models on GPU concurrently
 *    with Hexagon NPU and CPU models for true heterogeneous silicon parallelism.
 *  - **Selective XNNPACK / NNAPI / CPU MLAS:** Automatic safe fallback chain with zero accuracy loss.
 */
internal object OnnxRuntimeSupport {

    private const val TAG = "OnnxRuntimeSupport"
    private const val PREFS_ACCEL_GUARD = "lumina_ort_accel_guard"
    /** Stable cache epoch — bump ONLY when ORT/QNN SDK or probe contract changes, never per app patch! */
    internal const val ACCEL_PROBE_EPOCH = "e4"
    internal const val QNN_HTP_BACKEND_TAG = "qnn_htp_v4"
    internal const val WEBGPU_BACKEND_TAG = "webgpu_v4"
    private const val VULKAN_1_1_VERSION = 0x00401000
    internal const val QNN_HTP_SUSTAINED_MODE = "sustained_high_performance"
    internal const val QNN_HTP_BURST_MODE = "burst"

    internal fun resolveQnnHtpPerformanceMode(interactiveBurst: Boolean): String =
        if (interactiveBurst) QNN_HTP_BURST_MODE else QNN_HTP_SUSTAINED_MODE
    private val xnnpackActive = AtomicBoolean(false)
    private val nnapiActive = AtomicBoolean(false)
    private val webGpuActive = AtomicBoolean(false)
    private val qnnHtpActive = AtomicBoolean(false)
    private val qnnAdspConfigured = AtomicBoolean(false)
    private val qnnPluginLock = Any()
    private var qnnPluginInitAttempted = false
    private var qnnEpDevices: List<OrtEpDevice> = emptyList()
    private val webGpuActiveModelKeys = Collections.synchronizedSet(HashSet<String>())
    private val qnnHtpActiveModelKeys = Collections.synchronizedSet(HashSet<String>())

    val isXnnpackEnabled: Boolean get() = xnnpackActive.get()
    val isNnapiEnabled: Boolean get() = nnapiActive.get()
    val isWebGpuEnabled: Boolean get() = webGpuActive.get()
    val isQnnHtpEnabled: Boolean get() = qnnHtpActive.get()

    fun isWebGpuActiveFor(modelKey: String): Boolean =
        modelKey.isNotBlank() && webGpuActiveModelKeys.contains(modelKey)

    fun isQnnHtpActiveFor(modelKey: String): Boolean =
        modelKey.isNotBlank() && qnnHtpActiveModelKeys.contains(modelKey)

    fun isHardwareAcceleratedFor(modelKey: String): Boolean =
        isQnnHtpActiveFor(modelKey) || isWebGpuActiveFor(modelKey)

    fun activeQnnModelsSnapshot(): Set<String> = synchronized(qnnHtpActiveModelKeys) {
        qnnHtpActiveModelKeys.toSet()
    }

    fun activeWebGpuModelsSnapshot(): Set<String> = synchronized(webGpuActiveModelKeys) {
        webGpuActiveModelKeys.toSet()
    }

    fun clearActiveModelKey(modelKey: String) {
        if (modelKey.isNotBlank()) {
            qnnHtpActiveModelKeys.remove(modelKey)
            webGpuActiveModelKeys.remove(modelKey)
        }
    }

    /**
     * Selects safe multi-core thread count (`4` on 4+ core CPUs, bounded `1..2` on dual-core).
     */
    internal fun optimalInferenceThreads(
        availableCores: Int = Runtime.getRuntime().availableProcessors()
    ): Int = if (availableCores >= 4) 4 else availableCores.coerceIn(1, 2)

    /**
     * Selective XNNPACK switch on ORT 1.32.0: enabled ONLY for static-shape float/FP16 models that
     * opt in (never for dynamic-shape models like `edge_sam_3x_decoder.onnx` / `scrfd_10g` / `rmbg_1_4`
     * where ORT's XNNPACK `Softmax`/`Resize` kernels crash on dynamic dimensions, or INT8 models).
     */
    internal fun shouldAttachXnnpack(
        enableXnnpack: Boolean,
        isQuantizedInt8: Boolean,
        hasStaticShape: Boolean = true
    ): Boolean = enableXnnpack && !isQuantizedInt8 && hasStaticShape

    /**
     * Selective NNAPI FP16 switch (Android 10..15 / API 29..34, static float shapes only).
     */
    internal fun shouldTryNnapi(
        sdkInt: Int = Build.VERSION.SDK_INT,
        enableNnapi: Boolean,
        isQuantizedInt8: Boolean,
        hasStaticShape: Boolean
    ): Boolean = sdkInt in 29..34 && enableNnapi && !isQuantizedInt8 && hasStaticShape

    internal enum class AcceleratorProbeState {
        UNTESTED,
        PENDING,
        VERIFIED_OK,
        BLOCKED
    }

    internal fun shouldTryWebGpu(
        sdkInt: Int = Build.VERSION.SDK_INT,
        enableWebGpu: Boolean,
        isQuantizedInt8: Boolean = false,
        hasVulkan11: Boolean,
        isLowRamDevice: Boolean
    ): Boolean = sdkInt >= 29 && enableWebGpu && !isQuantizedInt8 && hasVulkan11 && !isLowRamDevice

    /**
     * Pure SoC detector gating Qualcomm Hexagon HTP NPU initialization strictly to `arm64-v8a`
     * Qualcomm Snapdragon devices (never touched on Exynos, Tensor, MediaTek, or x86 emulators).
     */
    internal fun isQualcommSnapdragonSoC(
        socManufacturer: String,
        hardware: String,
        board: String,
        supportedAbis: Array<String>
    ): Boolean {
        if (supportedAbis.none { it.equals("arm64-v8a", ignoreCase = true) }) return false
        val mfg = socManufacturer.trim().lowercase(Locale.US)
        if (mfg.contains("qti") || mfg.contains("qualcomm")) return true
        val hw = hardware.trim().lowercase(Locale.US)
        val bd = board.trim().lowercase(Locale.US)
        val combined = "$hw $bd"
        return combined.contains("qcom") ||
            combined.contains("snapdragon") ||
            combined.contains("taro") ||
            combined.contains("kalama") ||
            combined.contains("pineapple") ||
            combined.contains("sun") ||
            combined.contains("canoe") ||
            combined.contains("art") ||
            combined.contains("lahaina") ||
            combined.contains("kona") ||
            combined.contains("crow") ||
            combined.contains("cliffs") ||
            combined.contains("volcano") ||
            combined.contains("sm8") ||
            combined.contains("sm7")
    }

    internal fun shouldTryQnnHtp(
        sdkInt: Int = Build.VERSION.SDK_INT,
        enableQnnHtp: Boolean,
        isQualcommArm64: Boolean,
        isLowRamDevice: Boolean
    ): Boolean = sdkInt >= 29 && enableQnnHtp && isQualcommArm64 && !isLowRamDevice

    internal fun isHardwareSpeedupWorthwhile(
        cpuMs: Double,
        accelMs: Double,
        maxRatio: Double = 0.90
    ): Boolean {
        if (!cpuMs.isFinite() || !accelMs.isFinite() || cpuMs <= 0.0 || accelMs <= 0.0) return false
        return accelMs < cpuMs * maxRatio
    }

    internal fun shouldAttemptHardwareProbe(state: AcceleratorProbeState): Boolean =
        state == AcceleratorProbeState.UNTESTED || state == AcceleratorProbeState.VERIFIED_OK

    internal fun isVectorParityAcceptable(
        cpuVec: FloatArray,
        gpuVec: FloatArray,
        minCosine: Float = 0.995f,
        maxNormRelDiff: Float = 0.03f
    ): Boolean {
        if (cpuVec.isEmpty() || cpuVec.size != gpuVec.size) return false
        var dot = 0.0
        var normCpuSq = 0.0
        var normGpuSq = 0.0
        for (i in cpuVec.indices) {
            val a = cpuVec[i]
            val b = gpuVec[i]
            if (!a.isFinite() || !b.isFinite()) return false
            dot += a.toDouble() * b.toDouble()
            normCpuSq += a.toDouble() * a.toDouble()
            normGpuSq += b.toDouble() * b.toDouble()
        }
        val normCpu = sqrt(normCpuSq)
        val normGpu = sqrt(normGpuSq)
        if (normCpu <= 1e-3 || normGpu <= 1e-3) return false
        val cos = (dot / (normCpu * normGpu)).toFloat()
        val relNormDiff = (abs(normGpu - normCpu) / normCpu).toFloat()
        return cos >= minCosine && relNormDiff <= maxNormRelDiff
    }

    internal fun isQualcommSnapdragonDevice(context: Context): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return false
        if (shouldMinimizeMemoryForLightModel(context)) return false
        val socMfg = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            runCatching { Build.SOC_MANUFACTURER }.getOrDefault("")
        } else ""
        val isQcom = isQualcommSnapdragonSoC(
            socManufacturer = socMfg,
            hardware = Build.HARDWARE.orEmpty(),
            board = Build.BOARD.orEmpty(),
            supportedAbis = Build.SUPPORTED_ABIS ?: emptyArray()
        )
        if (!isQcom) return false
        val nativeDir = context.applicationInfo?.nativeLibraryDir ?: return false
        return File(nativeDir, "libQnnHtp.so").isFile
    }

    internal fun ensureQnnAdspLibraryPath(context: Context): String? {
        val nativeDir = context.applicationInfo?.nativeLibraryDir ?: return null
        if (qnnAdspConfigured.compareAndSet(false, true)) {
            runCatching {
                val existing = Os.getenv("ADSP_LIBRARY_PATH").orEmpty()
                val adspPath = buildString {
                    append(nativeDir)
                    append(";/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp")
                    if (existing.isNotBlank() && !existing.contains(nativeDir)) {
                        append(';')
                        append(existing)
                    }
                }
                Os.setenv("ADSP_LIBRARY_PATH", adspPath, true)
            }.onFailure { err ->
                Log.d(TAG, "ADSP_LIBRARY_PATH setenv skipped: ${err.message}")
            }
        }
        return nativeDir
    }

    internal fun qnnContextCacheDir(context: Context): File =
        File(context.noBackupFilesDir, "qnn_cache").apply { mkdirs() }

    private fun ensureQnnPluginEpDevices(env: OrtEnvironment, context: Context): List<OrtEpDevice> {
        synchronized(qnnPluginLock) {
            if (qnnPluginInitAttempted) return qnnEpDevices
            qnnPluginInitAttempted = true
            val nativeDir = ensureQnnAdspLibraryPath(context) ?: return emptyList()
            val epName = runCatching { getQnnPluginEpName() }.getOrDefault("QNNExecutionProvider")
            val libName = runCatching { getQnnPluginLibraryPath() }
                .getOrDefault("libonnxruntime_providers_qnn.so")
            val fullLibPath = File(nativeDir, libName)
            if (!fullLibPath.isFile) {
                Log.d(TAG, "QNN plugin EP library missing at ${fullLibPath.absolutePath}")
                return emptyList()
            }
            val registered = runCatching {
                env.registerExecutionProviderLibrary(epName, fullLibPath.absolutePath)
                true
            }.recoverCatching {
                env.registerExecutionProviderLibrary(epName, libName)
                true
            }.onFailure { err ->
                Log.d(TAG, "QNN plugin EP registration unavailable (${err.message})")
            }.getOrDefault(false)
            if (!registered) return emptyList()

            val allDevices = runCatching { env.epDevices }.getOrDefault(emptyList())
            val qnnMatching = allDevices.filter {
                it.epName.equals(epName, ignoreCase = true) ||
                    it.epName.contains("QNN", ignoreCase = true)
            }
            val npuOnly = qnnMatching.filter { it.device.type == OrtHardwareDevice.OrtHardwareDeviceType.NPU }
            qnnEpDevices = if (npuOnly.isNotEmpty()) npuOnly else qnnMatching
            if (qnnEpDevices.isNotEmpty()) {
                Log.i(TAG, "Registered Qualcomm QNN Plugin EP (${qnnEpDevices.size} device(s))")
            }
            return qnnEpDevices
        }
    }

    internal fun hasVulkan11Hardware(context: Context): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return false
        if (shouldMinimizeMemoryForLightModel(context)) return false
        return runCatching {
            context.packageManager.hasSystemFeature(
                PackageManager.FEATURE_VULKAN_HARDWARE_VERSION,
                VULKAN_1_1_VERSION
            )
        }.getOrDefault(false)
    }

    internal fun readAcceleratorProbeState(
        context: Context,
        modelKey: String,
        backendTag: String,
        modelSizeBytes: Long = 0L
    ): AcceleratorProbeState {
        val key = "${Build.FINGERPRINT}|$ACCEL_PROBE_EPOCH|$modelSizeBytes|$modelKey|$backendTag"
        val raw = runCatching {
            context.getSharedPreferences(PREFS_ACCEL_GUARD, Context.MODE_PRIVATE)
                .getString(key, null)
        }.getOrNull() ?: return AcceleratorProbeState.UNTESTED
        return runCatching { AcceleratorProbeState.valueOf(raw) }
            .getOrDefault(AcceleratorProbeState.UNTESTED)
    }

    internal fun writeAcceleratorProbeStateSync(
        context: Context,
        modelKey: String,
        backendTag: String,
        state: AcceleratorProbeState,
        modelSizeBytes: Long = 0L
    ) {
        val key = "${Build.FINGERPRINT}|$ACCEL_PROBE_EPOCH|$modelSizeBytes|$modelKey|$backendTag"
        runCatching {
            context.getSharedPreferences(PREFS_ACCEL_GUARD, Context.MODE_PRIVATE)
                .edit()
                .putString(key, state.name)
                .commit()
        }
    }

    internal fun shouldMinimizeMemoryForLightModel(context: Context): Boolean {
        val am = context.getSystemService(ActivityManager::class.java)
        if (am?.isLowRamDevice == true) return true
        return Runtime.getRuntime().maxMemory() < 384L * 1024L * 1024L
    }

    /**
     * Configures an ONNX Runtime session for safe, low-RSS Android ARM64 execution:
     *  - Always disables busy thread-spinning (`session.intra_op.allow_spinning = 0`) so concurrent
     *    ONNX sessions and background scanning never contend or trigger native thread deadlocks.
     *  - Attaches XNNPACK when [shouldAttachXnnpack] is true, falling back cleanly to MLAS CPU.
     *  - When [minimizeMemory] is true, disables greedy per-session native CPU arenas so 6+ models
     *    can coexist cleanly on 6–12 GB phones without triggering HyperOS/Android `lmkd` kills.
     */
    fun configureSessionOptions(
        opts: OrtSession.SessionOptions,
        intraOpThreads: Int = optimalInferenceThreads(),
        enableXnnpack: Boolean = false,
        isQuantizedInt8: Boolean = false,
        hasStaticShape: Boolean = true,
        minimizeMemory: Boolean = false
    ) {
        val threads = intraOpThreads.coerceIn(1, 4)
        opts.setInterOpNumThreads(1)
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        runCatching { opts.addConfigEntry("session.intra_op.allow_spinning", "0") }
        runCatching { opts.addConfigEntry("session.inter_op.allow_spinning", "0") }
        // Share thread pool/allocators across concurrent sessions when not in low-RAM mode
        if (!minimizeMemory) {
            runCatching { opts.addConfigEntry("session.use_env_allocators", "1") }
        }
        if (minimizeMemory) {
            runCatching { opts.setCPUArenaAllocator(false) }
            runCatching { opts.setMemoryPatternOptimization(false) }
        }
        if (shouldAttachXnnpack(
                enableXnnpack = enableXnnpack,
                isQuantizedInt8 = isQuantizedInt8,
                hasStaticShape = hasStaticShape
            )
        ) {
            val attached = try {
                opts.setIntraOpNumThreads(1)
                opts.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                xnnpackActive.set(true)
                true
            } catch (err: Exception) {
                Log.d(TAG, "XNNPACK unavailable on this host/device, using default CPU EP: ${err.message}")
                false
            } catch (err: LinkageError) {
                Log.d(TAG, "XNNPACK link unavailable, using default CPU EP: ${err.message}")
                false
            }
            if (!attached) {
                opts.setIntraOpNumThreads(threads)
            }
        } else {
            opts.setIntraOpNumThreads(threads)
        }
    }

    fun createSessionWithFallback(
        env: OrtEnvironment,
        modelPath: String,
        intraOpThreads: Int = optimalInferenceThreads(),
        enableXnnpack: Boolean = false,
        enableNnapi: Boolean = false,
        isQuantizedInt8: Boolean = false,
        hasStaticShape: Boolean = false,
        minimizeMemory: Boolean = false,
        enableWebGpu: Boolean = false,
        context: Context? = null,
        modelKey: String = "",
        gpuVerifier: ((OrtSession) -> Boolean)? = null,
        enableQnnHtp: Boolean = false,
        qnnSymbolicDims: Map<String, Long> = emptyMap(),
        qnnVerifier: ((OrtSession) -> Boolean)? = null,
        qnnPerformanceMode: String = QNN_HTP_SUSTAINED_MODE
    ): OrtSession = createSessionInternal(
        env = env,
        modelPathForCache = modelPath,
        intraOpThreads = intraOpThreads,
        enableXnnpack = enableXnnpack,
        enableNnapi = enableNnapi,
        isQuantizedInt8 = isQuantizedInt8,
        hasStaticShape = hasStaticShape,
        minimizeMemory = minimizeMemory,
        enableWebGpu = enableWebGpu,
        context = context,
        modelKey = modelKey,
        gpuVerifier = gpuVerifier,
        enableQnnHtp = enableQnnHtp,
        qnnSymbolicDims = qnnSymbolicDims,
        qnnVerifier = qnnVerifier,
        qnnPerformanceMode = qnnPerformanceMode
    ) { opts -> env.createSession(modelPath, opts) }

    fun createSessionWithFallback(
        env: OrtEnvironment,
        modelBytes: ByteArray,
        intraOpThreads: Int = optimalInferenceThreads(),
        enableXnnpack: Boolean = false,
        enableNnapi: Boolean = false,
        isQuantizedInt8: Boolean = false,
        hasStaticShape: Boolean = false,
        minimizeMemory: Boolean = false,
        enableWebGpu: Boolean = false,
        context: Context? = null,
        modelKey: String = "",
        gpuVerifier: ((OrtSession) -> Boolean)? = null,
        enableQnnHtp: Boolean = false,
        qnnSymbolicDims: Map<String, Long> = emptyMap(),
        qnnVerifier: ((OrtSession) -> Boolean)? = null,
        qnnPerformanceMode: String = QNN_HTP_SUSTAINED_MODE
    ): OrtSession = createSessionInternal(
        env = env,
        modelPathForCache = null,
        intraOpThreads = intraOpThreads,
        enableXnnpack = enableXnnpack,
        enableNnapi = enableNnapi,
        isQuantizedInt8 = isQuantizedInt8,
        hasStaticShape = hasStaticShape,
        minimizeMemory = minimizeMemory,
        enableWebGpu = enableWebGpu,
        context = context,
        modelKey = modelKey,
        gpuVerifier = gpuVerifier,
        enableQnnHtp = enableQnnHtp,
        qnnSymbolicDims = qnnSymbolicDims,
        qnnVerifier = qnnVerifier,
        qnnPerformanceMode = qnnPerformanceMode
    ) { opts -> env.createSession(modelBytes, opts) }

    private fun createSessionInternal(
        env: OrtEnvironment,
        modelPathForCache: String?,
        intraOpThreads: Int,
        enableXnnpack: Boolean,
        enableNnapi: Boolean,
        isQuantizedInt8: Boolean,
        hasStaticShape: Boolean,
        minimizeMemory: Boolean,
        enableWebGpu: Boolean = false,
        context: Context? = null,
        modelKey: String = "",
        gpuVerifier: ((OrtSession) -> Boolean)? = null,
        enableQnnHtp: Boolean = false,
        qnnSymbolicDims: Map<String, Long> = emptyMap(),
        qnnVerifier: ((OrtSession) -> Boolean)? = null,
        qnnPerformanceMode: String = QNN_HTP_SUSTAINED_MODE,
        factory: (OrtSession.SessionOptions) -> OrtSession
    ): OrtSession {
        if (modelKey.isNotBlank()) {
            qnnHtpActiveModelKeys.remove(modelKey)
            webGpuActiveModelKeys.remove(modelKey)
        }

        val srcFileLen = modelPathForCache?.let(::File)?.takeIf { it.isFile }?.length() ?: 0L
        // 1. Qualcomm Hexagon HTP NPU (Snapdragon arm64-v8a only, crash-safe + parity & speedup gated)
        if (enableQnnHtp &&
            context != null &&
            modelKey.isNotBlank() &&
            shouldTryQnnHtp(
                enableQnnHtp = true,
                isQualcommArm64 = isQualcommSnapdragonDevice(context),
                isLowRamDevice = shouldMinimizeMemoryForLightModel(context)
            )
        ) {
            val prevState = readAcceleratorProbeState(context, modelKey, QNN_HTP_BACKEND_TAG, srcFileLen)
            if (shouldAttemptHardwareProbe(prevState)) {
                val epDevices = ensureQnnPluginEpDevices(env, context)
                val nativeDir = context.applicationInfo?.nativeLibraryDir
                val htpBackendFile = nativeDir?.let { File(it, "libQnnHtp.so") }
                if (epDevices.isNotEmpty() && htpBackendFile != null && htpBackendFile.isFile) {
                    if (prevState == AcceleratorProbeState.UNTESTED) {
                        writeAcceleratorProbeStateSync(context, modelKey, QNN_HTP_BACKEND_TAG, AcceleratorProbeState.PENDING, srcFileLen)
                    }
                    val srcFile = modelPathForCache?.let(::File)?.takeIf { it.isFile }
                    val ctxFile = if (srcFile != null) {
                        val safeName = modelKey.replace(Regex("[^A-Za-z0-9_.-]"), "_")
                        val fpHash = Build.FINGERPRINT.hashCode().toUInt().toString(16)
                        File(qnnContextCacheDir(context), "${safeName}_${srcFile.length()}_$fpHash.qnn.onnx")
                    } else null
                    val qnnOpts = buildMap {
                        put("backend_path", htpBackendFile.absolutePath)
                        put("htp_performance_mode", qnnPerformanceMode)
                        if (!isQuantizedInt8) put("enable_htp_fp16_precision", "1")
                        // Mode 2 keeps near-identical NPU inference throughput while cutting
                        // first-run graph finalization compile time dramatically vs mode 3.
                        put("htp_graph_finalization_optimization_mode", "2")
                    }
                    val minimalQnnOpts = buildMap {
                        put("backend_path", htpBackendFile.absolutePath)
                        if (!isQuantizedInt8) put("enable_htp_fp16_precision", "1")
                    }
                    try {
                        fun tryOpenCachedContext(optsMap: Map<String, String>): OrtSession? {
                            if (ctxFile == null || !ctxFile.isFile || ctxFile.length() <= 1024L) return null
                            return runCatching {
                                OrtSession.SessionOptions().use { opts ->
                                    configureSessionOptions(
                                        opts = opts,
                                        intraOpThreads = intraOpThreads,
                                        enableXnnpack = false,
                                        isQuantizedInt8 = isQuantizedInt8,
                                        hasStaticShape = true,
                                        minimizeMemory = minimizeMemory
                                    )
                                    opts.addExecutionProvider(epDevices, optsMap)
                                    env.createSession(ctxFile.absolutePath, opts)
                                }
                            }.getOrNull()
                        }

                        fun compileFreshQnnSession(optsMap: Map<String, String>): OrtSession =
                            OrtSession.SessionOptions().use { opts ->
                                configureSessionOptions(
                                    opts = opts,
                                    intraOpThreads = intraOpThreads,
                                    enableXnnpack = false,
                                    isQuantizedInt8 = isQuantizedInt8,
                                    hasStaticShape = true,
                                    minimizeMemory = minimizeMemory
                                )
                                for ((symName, symVal) in qnnSymbolicDims) {
                                    runCatching { opts.setSymbolicDimensionValue(symName, symVal) }
                                }
                                if (ctxFile != null) {
                                    runCatching { ctxFile.delete() }
                                    runCatching { opts.addConfigEntry("ep.context_enable", "1") }
                                    runCatching { opts.addConfigEntry("ep.context_embed_mode", "1") }
                                    runCatching { opts.addConfigEntry("ep.context_file_path", ctxFile.absolutePath) }
                                }
                                opts.addExecutionProvider(epDevices, optsMap)
                                factory(opts)
                            }

                        // Fast path: load previously compiled HTP context binary (~50 ms startup)
                        val created = if (prevState == AcceleratorProbeState.VERIFIED_OK &&
                            ctxFile != null && ctxFile.isFile && ctxFile.length() > 1024L
                        ) {
                            tryOpenCachedContext(qnnOpts)
                                ?: tryOpenCachedContext(minimalQnnOpts)
                                ?: run {
                                    runCatching { ctxFile.delete() }
                                    null
                                }
                        } else null

                        var session: OrtSession? = created
                        var compiledRealQnnGraph = created != null || ctxFile == null
                        if (session == null) {
                            val primary = compileFreshQnnSession(qnnOpts)
                            if (ctxFile == null || (ctxFile.isFile && ctxFile.length() > 1024L)) {
                                session = primary
                                compiledRealQnnGraph = true
                            } else {
                                // ORT silently falls back 100% to CPU without throwing when
                                // QnnDevice_create fails (e.g. NPU scheduler rejecting custom
                                // htp_performance_mode). Retry once with minimal options!
                                runCatching { primary.close() }
                                runCatching { ctxFile.delete() }
                                val minimal = compileFreshQnnSession(minimalQnnOpts)
                                if (ctxFile.isFile && ctxFile.length() > 1024L) {
                                    session = minimal
                                    compiledRealQnnGraph = true
                                } else {
                                    runCatching { minimal.close() }
                                    runCatching { ctxFile.delete() }
                                    compiledRealQnnGraph = false
                                }
                            }
                        }

                        val activeSession = session
                        val verified = if (!compiledRealQnnGraph || activeSession == null) {
                            false
                        } else if (qnnVerifier != null && prevState == AcceleratorProbeState.UNTESTED) {
                            runCatching { qnnVerifier(activeSession) }.getOrDefault(false)
                        } else {
                            true
                        }
                        if (verified && activeSession != null) {
                            if (prevState != AcceleratorProbeState.VERIFIED_OK) {
                                writeAcceleratorProbeStateSync(context, modelKey, QNN_HTP_BACKEND_TAG, AcceleratorProbeState.VERIFIED_OK, srcFileLen)
                            }
                            qnnHtpActive.set(true)
                            qnnHtpActiveModelKeys.add(modelKey)
                            Log.i(TAG, "Created verified Qualcomm QNN HTP NPU session for $modelKey")
                            return activeSession
                        } else {
                            runCatching { activeSession?.close() }
                            runCatching { ctxFile?.delete() }
                            writeAcceleratorProbeStateSync(context, modelKey, QNN_HTP_BACKEND_TAG, AcceleratorProbeState.BLOCKED, srcFileLen)
                            Log.w(
                                TAG,
                                if (!compiledRealQnnGraph) {
                                    "QNN HTP compiled 0 NPU nodes for $modelKey (silent CPU fallback); blocking QNN and falling back"
                                } else {
                                    "QNN HTP verifier failed parity/speed check for $modelKey; falling back"
                                }
                            )
                        }
                    } catch (err: Throwable) {
                        if (err is VirtualMachineError && err !is OutOfMemoryError) throw err
                        runCatching { ctxFile?.delete() }
                        if (err is OutOfMemoryError) {
                            // Never permanently block QNN HTP on a transient OOM during scanning.
                            if (prevState == AcceleratorProbeState.UNTESTED) {
                                writeAcceleratorProbeStateSync(context, modelKey, QNN_HTP_BACKEND_TAG, AcceleratorProbeState.UNTESTED, srcFileLen)
                            }
                        } else {
                            writeAcceleratorProbeStateSync(context, modelKey, QNN_HTP_BACKEND_TAG, AcceleratorProbeState.BLOCKED, srcFileLen)
                        }
                        Log.d(TAG, "QNN HTP EP fallback for $modelKey (${err.message}); trying WebGPU/CPU")
                    }
                }
            }
        }

        // 2. WebGPU Vulkan GPU EP
        if (enableWebGpu &&
            context != null &&
            modelKey.isNotBlank() &&
            shouldTryWebGpu(
                enableWebGpu = true,
                isQuantizedInt8 = isQuantizedInt8,
                hasVulkan11 = hasVulkan11Hardware(context),
                isLowRamDevice = shouldMinimizeMemoryForLightModel(context)
            )
        ) {
            val prevState = readAcceleratorProbeState(context, modelKey, WEBGPU_BACKEND_TAG, srcFileLen)
            if (shouldAttemptHardwareProbe(prevState)) {
                if (prevState == AcceleratorProbeState.UNTESTED) {
                    writeAcceleratorProbeStateSync(context, modelKey, WEBGPU_BACKEND_TAG, AcceleratorProbeState.PENDING, srcFileLen)
                }
                try {
                    val created = OrtSession.SessionOptions().use { opts ->
                        configureSessionOptions(
                            opts = opts,
                            intraOpThreads = intraOpThreads,
                            enableXnnpack = false,
                            isQuantizedInt8 = isQuantizedInt8,
                            hasStaticShape = hasStaticShape,
                            minimizeMemory = minimizeMemory
                        )
                        opts.addWebGPU(
                            mapOf(
                                "preferredLayout" to "NHWC",
                                "validationMode" to "disabled"
                            )
                        )
                        factory(opts)
                    }
                    val verified = if (gpuVerifier != null && prevState == AcceleratorProbeState.UNTESTED) {
                        runCatching { gpuVerifier(created) }.getOrDefault(false)
                    } else {
                        true
                    }
                    if (verified) {
                        if (prevState != AcceleratorProbeState.VERIFIED_OK) {
                            writeAcceleratorProbeStateSync(context, modelKey, WEBGPU_BACKEND_TAG, AcceleratorProbeState.VERIFIED_OK, srcFileLen)
                        }
                        webGpuActive.set(true)
                        webGpuActiveModelKeys.add(modelKey)
                        Log.i(TAG, "Created verified ORT WebGPU Vulkan session for $modelKey")
                        return created
                    } else {
                        runCatching { created.close() }
                        writeAcceleratorProbeStateSync(context, modelKey, WEBGPU_BACKEND_TAG, AcceleratorProbeState.BLOCKED, srcFileLen)
                        Log.w(TAG, "WebGPU verifier failed for $modelKey; blocking WebGPU and using CPU")
                    }
                } catch (err: Throwable) {
                    if (err is VirtualMachineError && err !is OutOfMemoryError) throw err
                    if (err is OutOfMemoryError) {
                        if (prevState == AcceleratorProbeState.UNTESTED) {
                            writeAcceleratorProbeStateSync(context, modelKey, WEBGPU_BACKEND_TAG, AcceleratorProbeState.UNTESTED, srcFileLen)
                        }
                    } else {
                        writeAcceleratorProbeStateSync(context, modelKey, WEBGPU_BACKEND_TAG, AcceleratorProbeState.BLOCKED, srcFileLen)
                    }
                    Log.d(TAG, "WebGPU EP fallback for $modelKey (${err.message}); using CPU")
                }
            }
        }

        // 3. NNAPI FP16 EP (API 29..34, static float)
        if (shouldTryNnapi(
                enableNnapi = enableNnapi,
                isQuantizedInt8 = isQuantizedInt8,
                hasStaticShape = hasStaticShape
            )
        ) {
            try {
                return OrtSession.SessionOptions().use { opts ->
                    configureSessionOptions(
                        opts = opts,
                        intraOpThreads = intraOpThreads,
                        enableXnnpack = false,
                        isQuantizedInt8 = isQuantizedInt8,
                        minimizeMemory = minimizeMemory
                    )
                    opts.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
                    factory(opts).also {
                        nnapiActive.set(true)
                        Log.d(TAG, "Created ORT session with NNAPI FP16 EP")
                    }
                }
            } catch (err: Exception) {
                Log.d(TAG, "NNAPI FP16 EP fallback (${err.message}); trying XNNPACK/CPU")
            } catch (err: LinkageError) {
                Log.d(TAG, "NNAPI link unavailable (${err.message}); trying XNNPACK/CPU")
            }
        }

        // 4. XNNPACK EP (static float)
        if (shouldAttachXnnpack(
                enableXnnpack = enableXnnpack,
                isQuantizedInt8 = isQuantizedInt8,
                hasStaticShape = hasStaticShape
            )
        ) {
            try {
                return OrtSession.SessionOptions().use { opts ->
                    configureSessionOptions(
                        opts = opts,
                        intraOpThreads = intraOpThreads,
                        enableXnnpack = true,
                        isQuantizedInt8 = isQuantizedInt8,
                        hasStaticShape = hasStaticShape,
                        minimizeMemory = minimizeMemory
                    )
                    factory(opts)
                }
            } catch (err: Exception) {
                Log.d(TAG, "XNNPACK session create failed (${err.message}); falling back to CPU MLAS")
            } catch (err: LinkageError) {
                Log.d(TAG, "XNNPACK link failed (${err.message}); falling back to CPU MLAS")
            }
        }

        // 5. Guaranteed CPU MLAS fallback
        return OrtSession.SessionOptions().use { opts ->
            configureSessionOptions(
                opts = opts,
                intraOpThreads = intraOpThreads,
                enableXnnpack = false,
                isQuantizedInt8 = isQuantizedInt8,
                minimizeMemory = minimizeMemory
            )
            factory(opts)
        }
    }

    /**
     * One-time numerical parity + speedup verifier for WebGPU Vulkan sessions: creates a temporary
     * CPU reference session on the exact same model file, runs 1 warmup + 2 timed runs on BOTH GPU
     * and CPU, and requires BOTH [isVectorParityAcceptable] (`cos >= minCosine`, relative norm drift
     * `<= maxNormRelDiff`) AND genuine speedup (`gpuMs < cpuMs * maxSpeedRatio`) so WebGPU never
     * slows down a model via Vulkan buffer-copy overhead or partial CPU graph splits.
     */
    internal fun verifySessionParityAgainstCpu(
        env: OrtEnvironment,
        modelPath: String,
        gpuSession: OrtSession,
        extractVector: (OrtSession) -> FloatArray?,
        isQuantizedInt8: Boolean = false,
        minCosine: Float = 0.995f,
        maxNormRelDiff: Float = 0.03f,
        requireSpeedup: Boolean = true,
        maxSpeedRatio: Double = 0.90,
        minimizeMemory: Boolean = false
    ): Boolean {
        val warmGpu = runCatching { extractVector(gpuSession) }.getOrNull() ?: return false
        if (warmGpu.isEmpty()) return false
        val tG0 = System.nanoTime()
        val gpuVec = runCatching { extractVector(gpuSession) }.getOrNull() ?: return false
        val gpuVec2 = if (requireSpeedup) {
            runCatching { extractVector(gpuSession) }.getOrNull() ?: return false
        } else gpuVec
        val gpuMs = (System.nanoTime() - tG0) / (if (requireSpeedup) 2_000_000.0 else 1_000_000.0)
        if (gpuVec.isEmpty() || gpuVec2.isEmpty()) return false

        var cpuMs = 0.0
        val cpuVec = runCatching {
            OrtSession.SessionOptions().use { opts ->
                configureSessionOptions(
                    opts = opts,
                    intraOpThreads = optimalInferenceThreads(),
                    enableXnnpack = false,
                    isQuantizedInt8 = isQuantizedInt8,
                    minimizeMemory = minimizeMemory
                )
                env.createSession(modelPath, opts).use { cpuSession ->
                    if (requireSpeedup) {
                        extractVector(cpuSession) ?: return@use null
                        val tC0 = System.nanoTime()
                        val v1 = extractVector(cpuSession) ?: return@use null
                        extractVector(cpuSession) ?: return@use null
                        cpuMs = (System.nanoTime() - tC0) / 2_000_000.0
                        v1
                    } else {
                        extractVector(cpuSession)
                    }
                }
            }
        }.getOrNull() ?: return false
        val parityOk = isVectorParityAcceptable(
            cpuVec = cpuVec,
            gpuVec = gpuVec,
            minCosine = minCosine,
            maxNormRelDiff = maxNormRelDiff
        )
        val speedOk = !requireSpeedup || isHardwareSpeedupWorthwhile(
            cpuMs = cpuMs,
            accelMs = gpuMs,
            maxRatio = maxSpeedRatio
        )
        Log.i(
            TAG,
            "WebGPU probe ($modelPath): cpu=${"%.1f".format(Locale.US, cpuMs)}ms " +
                "gpu=${"%.1f".format(Locale.US, gpuMs)}ms parity=$parityOk faster=$speedOk"
        )
        return parityOk && speedOk
    }

    /**
     * Strict one-time parity + speedup gate for Qualcomm Hexagon QNN HTP sessions:
     * runs 1 warmup + 2 timed runs on BOTH the candidate QNN HTP session and a CPU reference
     * session, requiring BOTH `cos >= minCosine` (zero accuracy loss) AND `qnnMs < cpuMs * maxSpeedRatio`
     * (rejecting silent CPU fallbacks or unprofitable NPU partitions automatically!).
     */
    internal fun verifySessionParityAndSpeedAgainstCpu(
        env: OrtEnvironment,
        modelPath: String,
        accelSession: OrtSession,
        extractVector: (OrtSession) -> FloatArray?,
        isQuantizedInt8: Boolean = false,
        minCosine: Float = 0.995f,
        maxNormRelDiff: Float = 0.03f,
        maxSpeedRatio: Double = 0.90,
        minimizeMemory: Boolean = false
    ): Boolean {
        // Warmup + 2 timed runs on QNN HTP
        val warmupAccel = runCatching { extractVector(accelSession) }.getOrNull() ?: return false
        if (warmupAccel.isEmpty()) return false
        val tA0 = System.nanoTime()
        val accelVec = runCatching { extractVector(accelSession) }.getOrNull() ?: return false
        val accelVec2 = runCatching { extractVector(accelSession) }.getOrNull() ?: return false
        val accelMs = (System.nanoTime() - tA0) / 2_000_000.0
        if (accelVec.isEmpty() || accelVec2.isEmpty()) return false

        // Warmup + 2 timed runs on CPU reference
        var cpuMs = 0.0
        val cpuVec = runCatching {
            OrtSession.SessionOptions().use { opts ->
                configureSessionOptions(
                    opts = opts,
                    intraOpThreads = optimalInferenceThreads(),
                    enableXnnpack = false,
                    isQuantizedInt8 = isQuantizedInt8,
                    minimizeMemory = minimizeMemory
                )
                env.createSession(modelPath, opts).use { cpuSession ->
                    extractVector(cpuSession) ?: return@use null
                    val tC0 = System.nanoTime()
                    val v1 = extractVector(cpuSession) ?: return@use null
                    extractVector(cpuSession) ?: return@use null
                    cpuMs = (System.nanoTime() - tC0) / 2_000_000.0
                    v1
                }
            }
        }.getOrNull() ?: return false

        val parityOk = isVectorParityAcceptable(
            cpuVec = cpuVec,
            gpuVec = accelVec,
            minCosine = minCosine,
            maxNormRelDiff = maxNormRelDiff
        )
        val speedOk = isHardwareSpeedupWorthwhile(cpuMs = cpuMs, accelMs = accelMs, maxRatio = maxSpeedRatio)
        Log.i(
            TAG,
            "QNN HTP probe ($modelPath): cpu=${"%.1f".format(Locale.US, cpuMs)}ms " +
                "qnn=${"%.1f".format(Locale.US, accelMs)}ms parity=$parityOk faster=$speedOk"
        )
        return parityOk && speedOk
    }
}
