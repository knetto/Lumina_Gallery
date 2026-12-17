package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.util.Log
import java.util.Collections
import java.util.EnumSet
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Centralized ONNX Runtime (`1.32.0`) session configuration for safe, fast, low-RSS Android execution:
 *  - Selective XNNPACK EP (`enableXnnpack && !isQuantizedInt8 && hasStaticShape`): enabled ONLY for
 *    static-shape float/FP16 models that explicitly opt in (e.g. `edge_sam_3x_encoder.onnx`),
 *    while kept disabled on dynamic-shape models (`edge_sam_3x_decoder.onnx` opset-11 dynamic
 *    `Softmax` triggers a deterministic native `SIGSEGV` in `xnn_f32_rmax_ukernel__neon` because
 *    ORT's `xnnpack::Softmax` caches `channels_ = -1` at session creation; dynamic `Resize` graphs
 *    like `face_detection_scrfd_10g.onnx` / `rmbg_1_4_uint8.onnx` crash in `IsResizeSupported`)
 *    and QDQ/INT8 models where ORT's ARM64 MLAS `i8mm`/`dotprod` kernels run fastest without extra RSS.
 *  - Selective NNAPI FP16 EP (`Build.VERSION_CODES.Q..VANILLA_ICE_CREAM`, static float shapes only)
 *    with automatic fallback to XNNPACK -> CPU MLAS if initialization fails.
 */
internal object OnnxRuntimeSupport {

    private const val TAG = "OnnxRuntimeSupport"
    private const val PREFS_ACCEL_GUARD = "lumina_ort_accel_guard"
    private const val VULKAN_1_1_VERSION = 0x00401000
    private val xnnpackActive = AtomicBoolean(false)
    private val nnapiActive = AtomicBoolean(false)
    private val webGpuActive = AtomicBoolean(false)
    private val webGpuActiveModelKeys = Collections.synchronizedSet(HashSet<String>())

    val isXnnpackEnabled: Boolean get() = xnnpackActive.get()
    val isNnapiEnabled: Boolean get() = nnapiActive.get()
    val isWebGpuEnabled: Boolean get() = webGpuActive.get()
    fun isWebGpuActiveFor(modelKey: String): Boolean =
        modelKey.isNotBlank() && webGpuActiveModelKeys.contains(modelKey)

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

    private fun webGpuProbePrefKey(modelKey: String): String =
        "${Build.FINGERPRINT}|$modelKey|webgpu"

    private fun readWebGpuProbeState(context: Context, modelKey: String): AcceleratorProbeState {
        val raw = runCatching {
            context.getSharedPreferences(PREFS_ACCEL_GUARD, Context.MODE_PRIVATE)
                .getString(webGpuProbePrefKey(modelKey), null)
        }.getOrNull() ?: return AcceleratorProbeState.UNTESTED
        return runCatching { AcceleratorProbeState.valueOf(raw) }
            .getOrDefault(AcceleratorProbeState.UNTESTED)
    }

    private fun writeWebGpuProbeStateSync(
        context: Context,
        modelKey: String,
        state: AcceleratorProbeState
    ) {
        runCatching {
            context.getSharedPreferences(PREFS_ACCEL_GUARD, Context.MODE_PRIVATE)
                .edit()
                .putString(webGpuProbePrefKey(modelKey), state.name)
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
        gpuVerifier: ((OrtSession) -> Boolean)? = null
    ): OrtSession = createSessionInternal(
        intraOpThreads = intraOpThreads,
        enableXnnpack = enableXnnpack,
        enableNnapi = enableNnapi,
        isQuantizedInt8 = isQuantizedInt8,
        hasStaticShape = hasStaticShape,
        minimizeMemory = minimizeMemory,
        enableWebGpu = enableWebGpu,
        context = context,
        modelKey = modelKey,
        gpuVerifier = gpuVerifier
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
        gpuVerifier: ((OrtSession) -> Boolean)? = null
    ): OrtSession = createSessionInternal(
        intraOpThreads = intraOpThreads,
        enableXnnpack = enableXnnpack,
        enableNnapi = enableNnapi,
        isQuantizedInt8 = isQuantizedInt8,
        hasStaticShape = hasStaticShape,
        minimizeMemory = minimizeMemory,
        enableWebGpu = enableWebGpu,
        context = context,
        modelKey = modelKey,
        gpuVerifier = gpuVerifier
    ) { opts -> env.createSession(modelBytes, opts) }

    private inline fun createSessionInternal(
        intraOpThreads: Int,
        enableXnnpack: Boolean,
        enableNnapi: Boolean,
        isQuantizedInt8: Boolean,
        hasStaticShape: Boolean,
        minimizeMemory: Boolean,
        enableWebGpu: Boolean = false,
        context: Context? = null,
        modelKey: String = "",
        noinline gpuVerifier: ((OrtSession) -> Boolean)? = null,
        factory: (OrtSession.SessionOptions) -> OrtSession
    ): OrtSession {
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
            val prevState = readWebGpuProbeState(context, modelKey)
            if (shouldAttemptHardwareProbe(prevState)) {
                if (prevState == AcceleratorProbeState.UNTESTED) {
                    writeWebGpuProbeStateSync(context, modelKey, AcceleratorProbeState.PENDING)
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
                            writeWebGpuProbeStateSync(context, modelKey, AcceleratorProbeState.VERIFIED_OK)
                        }
                        webGpuActive.set(true)
                        webGpuActiveModelKeys.add(modelKey)
                        Log.i(TAG, "Created verified ORT WebGPU Vulkan session for $modelKey")
                        return created
                    } else {
                        runCatching { created.close() }
                        writeWebGpuProbeStateSync(context, modelKey, AcceleratorProbeState.BLOCKED)
                        Log.w(TAG, "WebGPU verifier failed for $modelKey; blocking WebGPU and using CPU")
                    }
                } catch (err: Throwable) {
                    if (err is VirtualMachineError && err !is OutOfMemoryError) throw err
                    writeWebGpuProbeStateSync(context, modelKey, AcceleratorProbeState.BLOCKED)
                    Log.d(TAG, "WebGPU EP fallback for $modelKey (${err.message}); using CPU")
                }
            }
        }
        if (modelKey.isNotBlank()) {
            webGpuActiveModelKeys.remove(modelKey)
        }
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
}
