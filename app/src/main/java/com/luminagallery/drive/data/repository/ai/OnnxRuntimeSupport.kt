package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.util.Log
import java.util.EnumSet
import java.util.concurrent.atomic.AtomicBoolean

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
    private val xnnpackActive = AtomicBoolean(false)
    private val nnapiActive = AtomicBoolean(false)

    val isXnnpackEnabled: Boolean get() = xnnpackActive.get()
    val isNnapiEnabled: Boolean get() = nnapiActive.get()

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
        minimizeMemory: Boolean = false
    ): OrtSession = createSessionInternal(
        intraOpThreads = intraOpThreads,
        enableXnnpack = enableXnnpack,
        enableNnapi = enableNnapi,
        isQuantizedInt8 = isQuantizedInt8,
        hasStaticShape = hasStaticShape,
        minimizeMemory = minimizeMemory
    ) { opts -> env.createSession(modelPath, opts) }

    fun createSessionWithFallback(
        env: OrtEnvironment,
        modelBytes: ByteArray,
        intraOpThreads: Int = optimalInferenceThreads(),
        enableXnnpack: Boolean = false,
        enableNnapi: Boolean = false,
        isQuantizedInt8: Boolean = false,
        hasStaticShape: Boolean = false,
        minimizeMemory: Boolean = false
    ): OrtSession = createSessionInternal(
        intraOpThreads = intraOpThreads,
        enableXnnpack = enableXnnpack,
        enableNnapi = enableNnapi,
        isQuantizedInt8 = isQuantizedInt8,
        hasStaticShape = hasStaticShape,
        minimizeMemory = minimizeMemory
    ) { opts -> env.createSession(modelBytes, opts) }

    private inline fun createSessionInternal(
        intraOpThreads: Int,
        enableXnnpack: Boolean,
        enableNnapi: Boolean,
        isQuantizedInt8: Boolean,
        hasStaticShape: Boolean,
        minimizeMemory: Boolean,
        factory: (OrtSession.SessionOptions) -> OrtSession
    ): OrtSession {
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
