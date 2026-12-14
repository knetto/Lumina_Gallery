package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OrtSession
import android.util.Log
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Centralized ONNX Runtime session configuration for safe, low-RSS Android ARM64 execution.
 *
 * Uses ONNX Runtime's built-in ARM64 MLAS SIMD CPU Execution Provider (`NEON`/`i8mm`/`fp16`)
 * rather than ORT 1.20's XNNPACK EP:
 *  - Eliminates a deterministic native `SIGABRT` (`gsl::narrowing_error` -> `std::terminate()`)
 *    inside `XnnpackExecutionProvider::IsResizeSupported` during `PartitionOnnxFormatModelImpl` on
 *    models with dynamic input shapes + `Resize` FPN upsample ops (`face_detection_scrfd_10g.onnx`,
 *    `face_detection_scrfd_2.5g.onnx`, `depth_anything_v2_vits_int8.onnx`).
 *  - Avoids XNNPACK weight-repacking RAM duplication (~250+ MB RSS saved on 248 MB `glintr100.onnx`
 *    + `mobileclip_s0_vision.onnx` + `scrfd_10g.onnx`) and INT8 Q/DQ XNNPACK crashes.
 */
internal object OnnxRuntimeSupport {

    private const val TAG = "OnnxRuntimeSupport"
    private val xnnpackActive = AtomicBoolean(false)

    val isXnnpackEnabled: Boolean get() = xnnpackActive.get()

    /**
     * Selects safe multi-core thread count (`4` on 4+ core CPUs, bounded `1..2` on dual-core).
     */
    internal fun optimalInferenceThreads(
        availableCores: Int = Runtime.getRuntime().availableProcessors()
    ): Int = if (availableCores >= 4) 4 else availableCores.coerceIn(1, 2)

    /**
     * Central safety switch for ORT 1.20 XNNPACK EP attachment (pure helper for JVM tests).
     * Always returns `false` on ORT 1.20 to prevent native `gsl::narrowing_error` `SIGABRT`
     * crashes during `OrtSession.createSession` and eliminate XNNPACK weight-repack RSS bloat.
     */
    internal fun shouldAttachXnnpack(
        enableXnnpack: Boolean,
        isQuantizedInt8: Boolean
    ): Boolean = false

    /**
     * Configures an ONNX Runtime session for safe, low-RSS Android ARM64 execution:
     *  - Always disables busy thread-spinning (`session.intra_op.allow_spinning = 0`) so concurrent
     *    ONNX sessions and background scanning never contend or trigger native thread deadlocks.
     *  - Uses ORT's native ARM64 MLAS CPU Execution Provider (never attaches ORT 1.20 XNNPACK EP).
     *  - When [minimizeMemory] is true, disables greedy per-session native CPU arenas so 6+ models
     *    can coexist cleanly on 6–12 GB phones without triggering HyperOS/Android `lmkd` kills.
     */
    fun configureSessionOptions(
        opts: OrtSession.SessionOptions,
        intraOpThreads: Int = optimalInferenceThreads(),
        enableXnnpack: Boolean = false,
        isQuantizedInt8: Boolean = false,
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
        if (shouldAttachXnnpack(enableXnnpack = enableXnnpack, isQuantizedInt8 = isQuantizedInt8)) {
            val attached = runCatching {
                opts.setIntraOpNumThreads(1)
                opts.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                xnnpackActive.set(true)
                true
            }.getOrElse { err ->
                Log.d(TAG, "XNNPACK unavailable on this host/device, using default CPU EP: ${err.message}")
                false
            }
            if (!attached) {
                opts.setIntraOpNumThreads(threads)
            }
        } else {
            xnnpackActive.set(false)
            opts.setIntraOpNumThreads(threads)
        }
    }
}
