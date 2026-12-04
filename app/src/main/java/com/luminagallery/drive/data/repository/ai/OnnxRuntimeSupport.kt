package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OrtSession
import android.util.Log
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Centralized ONNX Runtime session configuration with safe ARM64 XNNPACK SIMD acceleration.
 *
 * Enabling XNNPACK accelerates Conv/MatMul/Depthwise ops across SCRFD-10G, ArcFace ResNet-50,
 * DINOv2-Small, U2-Net-P, MobileCLIP-S0, and YuNet on modern ARM64 phones (faster scanning,
 * lower heat & battery draw), while falling back transparently to standard CPU execution on
 * devices or JVM test hosts where XNNPACK is unavailable.
 */
internal object OnnxRuntimeSupport {

    private const val TAG = "OnnxRuntimeSupport"
    private val xnnpackActive = AtomicBoolean(false)

    val isXnnpackEnabled: Boolean get() = xnnpackActive.get()

    /**
     * Configures an ONNX Runtime session for safe, low-RSS Android ARM64 execution:
     *  - Always disables busy thread-spinning (`session.intra_op.allow_spinning = 0`) so concurrent
     *    ONNX sessions and background scanning never contend or trigger native thread deadlocks.
     *  - For FP32 models with [enableXnnpack], follows official ONNX Runtime XNNPACK guidelines:
     *    restricts ORT's main intra-op pool to 1 thread and delegates parallelism to XNNPACK.
     *  - For INT8 quantized models ([isQuantizedInt8] = true), deliberately skips XNNPACK and uses
     *    ORT's built-in ARM64 MLAS CPU kernels to avoid ORT 1.20 XNNPACK Q/DQ crashes & weight bloat.
     *  - When [minimizeMemory] is true, disables greedy per-session native CPU arenas so 6+ models
     *    can coexist cleanly on 6–12 GB phones without triggering HyperOS/Android `lmkd` kills.
     */
    fun configureSessionOptions(
        opts: OrtSession.SessionOptions,
        intraOpThreads: Int = 2,
        enableXnnpack: Boolean = true,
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
        val shouldUseXnnpack = enableXnnpack && !isQuantizedInt8
        if (shouldUseXnnpack) {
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
            opts.setIntraOpNumThreads(threads)
        }
    }
}
