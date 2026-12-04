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

    fun configureSessionOptions(
        opts: OrtSession.SessionOptions,
        intraOpThreads: Int = 2,
        enableXnnpack: Boolean = true
    ) {
        val threads = intraOpThreads.coerceIn(1, 4)
        opts.setIntraOpNumThreads(threads)
        opts.setInterOpNumThreads(1)
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        if (enableXnnpack) {
            runCatching {
                opts.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                xnnpackActive.set(true)
            }.onFailure { err ->
                Log.d(TAG, "XNNPACK unavailable on this host/device, using default CPU EP: ${err.message}")
            }
        }
    }
}
