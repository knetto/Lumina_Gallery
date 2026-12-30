package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.os.Build
import android.util.Log
import com.qualcomm.qti.QnnDelegate
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.util.Collections
import java.util.Locale

/**
 * Crash-safe Qualcomm Hexagon HTP NPU delegate manager for LiteRT 1.4.1 static-INT8 vision models
 * (`yolo11m-seg-int8.tflite` and `efficientnet_lite2.tflite`).
 *
 * Strictly gated to `arm64-v8a` Qualcomm Snapdragon devices with `HTP_RUNTIME_QUANTIZED` support
 * and verified on first launch against an XNNPACK CPU reference interpreter requiring BOTH strict
 * numerical parity (`cos >= 0.995`, norm drift `<= 3%`) AND genuine speedup (`qnnMs < cpuMs * 0.90`).
 * Caches compiled HTP context binaries permanently in `noBackupFilesDir/qnn_cache/`.
 */
internal object QnnLiteRtSupport {

    private const val TAG = "QnnLiteRtSupport"
    private const val BACKEND_TAG = "qnn_litert_htp_v2"
    private val activeModelKeys = Collections.synchronizedSet(HashSet<String>())

    val isAnyQnnActive: Boolean get() = activeModelKeys.isNotEmpty()

    fun activeModelKeysSnapshot(): Set<String> = synchronized(activeModelKeys) {
        activeModelKeys.toSet()
    }

    fun isQnnActiveFor(modelKey: String): Boolean =
        modelKey.isNotBlank() && activeModelKeys.contains(modelKey)

    data class VerifiedInterpreter(
        val interpreter: Interpreter,
        val qnnDelegate: QnnDelegate?,
        val usingQnnNpu: Boolean
    )

    fun createInterpreterWithQnnFallback(
        context: Context,
        modelBuffer: ByteBuffer,
        modelKey: String,
        modelSizeBytes: Long,
        quantizedInt8: Boolean = true,
        cpuFallbackThreads: Int = OnnxRuntimeSupport.optimalInferenceThreads(),
        interactiveBurst: Boolean = false,
        probeOutputVector: (Interpreter) -> FloatArray?
    ): VerifiedInterpreter {
        activeModelKeys.remove(modelKey)
        val canTryQnn = OnnxRuntimeSupport.shouldTryQnnHtp(
            enableQnnHtp = true,
            isQualcommArm64 = OnnxRuntimeSupport.isQualcommSnapdragonDevice(context),
            isLowRamDevice = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context)
        )
        if (canTryQnn) {
            val prevState = OnnxRuntimeSupport.readAcceleratorProbeState(context, modelKey, BACKEND_TAG, modelSizeBytes)
            if (OnnxRuntimeSupport.shouldAttemptHardwareProbe(prevState)) {
                val cap = if (quantizedInt8) {
                    QnnDelegate.Capability.HTP_RUNTIME_QUANTIZED
                } else {
                    QnnDelegate.Capability.HTP_RUNTIME_FP16
                }
                val nativeDir = OnnxRuntimeSupport.ensureQnnAdspLibraryPath(context)
                val hasCap = !nativeDir.isNullOrBlank() && runCatching {
                    QnnDelegate.checkCapability(cap)
                }.getOrDefault(false)
                if (hasCap && !nativeDir.isNullOrBlank()) {
                    if (prevState == OnnxRuntimeSupport.AcceleratorProbeState.UNTESTED) {
                        OnnxRuntimeSupport.writeAcceleratorProbeStateSync(
                            context, modelKey, BACKEND_TAG, OnnxRuntimeSupport.AcceleratorProbeState.PENDING, modelSizeBytes
                        )
                    }
                    var delegate: QnnDelegate? = null
                    var qnnInterpreter: Interpreter? = null
                    try {
                        val cacheDir = OnnxRuntimeSupport.qnnContextCacheDir(context)
                        val token = "${modelKey}_${modelSizeBytes}_${Build.FINGERPRINT.hashCode().toUInt().toString(16)}"
                            .replace(Regex("[^A-Za-z0-9_.-]"), "_")
                        val qOpts = QnnDelegate.Options().apply {
                            setBackendType(QnnDelegate.Options.BackendType.HTP_BACKEND)
                            setSkelLibraryDir(nativeDir)
                            // Sustained mode keeps Hexagon NPU clocks off peak turbo voltage during
                            // 10k+ photo scans (~30-45% less NPU heat, zero accuracy change), while
                            // short single-photo interactive flows can opt into BURST.
                            setHtpPerformanceMode(
                                if (interactiveBurst) {
                                    QnnDelegate.Options.HtpPerformanceMode.HTP_PERFORMANCE_BURST
                                } else {
                                    QnnDelegate.Options.HtpPerformanceMode.HTP_PERFORMANCE_SUSTAINED_HIGH_PERFORMANCE
                                }
                            )
                            setHtpPrecision(
                                if (quantizedInt8) {
                                    QnnDelegate.Options.HtpPrecision.HTP_PRECISION_QUANTIZED
                                } else {
                                    QnnDelegate.Options.HtpPrecision.HTP_PRECISION_FP16
                                }
                            )
                            setHtpOptimizationStrategy(
                                QnnDelegate.Options.HtpOptimizationStrategy.HTP_OPTIMIZE_FOR_INFERENCE
                            )
                            setCacheDir(cacheDir.absolutePath)
                            setModelToken(token)
                        }
                        delegate = QnnDelegate(qOpts)
                        val tflOpts = Interpreter.Options().apply {
                            setNumThreads(cpuFallbackThreads)
                            setUseXNNPACK(true)
                            addDelegate(delegate)
                        }
                        modelBuffer.rewind()
                        qnnInterpreter = Interpreter(modelBuffer, tflOpts)

                        val verified = if (prevState == OnnxRuntimeSupport.AcceleratorProbeState.UNTESTED) {
                            verifyLiteRtParityAndSpeed(
                                modelBuffer = modelBuffer,
                                qnnInterpreter = qnnInterpreter,
                                cpuThreads = cpuFallbackThreads,
                                modelKey = modelKey,
                                probeOutputVector = probeOutputVector
                            )
                        } else {
                            true
                        }
                        if (verified) {
                            if (prevState != OnnxRuntimeSupport.AcceleratorProbeState.VERIFIED_OK) {
                                OnnxRuntimeSupport.writeAcceleratorProbeStateSync(
                                    context, modelKey, BACKEND_TAG, OnnxRuntimeSupport.AcceleratorProbeState.VERIFIED_OK, modelSizeBytes
                                )
                            }
                            activeModelKeys.add(modelKey)
                            Log.i(TAG, "Created verified LiteRT Qualcomm QNN HTP NPU interpreter for $modelKey")
                            return VerifiedInterpreter(qnnInterpreter, delegate, usingQnnNpu = true)
                        } else {
                            runCatching { qnnInterpreter.close() }
                            runCatching { delegate.close() }
                            OnnxRuntimeSupport.writeAcceleratorProbeStateSync(
                                context, modelKey, BACKEND_TAG, OnnxRuntimeSupport.AcceleratorProbeState.BLOCKED, modelSizeBytes
                            )
                            Log.w(TAG, "LiteRT QNN HTP probe failed parity/speed for $modelKey; falling back to XNNPACK CPU")
                        }
                    } catch (err: Throwable) {
                        if (err is VirtualMachineError && err !is OutOfMemoryError) throw err
                        runCatching { qnnInterpreter?.close() }
                        runCatching { delegate?.close() }
                        if (err is OutOfMemoryError) {
                            if (prevState == OnnxRuntimeSupport.AcceleratorProbeState.UNTESTED) {
                                OnnxRuntimeSupport.writeAcceleratorProbeStateSync(
                                    context, modelKey, BACKEND_TAG, OnnxRuntimeSupport.AcceleratorProbeState.UNTESTED, modelSizeBytes
                                )
                            }
                        } else {
                            OnnxRuntimeSupport.writeAcceleratorProbeStateSync(
                                context, modelKey, BACKEND_TAG, OnnxRuntimeSupport.AcceleratorProbeState.BLOCKED, modelSizeBytes
                            )
                        }
                        Log.d(TAG, "LiteRT QNN HTP fallback for $modelKey (${err.message}); using XNNPACK CPU")
                    }
                }
            }
        }

        val cpuOpts = Interpreter.Options().apply {
            setNumThreads(cpuFallbackThreads)
            setUseXNNPACK(true)
        }
        modelBuffer.rewind()
        return VerifiedInterpreter(
            interpreter = Interpreter(modelBuffer, cpuOpts),
            qnnDelegate = null,
            usingQnnNpu = false
        )
    }

    private fun verifyLiteRtParityAndSpeed(
        modelBuffer: ByteBuffer,
        qnnInterpreter: Interpreter,
        cpuThreads: Int,
        modelKey: String,
        probeOutputVector: (Interpreter) -> FloatArray?
    ): Boolean {
        val warmQnn = runCatching { probeOutputVector(qnnInterpreter) }.getOrNull() ?: return false
        if (warmQnn.isEmpty()) return false
        val tQ0 = System.nanoTime()
        val qnnVec = runCatching { probeOutputVector(qnnInterpreter) }.getOrNull() ?: return false
        val qnnVec2 = runCatching { probeOutputVector(qnnInterpreter) }.getOrNull() ?: return false
        val qnnMs = (System.nanoTime() - tQ0) / 2_000_000.0
        if (qnnVec.isEmpty() || qnnVec2.isEmpty()) return false

        var cpuMs = 0.0
        val cpuVec = runCatching {
            val cpuOpts = Interpreter.Options().apply {
                setNumThreads(cpuThreads)
                setUseXNNPACK(true)
            }
            modelBuffer.rewind()
            Interpreter(modelBuffer, cpuOpts).use { cpuInterp ->
                probeOutputVector(cpuInterp) ?: return@use null
                val tC0 = System.nanoTime()
                val v1 = probeOutputVector(cpuInterp) ?: return@use null
                probeOutputVector(cpuInterp) ?: return@use null
                cpuMs = (System.nanoTime() - tC0) / 2_000_000.0
                v1
            }
        }.getOrNull() ?: return false

        val parityOk = OnnxRuntimeSupport.isVectorParityAcceptable(
            cpuVec = cpuVec,
            gpuVec = qnnVec,
            minCosine = 0.995f,
            maxNormRelDiff = 0.03f
        )
        val speedOk = OnnxRuntimeSupport.isHardwareSpeedupWorthwhile(
            cpuMs = cpuMs,
            accelMs = qnnMs,
            maxRatio = 0.90
        )
        Log.i(
            TAG,
            "LiteRT QNN HTP probe ($modelKey): cpu=${"%.1f".format(Locale.US, cpuMs)}ms " +
                "qnn=${"%.1f".format(Locale.US, qnnMs)}ms parity=$parityOk faster=$speedOk"
        )
        return parityOk && speedOk
    }
}
