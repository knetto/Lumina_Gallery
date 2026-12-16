package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** PINTO0309/reflection-removal, DINOv3 ViT-S/16. One CPU session per explicit request. */
internal object ReflectionEngine {
    class LowMemory : Exception()
    private val inference = Mutex()

    suspend fun predict(source: Bitmap, models: AiModelPackManager): ReflectionField = withContext(Dispatchers.Default) {
        inference.withLock {
            val file = models.verifiedReflectionModel()
            if (!models.reflectionMemoryAvailable()) throw LowMemory()
            val n = ReflectionField.SIZE
            val pixels = IntArray(n * n)
            val square = Bitmap.createScaledBitmap(source, n, n, true)
            try {
                square.getPixels(pixels, 0, n, 0, 0, n, n)
            } finally {
                if (square !== source) square.recycle()
            }
            val rgb = ReflectionField.rgbInput(pixels)
            val env = OrtEnvironment.getEnvironment()
            ensureActive()
            OnnxRuntimeSupport.createSessionWithFallback(
                env, file.absolutePath, hasStaticShape = true, minimizeMemory = true
            ).use { session ->
                ensureActive()
                val shape = longArrayOf(1, 3, n.toLong(), n.toLong())
                OnnxTensor.createTensor(env, rgb.duplicate(), shape).use { input ->
                    session.run(mapOf("input" to input), setOf("transmission")).use { result ->
                        ensureActive()
                        val clean = result[0] as OnnxTensor
                        val dims = clean.info.shape
                        check(dims.size == 4 && dims[0] == 1L && dims[1] == 3L && dims[2] == dims[3])
                        val side = dims[2].toInt()
                        check(side == n || side == n / 2)
                        val reference = if (side == n) rgb else ReflectionField.halfSizeInput(rgb, n)
                        ReflectionField.fromTransmission(reference, clean.floatBuffer, side)
                    }
                }
            }
        }
    }
}
