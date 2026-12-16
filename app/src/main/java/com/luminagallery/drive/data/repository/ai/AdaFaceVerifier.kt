package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.File
import java.nio.FloatBuffer
import java.security.MessageDigest

/** Separate feature space. Neither query nor reference vectors enter the ArcFace database. */
internal class AdaFaceVerifier(
    private val context: Context,
    private val crops: FaceEmbeddingEngine,
    private val detector: ScrfdFaceDetector
) {
    private var session: OrtSession? = null
    private var failed = false
    private var verifiedStamp: String? = null
    private val references = LinkedHashMap<String, FloatArray>(32, .75f, true)

    fun available(): Boolean {
        val file = File(AiModelStorage.modelsDir(context), MODEL)
        return file.isFile && file.length() == BYTES
    }

    fun isDeviceEligible(): Boolean {
        val manager = context.getSystemService(ActivityManager::class.java) ?: return false
        return !manager.isLowRamDevice
    }

    @Synchronized
    fun close(resetFailure: Boolean = false) {
        references.clear()
        runCatching { session?.close() }
        session = null
        if (resetFailure) {
            failed = false
        }
    }

    private fun load(): OrtSession? {
        session?.let { return it }
        if (failed) return null
        val file = File(AiModelStorage.modelsDir(context), MODEL).takeIf { it.isFile && it.length() == BYTES }
            ?: return null
        failed = true
        val expectedStamp = expectedStampFor(file)
        if (verifiedStamp != expectedStamp) {
            val stampFile = File(AiModelStorage.modelsDir(context), VERIFIED_STAMP_FILE)
            val storedStamp = if (stampFile.isFile) {
                runCatching { stampFile.readText(Charsets.UTF_8).trim() }.getOrNull()
            } else null
            if (storedStamp == expectedStamp) {
                verifiedStamp = expectedStamp
            } else {
                val digest = MessageDigest.getInstance("SHA-256")
                file.inputStream().use { input ->
                    val buffer = ByteArray(128 * 1024)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        digest.update(buffer, 0, count)
                    }
                }
                if (digest.digest().joinToString("") { "%02x".format(it) } != SHA256) return null
                runCatching { stampFile.writeText(expectedStamp, Charsets.UTF_8) }
                verifiedStamp = expectedStamp
            }
        }
        val loaded = OrtSession.SessionOptions().use { options ->
            OnnxRuntimeSupport.configureSessionOptions(options,
                intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(), minimizeMemory = true)
            OrtEnvironment.getEnvironment().createSession(file.absolutePath, options)
        }
        session = loaded
        failed = false
        return loaded
    }

    @Synchronized
    fun compare(source: Bitmap, face: FaceEmbeddingEngine.DetectedFaceCandidate, path: String): Float? =
        compareAgainstReferences(source, face, listOf(path))

    /**
     * Evaluates query [face] against up to 3 reference avatar crops (reusing LRU-cached AdaFace
     * embeddings), returning the highest cosine similarity. Recovers cleanly from transient OOM
     * instead of permanently disabling AdaFace for the rest of the app session!
     */
    @Synchronized
    fun compareAgainstReferences(
        source: Bitmap,
        face: FaceEmbeddingEngine.DetectedFaceCandidate,
        paths: List<String>
    ): Float? {
        if (failed || face.landmarkCompletenessCount < 4 || paths.isEmpty()) return null
        return try {
            val manager = context.getSystemService(ActivityManager::class.java) ?: return null
            val memory = ActivityManager.MemoryInfo().also { manager.getMemoryInfo(it) }
            if (manager.isLowRamDevice || memory.lowMemory || memory.availMem < 768L * 1024 * 1024) return null
            val query = embed(source, face) ?: return null
            var best: Float? = null
            for (path in paths.distinct().take(3)) {
                val file = File(path)
                if (!file.isFile || file.canonicalFile.parentFile != crops.faceCropsDir.canonicalFile) continue
                val key = "$path:${file.length()}:${file.lastModified()}"
                val reference = references[key] ?: run {
                    val avatar = BitmapFactory.decodeFile(path) ?: continue
                    val vector = try {
                        // Skip multi-face covers instead of guessing which face owns the profile.
                        val halfHits = detector.detect(
                            avatar, minScore = .60f,
                            contentSize = ScrfdFaceDetector.HALF_INPUT_SIZE,
                            inputSize = ScrfdFaceDetector.HALF_INPUT_SIZE
                        ) ?: continue
                        val detected = if (halfHits.isNotEmpty()) halfHits else (detector.detect(avatar, minScore = .60f) ?: continue)
                        val hit = detected.singleOrNull() ?: continue
                        if (hit.landmarkCompletenessCount < 4 || hit.width < avatar.width * .25f) continue
                        embed(avatar, hit) ?: continue
                    } finally {
                        avatar.recycle()
                    }
                    if (references.size >= 48) references.remove(references.keys.first())
                    references[key] = vector
                    vector
                }
                val sim = FaceClusteringEngine.cosineSimilarity(query, reference)
                if (best == null || sim > best) best = sim
            }
            best
        } catch (_: OutOfMemoryError) {
            close(resetFailure = true)
            null
        } catch (_: Exception) {
            null
        }
    }

    private fun embed(source: Bitmap, face: FaceEmbeddingEngine.DetectedFaceCandidate): FloatArray? {
        val model = load() ?: return null
        val crop = crops.extractCanonicalRecognitionCrop(source, face, outputSize = SIDE) ?: return null
        val pixels = IntArray(SIDE * SIDE)
        try {
            crop.getPixels(pixels, 0, SIDE, 0, 0, SIDE, SIDE)
        } finally {
            if (crop !== source) crop.recycle()
        }
        val input = FloatBuffer.wrap(bgrPair(pixels, SIDE))
        OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), input, longArrayOf(2, 3, 112, 112)).use { tensor ->
            model.run(mapOf("input" to tensor)).use { output ->
                val rows = output[0].value as? Array<*> ?: return null
                val a = rows.getOrNull(0) as? FloatArray ?: return null
                val b = rows.getOrNull(1) as? FloatArray ?: return null
                if (a.size != 512 || b.size != 512) return null
                val x = FaceClusteringEngine.l2Normalize(a)
                val y = FaceClusteringEngine.l2Normalize(b)
                return FaceClusteringEngine.l2Normalize(FloatArray(512) { x[it] + y[it] })
            }
        }
    }

    companion object {
        const val MODEL = "adaface_ir_50.onnx"
        const val BYTES = 174_396_180L
        const val SHA256 = "9c0ae385d7362323c92d218de598d32e52a9130b78faac6a8a924091aca62c0b"
        private const val VERIFIED_STAMP_FILE = ".adaface.verified"
        private const val SIDE = 112

        private fun expectedStampFor(modelFile: File): String =
            "${modelFile.length()}:${modelFile.lastModified()}:$SHA256"

        internal fun writeVerifiedStamp(modelsDir: File, modelFile: File) {
            if (modelFile.isFile && modelFile.length() == BYTES) {
                runCatching {
                    File(modelsDir, VERIFIED_STAMP_FILE).writeText(expectedStampFor(modelFile), Charsets.UTF_8)
                }
            }
        }

        internal fun deleteVerifiedStamp(modelsDir: File) {
            runCatching { File(modelsDir, VERIFIED_STAMP_FILE).delete() }
        }

        fun bgrPair(pixels: IntArray, side: Int): FloatArray {
            val plane = side * side
            val result = FloatArray(6 * plane)
            for (i in pixels.indices) {
                val mirror = i + side - 1 - 2 * (i % side)
                for (channel in 0..2) {
                    val v = (((pixels[i] ushr (8 * channel)) and 255) - 127.5f) / 127.5f
                    result[channel * plane + i] = v
                    result[(channel + 3) * plane + mirror] = v
                }
            }
            return result
        }
    }
}
