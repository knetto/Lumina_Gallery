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
    private val diskCacheDir: File by lazy {
        File(context.noBackupFilesDir, DISK_CACHE_DIR_NAME).apply { mkdirs() }
    }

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

    private fun diskCacheFileFor(key: String): File {
        val digest = MessageDigest.getInstance("SHA-256").digest(key.toByteArray(Charsets.UTF_8))
        val hex = buildString(24) {
            for (i in 0 until 12) append("%02x".format(digest[i]))
        }
        return File(diskCacheDir, "$hex.adf1")
    }

    private fun readDiskCachedReference(key: String): FloatArray? = runCatching {
        val f = diskCacheFileFor(key)
        if (!f.isFile || f.length() != DISK_CACHE_BYTES.toLong()) return@runCatching null
        decodeDiskCacheVector(f.readBytes())
    }.getOrNull()

    private fun writeDiskCachedReference(key: String, vector: FloatArray) {
        val encoded = encodeDiskCacheVector(vector)
        if (encoded.isEmpty()) return
        runCatching {
            val files = diskCacheDir.listFiles()
            if (files != null && files.size >= MAX_DISK_CACHE_FILES) {
                files.sortedBy { it.lastModified() }
                    .take((files.size - MAX_DISK_CACHE_FILES + 16).coerceAtLeast(1))
                    .forEach { it.delete() }
            }
            diskCacheFileFor(key).writeBytes(encoded)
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

    private fun canRunWithinMemoryBudget(): Boolean {
        val manager = context.getSystemService(ActivityManager::class.java) ?: return false
        val memory = ActivityManager.MemoryInfo().also { manager.getMemoryInfo(it) }
        return !manager.isLowRamDevice && !memory.lowMemory && memory.availMem >= 768L * 1024 * 1024
    }

    private fun embedCachedCropFile(path: String): FloatArray? {
        val file = File(path)
        if (!file.isFile || file.canonicalFile.parentFile != crops.faceCropsDir.canonicalFile) return null
        val key = "$path:${file.length()}:${file.lastModified()}"
        references[key]?.let { return it }
        readDiskCachedReference(key)?.let { diskVec ->
            if (references.size >= 64) references.remove(references.keys.first())
            references[key] = diskVec
            return diskVec
        }
        val avatar = BitmapFactory.decodeFile(path) ?: return null
        val vector = try {
            // Skip multi-face covers instead of guessing which face owns the profile.
            val halfHits = detector.detect(
                avatar, minScore = .60f,
                contentSize = ScrfdFaceDetector.HALF_INPUT_SIZE,
                inputSize = ScrfdFaceDetector.HALF_INPUT_SIZE
            ) ?: return null
            val detected = if (halfHits.isNotEmpty()) halfHits else (detector.detect(avatar, minScore = .60f) ?: return null)
            val hit = detected.singleOrNull() ?: return null
            if (hit.landmarkCompletenessCount < 4 || hit.width < avatar.width * .25f) return null
            embed(avatar, hit) ?: return null
        } finally {
            avatar.recycle()
        }
        writeDiskCachedReference(key, vector)
        if (references.size >= 64) references.remove(references.keys.first())
        references[key] = vector
        return vector
    }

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
            if (!canRunWithinMemoryBudget()) return null
            val query = embed(source, face) ?: return null
            var best: Float? = null
            for (path in paths.distinct().take(3)) {
                val reference = embedCachedCropFile(path) ?: continue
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

    /**
     * Pairwise AdaFace consensus comparison between two existing clusters using up to 3
     * cached face crops per side (`embedCachedCropFile`). Zero-copy on disk cache hits.
     */
    @Synchronized
    fun compareCropFiles(pathsA: List<String>, pathsB: List<String>): Float? {
        if (failed || pathsA.isEmpty() || pathsB.isEmpty()) return null
        return try {
            if (!canRunWithinMemoryBudget()) return null
            val vecsA = pathsA.distinct().take(3).mapNotNull { embedCachedCropFile(it) }
            if (vecsA.isEmpty()) return null
            val vecsB = pathsB.distinct().take(3).mapNotNull { embedCachedCropFile(it) }
            if (vecsB.isEmpty()) return null
            var best = -1f
            for (va in vecsA) {
                for (vb in vecsB) {
                    val sim = FaceClusteringEngine.cosineSimilarity(va, vb)
                    if (sim > best) best = sim
                }
            }
            best.takeIf { it > -1f }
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
        private const val DISK_CACHE_DIR_NAME = "adaface_cache"
        private const val MAX_DISK_CACHE_FILES = 512
        private const val EMBED_DIM = 512
        private const val DISK_CACHE_BYTES = 4 + EMBED_DIM
        private val CACHE_MAGIC = byteArrayOf('A'.code.toByte(), 'D'.code.toByte(), 'F'.code.toByte(), '1'.code.toByte())

        internal fun encodeDiskCacheVector(vec: FloatArray): ByteArray {
            if (vec.size != EMBED_DIM) return ByteArray(0)
            var maxAbs = 0f
            for (v in vec) {
                if (!v.isFinite()) return ByteArray(0)
                val a = kotlin.math.abs(v)
                if (a > maxAbs) maxAbs = a
            }
            if (maxAbs <= 1e-6f) return ByteArray(0)
            val out = ByteArray(DISK_CACHE_BYTES)
            CACHE_MAGIC.copyInto(out, 0)
            val invScale = 127f / maxAbs.coerceAtLeast(1e-4f)
            for (i in 0 until EMBED_DIM) {
                out[4 + i] = (vec[i] * invScale).toInt().coerceIn(-127, 127).toByte()
            }
            return out
        }

        internal fun decodeDiskCacheVector(bytes: ByteArray?): FloatArray? {
            if (bytes == null || bytes.size != DISK_CACHE_BYTES) return null
            if (bytes[0] != CACHE_MAGIC[0] || bytes[1] != CACHE_MAGIC[1] ||
                bytes[2] != CACHE_MAGIC[2] || bytes[3] != CACHE_MAGIC[3]
            ) return null
            val out = FloatArray(EMBED_DIM) { i -> bytes[4 + i].toFloat() }
            return FaceClusteringEngine.l2Normalize(out).takeIf { it.size == EMBED_DIM }
        }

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
