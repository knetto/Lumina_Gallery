package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.security.MessageDigest

/** Separate feature space. Neither query nor reference vectors enter the ArcFace database. */
internal class AdaFaceVerifier(
    private val context: Context,
    private val crops: FaceEmbeddingEngine,
    private val detector: ScrfdFaceDetector
) {
    private var session: OrtSession? = null
    private var inputName: String = "input"
    private var failed = false
    private var verifiedStamp: String? = null
    private var reusablePixels: IntArray? = null
    private var reusableInputArr: FloatArray? = null
    private var reusableInputBuf: FloatBuffer? = null
    private var writesSinceDiskPrune: Int = DISK_PRUNE_INTERVAL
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
        OnnxRuntimeSupport.clearActiveModelKey(MODEL)
        reusablePixels = null
        reusableInputArr = null
        reusableInputBuf = null
        if (resetFailure) {
            failed = false
        }
    }

    private fun diskCacheFileFor(key: String): File {
        val digest = MessageDigest.getInstance("SHA-256").digest(key.toByteArray(Charsets.UTF_8))
        val chars = CharArray(24)
        for (i in 0 until 12) {
            val v = digest[i].toInt() and 0xFF
            chars[i * 2] = HEX_CHARS[v ushr 4]
            chars[i * 2 + 1] = HEX_CHARS[v and 0x0F]
        }
        return File(diskCacheDir, "${String(chars)}.adf1")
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
            if (++writesSinceDiskPrune >= DISK_PRUNE_INTERVAL) {
                writesSinceDiskPrune = 0
                val files = diskCacheDir.listFiles()
                if (files != null && files.size >= MAX_DISK_CACHE_FILES) {
                    files.sortedBy { it.lastModified() }
                        .take((files.size - MAX_DISK_CACHE_FILES + 16).coerceAtLeast(1))
                        .forEach { it.delete() }
                }
            }
            diskCacheFileFor(key).writeBytes(encoded)
        }
    }

    private fun hasHeadroomForWebGpu(): Boolean {
        val manager = context.getSystemService(ActivityManager::class.java) ?: return false
        if (manager.isLowRamDevice) return false
        val memory = ActivityManager.MemoryInfo().also { manager.getMemoryInfo(it) }
        return !memory.lowMemory && memory.availMem >= 1_100L * 1024L * 1024L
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
        val env = OrtEnvironment.getEnvironment()
        val loaded = OnnxRuntimeSupport.createSessionWithFallback(
            env = env,
            modelPath = file.absolutePath,
            intraOpThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
            enableXnnpack = false,
            enableNnapi = false,
            isQuantizedInt8 = false,
            hasStaticShape = false,
            minimizeMemory = OnnxRuntimeSupport.shouldMinimizeMemoryForLightModel(context),
            enableWebGpu = hasHeadroomForWebGpu(),
            context = context,
            modelKey = MODEL,
            gpuVerifier = { gpuSess ->
                val count = 6 * SIDE * SIDE
                val probeBuf = ByteBuffer.allocateDirect(count * Float.SIZE_BYTES)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer()
                val probeArr = FloatArray(count) { i -> ((i % 29) - 14) * 0.055f }
                probeBuf.put(probeArr)
                probeBuf.rewind()
                val shape = longArrayOf(2L, 3L, SIDE.toLong(), SIDE.toLong())
                OnnxRuntimeSupport.verifySessionParityAgainstCpu(
                    env = env,
                    modelPath = file.absolutePath,
                    gpuSession = gpuSess,
                    extractVector = { sess ->
                        val inName = sess.inputNames.firstOrNull() ?: "input"
                        probeBuf.rewind()
                        OnnxTensor.createTensor(env, probeBuf, shape).use { t ->
                            sess.run(mapOf(inName to t)).use { out ->
                                val rows = out[0].value as? Array<*> ?: return@use null
                                val a = rows.getOrNull(0) as? FloatArray ?: return@use null
                                val b = rows.getOrNull(1) as? FloatArray ?: return@use null
                                if (a.size != EMBED_DIM || b.size != EMBED_DIM) return@use null
                                val x = FaceClusteringEngine.l2Normalize(a)
                                val y = FaceClusteringEngine.l2Normalize(b)
                                FaceClusteringEngine.l2Normalize(FloatArray(EMBED_DIM) { x[it] + y[it] })
                            }
                        }
                    },
                    minCosine = 0.995f,
                    maxNormRelDiff = 0.03f
                )
            }
        )
        inputName = loaded.inputNames.firstOrNull() ?: "input"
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
            fun detectAndEmbed(bmp: Bitmap, minScore: Float, contentSize: Int): FloatArray? {
                val detected = detector.detect(
                    bmp, minScore = minScore,
                    contentSize = contentSize,
                    inputSize = ScrfdFaceDetector.HALF_INPUT_SIZE
                ) ?: return null
                val hit = LvFaceVerifier.selectCenteredDominantAvatarFace(detected, bmp.width.toFloat(), bmp.height.toFloat())
                    ?: return null
                if (hit.landmarkCompletenessCount < 4 || hit.width < bmp.width * .25f) return null
                return embed(bmp, hit)
            }
            var found = detectAndEmbed(avatar, minScore = .50f, contentSize = 192)
                ?: detectAndEmbed(avatar, minScore = .45f, contentSize = 144)
            if (found == null) {
                for (angle in floatArrayOf(90f, 270f, 180f)) {
                    val m = Matrix().apply { postRotate(angle) }
                    val rotated = runCatching {
                        Bitmap.createBitmap(avatar, 0, 0, avatar.width, avatar.height, m, true)
                    }.getOrNull() ?: continue
                    try {
                        found = detectAndEmbed(rotated, minScore = .50f, contentSize = 192)
                    } finally {
                        if (rotated !== avatar) rotated.recycle()
                    }
                    if (found != null) break
                }
            }
            found ?: return null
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
            val refVecs = ArrayList<FloatArray>(3)
            for (path in paths.distinct()) {
                if (refVecs.size >= 3) break
                embedCachedCropFile(path)?.let(refVecs::add)
            }
            if (refVecs.isEmpty()) return null
            val query = embed(source, face) ?: return null
            var best: Float? = null
            for (reference in refVecs) {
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
            val vecsA = ArrayList<FloatArray>(3)
            for (path in pathsA.distinct()) {
                if (vecsA.size >= 3) break
                embedCachedCropFile(path)?.let(vecsA::add)
            }
            if (vecsA.isEmpty()) return null
            val vecsB = ArrayList<FloatArray>(3)
            for (path in pathsB.distinct()) {
                if (vecsB.size >= 3) break
                embedCachedCropFile(path)?.let(vecsB::add)
            }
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
        val pixels = reusablePixels ?: IntArray(SIDE * SIDE).also { reusablePixels = it }
        try {
            crop.getPixels(pixels, 0, SIDE, 0, 0, SIDE, SIDE)
        } finally {
            if (crop !== source) crop.recycle()
        }
        val stabilized = FaceEmbeddingEngine.stabilizeFaceCropPixelsIfNeeded(pixels)
        val bufSize = 6 * SIDE * SIDE
        val arr = reusableInputArr ?: FloatArray(bufSize).also { reusableInputArr = it }
        fillBgrPair(stabilized, SIDE, arr)
        val input = reusableInputBuf ?: ByteBuffer.allocateDirect(bufSize * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer().also { reusableInputBuf = it }
        input.clear()
        input.put(arr)
        input.rewind()
        OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), input, longArrayOf(2, 3, 112, 112)).use { tensor ->
            model.run(mapOf(inputName to tensor)).use { output ->
                val rows = output[0].value as? Array<*> ?: return null
                val a = rows.getOrNull(0) as? FloatArray ?: return null
                val b = rows.getOrNull(1) as? FloatArray ?: return null
                if (a.size != 512 || b.size != 512) return null
                if (!a.all { it.isFinite() } || !b.all { it.isFinite() }) return null
                val x = FaceClusteringEngine.l2Normalize(a)
                val y = FaceClusteringEngine.l2Normalize(b)
                val fused = FaceClusteringEngine.l2Normalize(FloatArray(512) { x[it] + y[it] })
                var sumSq = 0f
                for (v in fused) sumSq += v * v
                if (!sumSq.isFinite() || sumSq < 0.5f) return null
                return fused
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
        private const val MAX_DISK_CACHE_FILES = 4096
        private const val DISK_PRUNE_INTERVAL = 16
        private const val EMBED_DIM = 512
        private const val DISK_CACHE_BYTES = 4 + EMBED_DIM
        private val HEX_CHARS = "0123456789abcdef".toCharArray()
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
            val result = FloatArray(6 * side * side)
            fillBgrPair(pixels, side, result)
            return result
        }

        internal fun fillBgrPair(pixels: IntArray, side: Int, result: FloatArray) {
            val plane = side * side
            val plane2 = plane * 2
            val plane3 = plane * 3
            val plane4 = plane * 4
            val plane5 = plane * 5
            val invScale = 1f / 127.5f
            for (y in 0 until side) {
                val rowOff = y * side
                val mirrorBase = rowOff + side - 1
                for (x in 0 until side) {
                    val i = rowOff + x
                    val argb = pixels[i]
                    val mirror = mirrorBase - x
                    val b = ((argb and 255) - 127.5f) * invScale
                    val g = (((argb ushr 8) and 255) - 127.5f) * invScale
                    val r = (((argb ushr 16) and 255) - 127.5f) * invScale
                    result[i] = b
                    result[plane + i] = g
                    result[plane2 + i] = r
                    result[plane3 + mirror] = b
                    result[plane4 + mirror] = g
                    result[plane5 + mirror] = r
                }
            }
        }
    }
}
