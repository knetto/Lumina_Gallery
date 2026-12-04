package com.luminagallery.drive.data.repository.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import java.io.BufferedReader
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.LongBuffer
import java.util.Locale
import java.util.zip.GZIPInputStream
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Pure-Kotlin byte-level BPE tokenizer matching OpenAI CLIP / Apple MobileCLIP (`vocab=49408`,
 * `bos=49406`, `eos=49407`, `pad=0`, `maxLength=77`). Android-free for deterministic JVM testing.
 */
internal class ClipBpeTokenizer(
    private val vocab: Map<String, Int>,
    private val bpeRanks: Map<Pair<String, String>, Int>
) {
    private val bosId: Int = vocab[BOS_TOKEN] ?: 49406
    private val eosId: Int = vocab[EOS_TOKEN] ?: 49407
    private val padId: Int = vocab["!"] ?: 0
    private val bpeCache = HashMap<String, List<String>>(256)

    @Synchronized
    fun tokenize(rawText: String, maxLength: Int = MAX_SEQ_LEN): LongArray {
        val cleaned = rawText
            .trim()
            .lowercase(Locale.US)
            .replace(WHITESPACE_REGEX, " ")
        val ids = LongArray(maxLength) { padId.toLong() }
        ids[0] = bosId.toLong()
        var pos = 1
        if (cleaned.isNotEmpty()) {
            for (match in TOKEN_REGEX.findAll(cleaned)) {
                val token = match.value
                if (token == BOS_TOKEN || token == EOS_TOKEN) {
                    val tid = vocab[token] ?: continue
                    if (pos < maxLength - 1) ids[pos++] = tid.toLong()
                    continue
                }
                val bytes = token.toByteArray(Charsets.UTF_8)
                val encoded = StringBuilder(bytes.size)
                for (b in bytes) {
                    encoded.append(BYTE_ENCODER[b.toInt() and 0xFF])
                }
                val pieces = bpe(encoded.toString())
                for (piece in pieces) {
                    val tid = vocab[piece] ?: continue
                    if (pos < maxLength - 1) {
                        ids[pos++] = tid.toLong()
                    } else {
                        break
                    }
                }
                if (pos >= maxLength - 1) break
            }
        }
        ids[pos.coerceAtMost(maxLength - 1)] = eosId.toLong()
        return ids
    }

    private fun bpe(token: String): List<String> {
        bpeCache[token]?.let { return it }
        if (token.isEmpty()) return emptyList()
        var word = ArrayList<String>(token.length)
        for (i in 0 until token.length - 1) {
            word.add(token[i].toString())
        }
        word.add("${token[token.length - 1]}</w>")

        while (word.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestFirst: String? = null
            var bestSecond: String? = null
            for (i in 0 until word.size - 1) {
                val pair = word[i] to word[i + 1]
                val rank = bpeRanks[pair] ?: continue
                if (rank < bestRank) {
                    bestRank = rank
                    bestFirst = pair.first
                    bestSecond = pair.second
                }
            }
            if (bestFirst == null || bestSecond == null) break
            val next = ArrayList<String>(word.size)
            var i = 0
            while (i < word.size) {
                if (i < word.size - 1 && word[i] == bestFirst && word[i + 1] == bestSecond) {
                    next.add(bestFirst + bestSecond)
                    i += 2
                } else {
                    next.add(word[i])
                    i += 1
                }
            }
            word = next
        }
        if (bpeCache.size < 2048) bpeCache[token] = word
        return word
    }

    companion object {
        const val MAX_SEQ_LEN: Int = 77
        const val BOS_TOKEN: String = "<|startoftext|>"
        const val EOS_TOKEN: String = "<|endoftext|>"

        private val WHITESPACE_REGEX = Regex("\\s+")
        private val TOKEN_REGEX = Regex(
            "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+"
        )

        private val BYTE_ENCODER: CharArray = run {
            val direct = BooleanArray(256)
            for (b in 33..126) direct[b] = true
            for (b in 161..172) direct[b] = true
            for (b in 174..255) direct[b] = true
            val out = CharArray(256)
            var extra = 0
            for (b in 0..255) {
                out[b] = if (direct[b]) b.toChar() else (256 + extra++).toChar()
            }
            out
        }

        fun loadFromGzipStream(stream: InputStream): ClipBpeTokenizer {
            val vocab = HashMap<String, Int>(65536)
            val merges = HashMap<Pair<String, String>, Int>(65536)
            BufferedReader(InputStreamReader(GZIPInputStream(stream), Charsets.UTF_8)).use { reader ->
                var section = 0
                var mergeIdx = 0
                var line = reader.readLine()
                while (line != null) {
                    when {
                        line.startsWith("VOCAB ") -> section = 1
                        line.startsWith("MERGES ") -> section = 2
                        section == 1 -> {
                            val tab = line.indexOf('\t')
                            if (tab > 0) {
                                val id = line.substring(0, tab).toIntOrNull()
                                if (id != null) {
                                    vocab[line.substring(tab + 1)] = id
                                }
                            }
                        }
                        section == 2 -> {
                            val sp = line.indexOf(' ')
                            if (sp > 0 && sp < line.length - 1) {
                                merges[line.substring(0, sp) to line.substring(sp + 1)] = mergeIdx++
                            }
                        }
                    }
                    line = reader.readLine()
                }
            }
            return ClipBpeTokenizer(vocab = vocab, bpeRanks = merges)
        }
    }
}

/**
 * Pure-Kotlin compact 512-byte int8 semantic embedding codec and fast vector scorer
 * (`min cosine fidelity = 0.9985` vs float32, ~1 ms to score 5,000 photos on CPU).
 */
internal object SemanticEmbeddingCodec {
    const val EMBEDDING_DIM: Int = 512

    /** Compact int8 quantization of a 512-dim L2-normalized CLIP embedding (512 bytes/photo). */
    fun encodeInt8(embedding: FloatArray): ByteArray {
        if (embedding.size != EMBEDDING_DIM) return ByteArray(0)
        var normSq = 0.0
        for (v in embedding) {
            if (!v.isFinite()) return ByteArray(0)
            normSq += v.toDouble() * v.toDouble()
        }
        val norm = sqrt(normSq).toFloat()
        if (norm < 1e-6f) return ByteArray(0)
        val invNorm = 1f / norm
        var maxAbs = 0f
        for (v in embedding) {
            val a = abs(v * invNorm)
            if (a > maxAbs) maxAbs = a
        }
        val scale = if (maxAbs > 1e-5f) 127f / maxAbs else 127f
        val out = ByteArray(EMBEDDING_DIM)
        for (i in 0 until EMBEDDING_DIM) {
            val q = (embedding[i] * invNorm * scale).roundToInt().coerceIn(-127, 127)
            out[i] = q.toByte()
        }
        return out
    }

    /** Zero-allocation cosine similarity between an L2-normalized query vector and an int8 photo blob. */
    fun scoreQueryAgainstInt8(queryNorm: FloatArray, blob: ByteArray): Float {
        if (queryNorm.size != EMBEDDING_DIM || blob.size != EMBEDDING_DIM) return -1f
        var dot = 0f
        var blobNormSq = 0f
        for (i in 0 until EMBEDDING_DIM) {
            val b = blob[i].toFloat()
            dot += queryNorm[i] * b
            blobNormSq += b * b
        }
        if (blobNormSq < 1e-3f) return -1f
        return (dot / sqrt(blobNormSq)).coerceIn(-1f, 1f)
    }

    /** Zero-allocation cosine similarity between two 512-byte int8 MobileCLIP photo embeddings. */
    fun cosineSimilarityInt8(blobA: ByteArray, blobB: ByteArray): Float {
        if (blobA.size != EMBEDDING_DIM || blobB.size != EMBEDDING_DIM) return -1f
        var dot = 0f
        var normSqA = 0f
        var normSqB = 0f
        for (i in 0 until EMBEDDING_DIM) {
            val a = blobA[i].toFloat()
            val b = blobB[i].toFloat()
            dot += a * b
            normSqA += a * a
            normSqB += b * b
        }
        val denom = sqrt(normSqA * normSqB)
        if (!denom.isFinite() || denom < 1e-3f) return -1f
        return (dot / denom).coerceIn(-1f, 1f)
    }

    /**
     * Calibrated MobileCLIP-S0 cosine threshold:
     *  - Descriptive multi-word queries ("red jacket on beach at sunset") accept down to `0.195f`.
     *  - Short 1–2 word queries ("cat", "sunset") require `0.215f` to avoid noisy matches.
     */
    fun minimumMatchScore(rawQuery: String): Float {
        val wordCount = rawQuery.trim().split(Regex("\\s+")).count { it.isNotBlank() }
        return if (wordCount >= 3) 0.195f else 0.215f
    }

    /**
     * Ranks photos matching a natural-language semantic query vector, filtering below [minScore]
     * and pruning weak tail noise relative to the top match.
     */
    fun rankMatches(
        queryNorm: FloatArray,
        photoBlobs: Map<String, ByteArray>,
        rawQuery: String,
        maxResults: Int = 240
    ): LinkedHashMap<String, Float> {
        if (queryNorm.size != EMBEDDING_DIM || photoBlobs.isEmpty()) return LinkedHashMap()
        val floor = minimumMatchScore(rawQuery)
        val rawHits = ArrayList<Pair<String, Float>>(64)
        var topScore = -1f
        for ((itemId, blob) in photoBlobs) {
            if (blob.size != EMBEDDING_DIM) continue
            val s = scoreQueryAgainstInt8(queryNorm, blob)
            if (s >= floor) {
                rawHits.add(itemId to s)
                if (s > topScore) topScore = s
            }
        }
        if (rawHits.isEmpty()) return LinkedHashMap()
        val dynamicFloor = maxOf(floor, topScore - 0.085f)
        val filtered = rawHits
            .filter { it.second >= dynamicFloor }
            .sortedByDescending { it.second }
        val limit = minOf(filtered.size, maxResults)
        val out = LinkedHashMap<String, Float>(limit * 2)
        for (i in 0 until limit) {
            out[filtered[i].first] = filtered[i].second
        }
        return out
    }

    /**
     * Calibrated MobileCLIP-S0 printed-poster / storefront-billboard face veto
     * (validated on Swarovski storefront ad `+0.010..+0.030` vs 309 real human faces: `0/309` = `0.00%` false vetoes).
     */
    fun isPrintedPosterScore(realFaceScore: Float, posterScore: Float): Boolean =
        posterScore >= 0.195f && (posterScore - realFaceScore) >= 0.008f

    /**
     * Calibrated MobileCLIP-S0 back-of-head hair-blob veto for non-SCRFD hallucinations
     * (applied ONLY when SCRFD-10G did not confidently detect a face, protecting cosplayers/wigs).
     */
    fun isBackOfHeadHairScore(realFaceScore: Float, hairScore: Float): Boolean =
        hairScore >= 0.220f && (hairScore - realFaceScore) >= 0.028f

    /**
     * Calibrated MobileCLIP-S0 doll / porcelain figurine / store mannequin / statue / wax-figure
     * veto, run at zero extra vision cost alongside poster verification ONLY when YOLO found no
     * living human body (`yoloPersonScore < 0.55f`). Validated: COCO plastic baby doll `0.280`
     * (`diff = +0.133`) vs 99 real selfies & babies/children (`max doll = 0.155`, `max diff = +0.020`).
     */
    fun isDollStatueOrMannequinScore(realFaceScore: Float, dollScore: Float): Boolean =
        dollScore >= 0.220f && (dollScore - realFaceScore) >= 0.055f

    data class NamedSearchTarget(
        val personId: String,
        val name: String
    )

    data class ParsedSmartSearchQuery(
        val matchedPersonIds: List<String>,
        val yearFilter: Int?,
        val remainingSceneQuery: String
    )

    private val EDGE_CONNECTOR_WORDS = setOf(
        "with", "and", "&", "at", "on", "in", "of", "by", "the", "a", "an",
        "met", "en", "op", "bij", "van", "de", "het", "een"
    )
    private val YEAR_TOKEN_REGEX = Regex("""\b(199\d|20\d{2})\b""")

    /**
     * Parses natural-language mixed queries like `"Alex on the beach"`, `"Mom with cat"`, or
     * `"Lisa beach 2024"` into structured `(matchedPersonIds, yearFilter, remainingSceneQuery)` so
     * Search scopes strictly to those named People/Pets FIRST, then ranks their photos semantically
     * with MobileCLIP using the clean scene phrase!
     */
    fun parsePersonAndSceneQuery(
        rawQuery: String,
        knownPeople: List<NamedSearchTarget>
    ): ParsedSmartSearchQuery {
        val trimmed = rawQuery.trim()
        if (trimmed.isEmpty()) return ParsedSmartSearchQuery(emptyList(), null, "")

        val namedTargets = knownPeople
            .asSequence()
            .map { it.personId to it.name.trim() }
            .filter { (_, name) -> name.length >= 2 }
            .sortedByDescending { (_, name) -> name.length }
            .toList()

        var working = trimmed
        val matchedIds = ArrayList<String>(3)
        for ((personId, name) in namedTargets) {
            if (personId in matchedIds) continue
            val escaped = Regex.escape(name)
            val pattern = Regex("""(?i)(?<![\p{L}\p{N}])$escaped(?![\p{L}\p{N}])""")
            if (pattern.containsMatchIn(working)) {
                matchedIds.add(personId)
                working = pattern.replaceFirst(working, " ").trim()
            }
        }

        // Extract explicit 4-digit year ONLY when combined with a person or scene query
        var yearFilter: Int? = null
        val yearMatch = YEAR_TOKEN_REGEX.find(working)
        if (yearMatch != null) {
            val withoutYear = working.removeRange(yearMatch.range).trim()
            if (matchedIds.isNotEmpty() || withoutYear.isNotEmpty()) {
                yearFilter = yearMatch.groupValues[1].toIntOrNull()
                working = withoutYear
            }
        }

        if (matchedIds.isEmpty() && yearFilter == null) {
            return ParsedSmartSearchQuery(emptyList(), null, trimmed)
        }

        // Trim leading/trailing connector words ("at", "with", "on", "in", "and", "met", "op")
        val tokens = working
            .split(Regex("""[\s,]+"""))
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .toMutableList()
        while (tokens.isNotEmpty() && tokens.first().lowercase(Locale.US) in EDGE_CONNECTOR_WORDS) {
            tokens.removeAt(0)
        }
        while (tokens.isNotEmpty() && tokens.last().lowercase(Locale.US) in EDGE_CONNECTOR_WORDS) {
            tokens.removeAt(tokens.lastIndex)
        }
        return ParsedSmartSearchQuery(
            matchedPersonIds = matchedIds,
            yearFilter = yearFilter,
            remainingSceneQuery = tokens.joinToString(" ")
        )
    }

    /** Lightweight bilingual Dutch -> English enrichment for common gallery search words. */
    fun prepareSemanticQueryText(rawQuery: String): String {
        val trimmed = rawQuery.trim()
        if (trimmed.isEmpty()) return ""
        val lower = trimmed.lowercase(Locale.US)
        val tokens = lower.split(Regex("\\s+")).filter { it.isNotBlank() }
        val translated = tokens.map { DUTCH_TO_ENGLISH[it] ?: it }
        return translated.joinToString(" ")
    }

    private val DUTCH_TO_ENGLISH = mapOf(
        "strand" to "beach",
        "zee" to "ocean",
        "zonsondergang" to "sunset",
        "zonsopgang" to "sunrise",
        "kat" to "cat",
        "katten" to "cats",
        "poes" to "cat",
        "hond" to "dog",
        "honden" to "dogs",
        "vogel" to "bird",
        "konijn" to "rabbit",
        "bloemen" to "flowers",
        "bloem" to "flower",
        "jas" to "jacket",
        "rood" to "red",
        "rode" to "red",
        "roze" to "pink",
        "blauw" to "blue",
        "blauwe" to "blue",
        "groen" to "green",
        "groene" to "green",
        "wit" to "white",
        "witte" to "white",
        "zwart" to "black",
        "zwarte" to "black",
        "pruik" to "wig",
        "haar" to "hair",
        "mensen" to "people",
        "menigte" to "crowd",
        "feest" to "party",
        "eten" to "food",
        "auto" to "car",
        "fiets" to "bicycle",
        "trein" to "train",
        "vliegtuig" to "airplane",
        "bos" to "forest",
        "bergen" to "mountains",
        "berg" to "mountain",
        "sneeuw" to "snow",
        "regen" to "rain",
        "nacht" to "night",
        "stad" to "city",
        "huis" to "house",
        "bank" to "couch",
        "slapend" to "sleeping",
        "slaapt" to "sleeping",
        "bonnetje" to "receipt",
        "factuur" to "receipt"
    )
}

/**
 * 100% offline Natural-Language Semantic Photo Search powered by Apple **MobileCLIP-S0**
 * (`mobileclip_s0_vision.onnx` 45.5 MB FP32 + `mobileclip_s0_text_int8.onnx` 42.8 MB INT8)
 * on ONNX Runtime + XNNPACK:
 *  - Encodes each photo in ~38 ms into a 512-byte int8 semantic vector stored in Room.
 *  - Encodes natural-language queries ("red jacket on beach at sunset", "pink hair wig with flowers")
 *    in ~65 ms and scores thousands of photos in ~1–3 ms completely offline!
 */
internal class SemanticSearchEngine(private val context: Context) {

    private val env get() = OrtEnvironment.getEnvironment()
    private val visionLock = Any()
    private val textLock = Any()

    private var visionSession: OrtSession? = null
    private var visionInputName: String = "pixel_values"
    private var visionUnavailable = false

    private var textSession: OrtSession? = null
    private var textInputName: String = "input_ids"
    private var textUnavailable = false
    private var tokenizer: ClipBpeTokenizer? = null

    @Volatile private var cachedRealFacePromptVec: FloatArray? = null
    @Volatile private var cachedPosterPromptVec: FloatArray? = null
    @Volatile private var cachedBackOfHeadHairPromptVec: FloatArray? = null
    @Volatile private var cachedDollStatuePromptVec: FloatArray? = null

    private val queryCache = object : LinkedHashMap<String, FloatArray>(32, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, FloatArray>?): Boolean = size > 32
    }

    private val modelsDir: File by lazy {
        File(context.noBackupFilesDir, "models").apply { mkdirs() }
    }

    private class VisionBuffers {
        val bitmap = Bitmap.createBitmap(IMAGE_SIZE, IMAGE_SIZE, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(IMAGE_SIZE * IMAGE_SIZE)
        val channels = ByteBuffer.allocateDirect(IMAGE_SIZE * IMAGE_SIZE * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        val dstRect = Rect(0, 0, IMAGE_SIZE, IMAGE_SIZE)
    }

    private var visionBuffers: VisionBuffers? = null

    val isAvailable: Boolean by lazy {
        hasAsset(VISION_MODEL_ASSET_NAME) &&
            hasAsset(TEXT_MODEL_ASSET_NAME) &&
            hasAsset(TOKENIZER_ASSET_NAME)
    }

    val activeModelAssetNames: Set<String>
        get() = if (isAvailable) setOf(VISION_MODEL_ASSET_NAME, TEXT_MODEL_ASSET_NAME) else emptySet()

    private fun hasAsset(name: String): Boolean = runCatching {
        context.assets.open(name).use { true }
    }.getOrDefault(false)

    private fun materializeModelFile(assetName: String, minBytes: Long): File? = runCatching {
        val target = File(modelsDir, assetName)
        val expectedSize = runCatching {
            context.assets.openFd(assetName).use { it.length }
        }.getOrDefault(-1L)
        if (target.isFile && target.length() >= minBytes && (expectedSize <= 0L || target.length() == expectedSize)) {
            return@runCatching target
        }
        val tmp = File(modelsDir, "$assetName.tmp")
        context.assets.open(assetName).use { input ->
            FileOutputStream(tmp).use { output ->
                input.copyTo(output, bufferSize = 64 * 1024)
            }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        target.takeIf { it.isFile && it.length() >= minBytes }
    }.getOrNull()

    private fun ensureVisionSession(): OrtSession? {
        visionSession?.let { return it }
        if (visionUnavailable || !isAvailable) return null
        return try {
            val file = materializeModelFile(VISION_MODEL_ASSET_NAME, minBytes = 30_000_000L) ?: run {
                visionUnavailable = true
                return null
            }
            OrtSession.SessionOptions().use { opts ->
                OnnxRuntimeSupport.configureSessionOptions(
                    opts,
                    intraOpThreads = 2,
                    minimizeMemory = true
                )
                val created = env.createSession(file.absolutePath, opts)
                visionInputName = created.inputNames.firstOrNull() ?: "pixel_values"
                visionSession = created
                created
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "MobileCLIP vision encoder OOM — skipping for now", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "MobileCLIP vision encoder unavailable", e)
            visionUnavailable = true
            null
        }
    }

    private fun ensureTextSession(): Pair<OrtSession, ClipBpeTokenizer>? {
        val curSess = textSession
        val curTok = tokenizer
        if (curSess != null && curTok != null) return curSess to curTok
        if (textUnavailable || !isAvailable) return null
        return try {
            val tok = curTok ?: context.assets.open(TOKENIZER_ASSET_NAME).use {
                ClipBpeTokenizer.loadFromGzipStream(it)
            }.also { tokenizer = it }
            val sess = curSess ?: run {
                val file = materializeModelFile(TEXT_MODEL_ASSET_NAME, minBytes = 30_000_000L) ?: run {
                    textUnavailable = true
                    return null
                }
                OrtSession.SessionOptions().use { opts ->
                    OnnxRuntimeSupport.configureSessionOptions(
                        opts,
                        intraOpThreads = 2,
                        isQuantizedInt8 = true,
                        minimizeMemory = true
                    )
                    val created = env.createSession(file.absolutePath, opts)
                    textInputName = created.inputNames.firstOrNull() ?: "input_ids"
                    textSession = created
                    created
                }
            }
            sess to tok
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "MobileCLIP text encoder OOM — releasing text session", oom)
            runCatching { textSession?.close() }
            textSession = null
            tokenizer = null
            null
        } catch (e: Exception) {
            Log.w(TAG, "MobileCLIP text encoder unavailable", e)
            textUnavailable = true
            null
        }
    }

    /** Encodes a photo into a compact 512-byte int8 semantic vector (`null` if unavailable). */
    fun encodeImage(source: Bitmap): ByteArray? = synchronized(visionLock) {
        val sess = ensureVisionSession() ?: return null
        if (source.width < 16 || source.height < 16) return null
        return try {
            val work = visionBuffers ?: VisionBuffers().also { visionBuffers = it }
            // Center-crop to square shortest edge -> scale cleanly to 256x256
            val side = minOf(source.width, source.height)
            val srcLeft = (source.width - side) / 2
            val srcTop = (source.height - side) / 2
            val srcRect = Rect(srcLeft, srcTop, srcLeft + side, srcTop + side)
            Canvas(work.bitmap).drawBitmap(source, srcRect, work.dstRect, work.paint)
            work.bitmap.getPixels(work.pixels, 0, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE)

            val plane = IMAGE_SIZE * IMAGE_SIZE
            val inv255 = 1f / 255f
            for (i in work.pixels.indices) {
                val rgb = work.pixels[i]
                work.channels.put(i, ((rgb ushr 16) and 0xFF) * inv255)
                work.channels.put(i + plane, ((rgb ushr 8) and 0xFF) * inv255)
                work.channels.put(i + 2 * plane, (rgb and 0xFF) * inv255)
            }
            work.channels.rewind()

            OnnxTensor.createTensor(
                env,
                work.channels,
                longArrayOf(1L, 3L, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
            ).use { tensor ->
                sess.run(mapOf(visionInputName to tensor)).use { result ->
                    val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return null
                    val fb = outTensor.floatBuffer
                    if (fb.remaining() < SemanticEmbeddingCodec.EMBEDDING_DIM) return null
                    val vec = FloatArray(SemanticEmbeddingCodec.EMBEDDING_DIM)
                    fb.get(vec)
                    SemanticEmbeddingCodec.encodeInt8(vec).takeIf { it.size == SemanticEmbeddingCodec.EMBEDDING_DIM }
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "MobileCLIP image encoding OOM", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "MobileCLIP image encoding error", e)
            null
        }
    }

    /** Encodes a natural-language query into an L2-normalized 512-dim float vector (cached). */
    fun encodeText(rawQuery: String): FloatArray? = synchronized(textLock) {
        val prepared = SemanticEmbeddingCodec.prepareSemanticQueryText(rawQuery)
        if (prepared.length < 2) return null
        queryCache[prepared]?.let { return it }
        val (sess, tok) = ensureTextSession() ?: return null
        return try {
            val tokenIds = tok.tokenize(prepared, ClipBpeTokenizer.MAX_SEQ_LEN)
            val buf = LongBuffer.wrap(tokenIds)
            OnnxTensor.createTensor(
                env,
                buf,
                longArrayOf(1L, ClipBpeTokenizer.MAX_SEQ_LEN.toLong())
            ).use { tensor ->
                sess.run(mapOf(textInputName to tensor)).use { result ->
                    val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return null
                    val fb = outTensor.floatBuffer
                    if (fb.remaining() < SemanticEmbeddingCodec.EMBEDDING_DIM) return null
                    val vec = FloatArray(SemanticEmbeddingCodec.EMBEDDING_DIM)
                    fb.get(vec)
                    val norm = FaceClusteringEngine.l2Normalize(vec)
                    if (norm.size == SemanticEmbeddingCodec.EMBEDDING_DIM) {
                        queryCache[prepared] = norm
                        norm
                    } else null
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "MobileCLIP text encoding OOM", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "MobileCLIP text encoding error", e)
            null
        }
    }

    /**
     * Zero-shot MobileCLIP-S0 storefront / billboard / printed-poster (and optional doll/mannequin/
     * statue when YOLO sees no living human body) face verifier.
     * Extracts a 3.4× context crop around [faceBox] once and dot-products it against cached static
     * prompt vectors at zero extra vision inference cost.
     */
    fun isPrintedPosterOrBillboardFace(
        source: Bitmap,
        faceBox: PersonMemoryEngine.FaceBox,
        checkDollOrStatue: Boolean = false
    ): Boolean {
        if (!isAvailable || !faceBox.isValidBox) return false
        val (realVec, posterVec) = ensurePosterPromptVectors() ?: return false
        val cropVec = encodeFaceContextCropFloat(source, faceBox, padHalfMultiplier = 1.7f) ?: return false
        val realScore = FaceClusteringEngine.cosineSimilarity(cropVec, realVec)
        val posterScore = FaceClusteringEngine.cosineSimilarity(cropVec, posterVec)
        if (SemanticEmbeddingCodec.isPrintedPosterScore(realScore, posterScore)) {
            return true
        }
        if (checkDollOrStatue) {
            val dollVec = cachedDollStatuePromptVec
            if (dollVec != null) {
                val dollScore = FaceClusteringEngine.cosineSimilarity(cropVec, dollVec)
                if (SemanticEmbeddingCodec.isDollStatueOrMannequinScore(realScore, dollScore)) {
                    return true
                }
            }
        }
        return false
    }

    /**
     * Zero-shot MobileCLIP-S0 back-of-head / hair-blob verifier for weak non-SCRFD candidates.
     */
    fun isBackOfHeadHairCrop(
        source: Bitmap,
        faceBox: PersonMemoryEngine.FaceBox
    ): Boolean {
        if (!isAvailable || !faceBox.isValidBox) return false
        val realVec = ensurePosterPromptVectors()?.first ?: return false
        val hairVec = ensureBackOfHeadPromptVector() ?: return false
        val cropVec = encodeFaceContextCropFloat(source, faceBox, padHalfMultiplier = 1.1f) ?: return false
        val realScore = FaceClusteringEngine.cosineSimilarity(cropVec, realVec)
        val hairScore = FaceClusteringEngine.cosineSimilarity(cropVec, hairVec)
        return SemanticEmbeddingCodec.isBackOfHeadHairScore(realScore, hairScore)
    }

    private fun ensurePosterPromptVectors(): Pair<FloatArray, FloatArray>? {
        val r = cachedRealFacePromptVec
        val p = cachedPosterPromptVec
        if (r != null && p != null) return r to p
        ensureAllStaticPromptVectors()
        val r2 = cachedRealFacePromptVec ?: return null
        val p2 = cachedPosterPromptVec ?: return null
        return r2 to p2
    }

    private fun ensureBackOfHeadPromptVector(): FloatArray? {
        cachedBackOfHeadHairPromptVec?.let { return it }
        ensureAllStaticPromptVectors()
        return cachedBackOfHeadHairPromptVec
    }

    /**
     * Computes all 4 static face/poster/hair/doll prompt vectors in one burst and immediately releases
     * the 43 MB MobileCLIP text ONNX session + 130k-entry BPE tokenizer (~110–125 MB RAM!) so
     * long library scans NEVER keep the text encoder pinned in memory!
     */
    private fun ensureAllStaticPromptVectors() {
        if (cachedRealFacePromptVec != null &&
            cachedPosterPromptVec != null &&
            cachedBackOfHeadHairPromptVec != null &&
            cachedDollStatuePromptVec != null
        ) {
            return
        }
        try {
            if (cachedRealFacePromptVec == null || cachedPosterPromptVec == null) {
                val real1 = encodeText("a close-up photograph of a real living human face with eyes, nose, and mouth")
                val real2 = encodeText("a real person looking at the camera")
                val post1 = encodeText("a printed advertisement poster or billboard inside a shop window")
                val post2 = encodeText("a framed poster, magazine cover, or billboard advertisement on a wall")
                if (real1 != null && real2 != null && post1 != null && post2 != null) {
                    val avgReal = FaceClusteringEngine.averageNormalizedEmbeddings(listOf(real1, real2))
                    val avgPost = FaceClusteringEngine.averageNormalizedEmbeddings(listOf(post1, post2))
                    if (avgReal.size == SemanticEmbeddingCodec.EMBEDDING_DIM &&
                        avgPost.size == SemanticEmbeddingCodec.EMBEDDING_DIM
                    ) {
                        cachedRealFacePromptVec = avgReal
                        cachedPosterPromptVec = avgPost
                    }
                }
            }
            if (cachedBackOfHeadHairPromptVec == null) {
                val h1 = encodeText("the back of a person's head showing only hair with no face visible")
                val h2 = encodeText("blurry hair, clothing, or neck with no eyes or face")
                if (h1 != null && h2 != null) {
                    val avg = FaceClusteringEngine.averageNormalizedEmbeddings(listOf(h1, h2))
                    if (avg.size == SemanticEmbeddingCodec.EMBEDDING_DIM) {
                        cachedBackOfHeadHairPromptVec = avg
                    }
                }
            }
            if (cachedDollStatuePromptVec == null) {
                val d1 = encodeText("a plastic baby doll, porcelain doll, or toy figurine")
                val d2 = encodeText("a store mannequin, statue, bust, or wax figure")
                if (d1 != null && d2 != null) {
                    val avg = FaceClusteringEngine.averageNormalizedEmbeddings(listOf(d1, d2))
                    if (avg.size == SemanticEmbeddingCodec.EMBEDDING_DIM) {
                        cachedDollStatuePromptVec = avg
                    }
                }
            }
        } finally {
            releaseTextEncoder()
        }
    }

    private fun encodeFaceContextCropFloat(
        source: Bitmap,
        faceBox: PersonMemoryEngine.FaceBox,
        padHalfMultiplier: Float
    ): FloatArray? = synchronized(visionLock) {
        val sess = ensureVisionSession() ?: return null
        val imgW = source.width
        val imgH = source.height
        if (imgW < 32 || imgH < 32) return null
        val bw = faceBox.width * imgW
        val bh = faceBox.height * imgH
        val cx = faceBox.centerX * imgW
        val cy = faceBox.centerY * imgH
        val half = maxOf(bw, bh) * padHalfMultiplier
        val left = (cx - half).toInt().coerceIn(0, imgW - 2)
        val top = (cy - half).toInt().coerceIn(0, imgH - 2)
        val right = (cx + half).toInt().coerceIn(left + 2, imgW)
        val bottom = (cy + half).toInt().coerceIn(top + 2, imgH)
        return try {
            val work = visionBuffers ?: VisionBuffers().also { visionBuffers = it }
            val srcRect = Rect(left, top, right, bottom)
            Canvas(work.bitmap).drawBitmap(source, srcRect, work.dstRect, work.paint)
            work.bitmap.getPixels(work.pixels, 0, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE)

            val plane = IMAGE_SIZE * IMAGE_SIZE
            val inv255 = 1f / 255f
            for (i in work.pixels.indices) {
                val rgb = work.pixels[i]
                work.channels.put(i, ((rgb ushr 16) and 0xFF) * inv255)
                work.channels.put(i + plane, ((rgb ushr 8) and 0xFF) * inv255)
                work.channels.put(i + 2 * plane, (rgb and 0xFF) * inv255)
            }
            work.channels.rewind()

            OnnxTensor.createTensor(
                env,
                work.channels,
                longArrayOf(1L, 3L, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
            ).use { tensor ->
                sess.run(mapOf(visionInputName to tensor)).use { result ->
                    val outTensor = result.firstOrNull()?.value as? OnnxTensor ?: return null
                    val fb = outTensor.floatBuffer
                    if (fb.remaining() < SemanticEmbeddingCodec.EMBEDDING_DIM) return null
                    val vec = FloatArray(SemanticEmbeddingCodec.EMBEDDING_DIM)
                    fb.get(vec)
                    FaceClusteringEngine.l2Normalize(vec).takeIf { it.size == SemanticEmbeddingCodec.EMBEDDING_DIM }
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "MobileCLIP crop verification OOM", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "MobileCLIP crop verification error", e)
            null
        }
    }

    fun releaseTextEncoder() {
        synchronized(textLock) {
            runCatching { textSession?.close() }
            textSession = null
            tokenizer = null
            textUnavailable = false
        }
    }

    fun releaseVisionEncoder() {
        synchronized(visionLock) {
            runCatching { visionSession?.close() }
            visionSession = null
            visionUnavailable = false
            visionBuffers?.bitmap?.recycle()
            visionBuffers = null
        }
    }

    fun close() {
        releaseVisionEncoder()
        releaseTextEncoder()
    }

    companion object {
        private const val TAG = "SemanticSearch"
        private const val IMAGE_SIZE = 256
        const val VISION_MODEL_ASSET_NAME = "mobileclip_s0_vision.onnx"
        const val TEXT_MODEL_ASSET_NAME = "mobileclip_s0_text_int8.onnx"
        const val TOKENIZER_ASSET_NAME = "mobileclip_bpe.txt.gz"
    }
}
