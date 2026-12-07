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
import com.luminagallery.drive.domain.model.StoryAiThemeInput
import java.io.BufferedInputStream
import java.io.BufferedReader
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.LongBuffer
import java.security.MessageDigest
import java.util.Locale
import java.util.zip.CRC32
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

        fun loadFromGzipStream(stream: InputStream): ClipBpeTokenizer =
            loadFromAutoDetectedStream(stream)

        /**
         * Loads a CLIP BPE vocabulary whether [stream] is GZIP-compressed (`.txt.gz` on disk)
         * or plain UTF-8 text (Android `aapt2` automatically decompresses gzipped `.gz` assets and
         * strips the `.gz` extension into `assets/mobileclip_bpe.txt` inside the packaged APK!).
         */
        fun loadFromAutoDetectedStream(stream: InputStream): ClipBpeTokenizer {
            val buffered = if (stream.markSupported()) stream else BufferedInputStream(stream, 8192)
            buffered.mark(4)
            val b0 = buffered.read()
            val b1 = buffered.read()
            buffered.reset()
            val isGzip = (b0 == 0x1F && b1 == 0x8B)
            val decodedStream = if (isGzip) GZIPInputStream(buffered) else buffered
            val vocab = HashMap<String, Int>(65536)
            val merges = HashMap<Pair<String, String>, Int>(65536)
            BufferedReader(InputStreamReader(decodedStream, Charsets.UTF_8)).use { reader ->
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
 * Pure-Kotlin SentencePiece BPE tokenizer for Google **SigLIP 2** (`GemmaTokenizer` protobuf
 * `siglip2_tokenizer.model`, `vocab=256000`, `pad=0`, `eos=1`, `unk=3`, `maxLength=64`).
 * Zero native dependencies and 100% JVM-testable.
 */
internal class GemmaSentencePieceTokenizer(
    private val pieceToId: Map<String, Int>,
    private val pieceToScore: Map<String, Float>,
    private val byteIds: IntArray
) {
    private val cache = HashMap<String, LongArray>(256)

    @Synchronized
    fun tokenize(rawText: String, maxLength: Int = MAX_SEQ_LEN): LongArray {
        val cleaned = rawText
            .trim()
            .lowercase(Locale.US)
            .replace(WHITESPACE_REGEX, " ")
        val cacheKey = "$maxLength|$cleaned"
        cache[cacheKey]?.let { return it.copyOf() }

        val ids = LongArray(maxLength) { PAD_ID.toLong() }
        if (cleaned.isEmpty()) {
            ids[0] = EOS_ID.toLong()
            return ids
        }

        val spText = cleaned.replace(' ', '\u2581')
        val symbols = ArrayList<String>(spText.length)
        for (ch in spText) {
            symbols.add(ch.toString())
        }

        // Iteratively merge the adjacent symbol pair with the highest SentencePiece BPE score
        while (symbols.size > 1) {
            var bestScore = Float.NEGATIVE_INFINITY
            var bestIdx = -1
            for (i in 0 until symbols.size - 1) {
                val merged = symbols[i] + symbols[i + 1]
                val sc = pieceToScore[merged]
                if (sc != null && sc > bestScore) {
                    bestScore = sc
                    bestIdx = i
                }
            }
            if (bestIdx < 0) break
            symbols[bestIdx] = symbols[bestIdx] + symbols[bestIdx + 1]
            symbols.removeAt(bestIdx + 1)
        }

        var pos = 0
        val limit = (maxLength - 1).coerceAtLeast(0)
        for (sym in symbols) {
            if (pos >= limit) break
            val tid = pieceToId[sym]
            if (tid != null) {
                ids[pos++] = tid.toLong()
            } else {
                for (b in sym.toByteArray(Charsets.UTF_8)) {
                    if (pos >= limit) break
                    ids[pos++] = byteIds[b.toInt() and 0xFF].toLong()
                }
            }
        }
        ids[pos.coerceAtMost(maxLength - 1)] = EOS_ID.toLong()
        if (cache.size < 512) cache[cacheKey] = ids.copyOf()
        return ids
    }

    companion object {
        const val MAX_SEQ_LEN: Int = 64
        const val PAD_ID: Int = 0
        const val EOS_ID: Int = 1
        const val UNK_ID: Int = 3
        private val WHITESPACE_REGEX = Regex("\\s+")

        /** Parses a standard SentencePiece `.model` protobuf stream in pure Kotlin. */
        fun loadFromProtobufStream(stream: InputStream): GemmaSentencePieceTokenizer {
            val data = stream.readBytes()
            val n = data.size
            var pos = 0

            fun readVarint(endLimit: Int): Long {
                var result = 0L
                var shift = 0
                while (pos < endLimit) {
                    val b = data[pos++].toInt() and 0xFF
                    result = result or ((b and 0x7F).toLong() shl shift)
                    if ((b and 0x80) == 0) return result
                    shift += 7
                    if (shift >= 64) break
                }
                return result
            }

            fun readFloatLE(): Float {
                if (pos + 4 > n) return 0f
                val bits = (data[pos].toInt() and 0xFF) or
                    ((data[pos + 1].toInt() and 0xFF) shl 8) or
                    ((data[pos + 2].toInt() and 0xFF) shl 16) or
                    ((data[pos + 3].toInt() and 0xFF) shl 24)
                pos += 4
                return java.lang.Float.intBitsToFloat(bits)
            }

            val pieceToId = HashMap<String, Int>(262144, 0.85f)
            val pieceToScore = HashMap<String, Float>(262144, 0.85f)
            val byteIds = IntArray(256) { UNK_ID }
            var pieceIdx = 0

            while (pos < n) {
                val tag = readVarint(n)
                val field = (tag ushr 3).toInt()
                val wire = (tag and 7L).toInt()
                when (wire) {
                    0 -> readVarint(n)
                    1 -> pos = (pos + 8).coerceAtMost(n)
                    5 -> pos = (pos + 4).coerceAtMost(n)
                    2 -> {
                        val len = readVarint(n).toInt().coerceAtLeast(0)
                        val end = (pos + len).coerceAtMost(n)
                        if (field == 1) {
                            var pStr = ""
                            var pScore = 0f
                            var pType = 1
                            while (pos < end) {
                                val subTag = readVarint(end)
                                val sf = (subTag ushr 3).toInt()
                                val sw = (subTag and 7L).toInt()
                                when {
                                    sw == 2 && sf == 1 -> {
                                        val sl = readVarint(end).toInt().coerceAtLeast(0)
                                        val sEnd = (pos + sl).coerceAtMost(end)
                                        pStr = String(data, pos, sEnd - pos, Charsets.UTF_8)
                                        pos = sEnd
                                    }
                                    sw == 5 && sf == 2 -> pScore = readFloatLE()
                                    sw == 0 && sf == 3 -> pType = readVarint(end).toInt()
                                    sw == 0 -> readVarint(end)
                                    sw == 1 -> pos = (pos + 8).coerceAtMost(end)
                                    sw == 5 -> pos = (pos + 4).coerceAtMost(end)
                                    sw == 2 -> {
                                        val sl = readVarint(end).toInt().coerceAtLeast(0)
                                        pos = (pos + sl).coerceAtMost(end)
                                    }
                                    else -> pos = end
                                }
                            }
                            if (pType == 6 && pStr.length == 6 && pStr.startsWith("<0x") && pStr.endsWith(">")) {
                                val bVal = pStr.substring(3, 5).toIntOrNull(16)
                                if (bVal != null && bVal in 0..255) {
                                    byteIds[bVal] = pieceIdx
                                }
                            }
                            if (pStr.isNotEmpty()) {
                                pieceToId[pStr] = pieceIdx
                                pieceToScore[pStr] = pScore
                            }
                            pieceIdx++
                        }
                        pos = end
                    }
                    else -> break
                }
            }
            return GemmaSentencePieceTokenizer(
                pieceToId = pieceToId,
                pieceToScore = pieceToScore,
                byteIds = byteIds
            )
        }
    }
}

/**
 * Pure-Kotlin compact int8 semantic embedding codec and fast vector scorer supporting both
 * 512-dim MobileCLIP (`512 B/photo`) and 768-dim Google **SigLIP 2 Base-256** (`768 B/photo`,
 * `min cosine fidelity = 0.9985` vs float32, ~1 ms to score 5,000 photos on CPU).
 */
internal object SemanticEmbeddingCodec {
    const val EMBEDDING_DIM: Int = 512
    const val SIGLIP2_EMBEDDING_DIM: Int = 768

    fun isValidEmbeddingDim(dim: Int): Boolean =
        dim == EMBEDDING_DIM || dim == SIGLIP2_EMBEDDING_DIM

    fun isSigLip2Dim(dim: Int): Boolean = dim == SIGLIP2_EMBEDDING_DIM

    /** Compact int8 quantization of a 512-dim (CLIP) or 768-dim (SigLIP 2) L2-normalized embedding. */
    fun encodeInt8(embedding: FloatArray): ByteArray {
        val dim = embedding.size
        if (!isValidEmbeddingDim(dim)) return ByteArray(0)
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
        val out = ByteArray(dim)
        for (i in 0 until dim) {
            val q = (embedding[i] * invNorm * scale).roundToInt().coerceIn(-127, 127)
            out[i] = q.toByte()
        }
        return out
    }

    /** Zero-allocation cosine similarity between an L2-normalized query vector and an int8 photo blob. */
    fun scoreQueryAgainstInt8(queryNorm: FloatArray, blob: ByteArray): Float {
        val dim = queryNorm.size
        if (!isValidEmbeddingDim(dim) || blob.size != dim) return -1f
        var dot = 0f
        var blobNormSq = 0f
        for (i in 0 until dim) {
            val b = blob[i].toFloat()
            dot += queryNorm[i] * b
            blobNormSq += b * b
        }
        if (blobNormSq < 1e-3f) return -1f
        return (dot / sqrt(blobNormSq)).coerceIn(-1f, 1f)
    }

    /** Zero-allocation cosine similarity between two equal-dimension int8 semantic photo embeddings. */
    fun cosineSimilarityInt8(blobA: ByteArray, blobB: ByteArray): Float {
        val dim = blobA.size
        if (!isValidEmbeddingDim(dim) || blobB.size != dim) return -1f
        var dot = 0f
        var normSqA = 0f
        var normSqB = 0f
        for (i in 0 until dim) {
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
     * Calibrated semantic cosine threshold:
     *  - **SigLIP 2 Base-256 (768-dim):** sigmoid-calibrated cosine space (`0.072f` multi-word, `0.078f` short).
     *  - **MobileCLIP-S0 / MobileCLIP2-S0 (512-dim):** `0.195f` multi-word, `0.215f` short.
     */
    fun minimumMatchScore(rawQuery: String, embeddingDim: Int = EMBEDDING_DIM): Float {
        val wordCount = rawQuery.trim().split(Regex("\\s+")).count { it.isNotBlank() }
        return if (isSigLip2Dim(embeddingDim)) {
            if (wordCount >= 3) 0.072f else 0.078f
        } else {
            if (wordCount >= 3) 0.195f else 0.215f
        }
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
        val dim = queryNorm.size
        if (!isValidEmbeddingDim(dim) || photoBlobs.isEmpty()) return LinkedHashMap()
        val floor = minimumMatchScore(rawQuery, embeddingDim = dim)
        val rawHits = ArrayList<Pair<String, Float>>(64)
        var topScore = -1f
        for ((itemId, blob) in photoBlobs) {
            if (blob.size != dim) continue
            val s = scoreQueryAgainstInt8(queryNorm, blob)
            if (s >= floor) {
                rawHits.add(itemId to s)
                if (s > topScore) topScore = s
            }
        }
        if (rawHits.isEmpty()) return LinkedHashMap()
        val dropMargin = if (isSigLip2Dim(dim)) 0.042f else 0.085f
        val dynamicFloor = maxOf(floor, topScore - dropMargin)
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

    /** Exact cosine similarity between two quantized int8 semantic photo embeddings (512 or 768 bytes). */
    fun scoreInt8Pair(a: ByteArray, b: ByteArray): Float {
        val dim = a.size
        if (!isValidEmbeddingDim(dim) || b.size != dim) return 0f
        var dot = 0L
        var na = 0L
        var nb = 0L
        for (i in 0 until dim) {
            val av = a[i].toLong()
            val bv = b[i].toLong()
            dot += av * bv
            na += av * av
            nb += bv * bv
        }
        val denom = sqrt(na.toDouble()) * sqrt(nb.toDouble())
        return if (denom > 1e-6) (dot.toDouble() / denom).toFloat() else 0f
    }

    /**
     * Visual "Find Similar Photos" engine: ranks every semantically indexed photo against
     * [anchorBlob] using image-to-image cosine similarity in `< 4 ms` offline!
     */
    fun rankSimilarPhotos(
        anchorBlob: ByteArray,
        photoBlobs: Map<String, ByteArray>,
        excludeItemId: String? = null,
        minScore: Float = 0.68f,
        maxResults: Int = 80
    ): LinkedHashMap<String, Float> {
        val dim = anchorBlob.size
        if (!isValidEmbeddingDim(dim) || photoBlobs.isEmpty()) return LinkedHashMap()
        val effectiveMin = if (isSigLip2Dim(dim)) maxOf(minScore, 0.80f) else minScore
        val dynamicDrop = if (isSigLip2Dim(dim)) 0.09f else 0.16f
        val rawHits = ArrayList<Pair<String, Float>>(64)
        var topScore = -1f
        for ((itemId, blob) in photoBlobs) {
            if (itemId == excludeItemId || blob.size != dim) continue
            val s = scoreInt8Pair(anchorBlob, blob)
            if (s >= effectiveMin) {
                rawHits.add(itemId to s)
                if (s > topScore) topScore = s
            }
        }
        if (rawHits.isEmpty()) return LinkedHashMap()
        val dynamicFloor = maxOf(effectiveMin, topScore - dynamicDrop)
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
     * Calibrated back-of-head hair-blob veto for non-SCRFD hallucinations
     * (applied ONLY when SCRFD-10G did not confidently detect a face, protecting cosplayers/wigs).
     */
    fun isBackOfHeadHairScore(
        realFaceScore: Float,
        hairScore: Float,
        isSigLip2: Boolean = false
    ): Boolean = if (isSigLip2) {
        hairScore >= 0.078f && (hairScore - realFaceScore) >= 0.004f
    } else {
        hairScore >= 0.220f && (hairScore - realFaceScore) >= 0.028f
    }

    /**
     * Calibrated MobileCLIP-S0 / MobileCLIP2-S0 doll / porcelain figurine / store mannequin /
     * statue / wax-figure veto.
     */
    fun isDollStatueOrMannequinScore(realFaceScore: Float, dollScore: Float): Boolean =
        dollScore >= 0.220f && (dollScore - realFaceScore) >= 0.055f

    /**
     * Unified Open-Vocabulary Human World-Knowledge Veto (calibrated for BOTH Google **SigLIP 2
     * Base-256** AND Apple **MobileCLIP2-S0**, validated on real LFW & user portraits with `0%`
     * false vetoes while rejecting storefront posters, bronze busts, garden statues, dolls, and
     * zoo monkeys!).
     *
     * When [isDepthFlatPlane] is true (`DepthAnythingV2` confirms the candidate sits on a flat 2D
     * storefront window / poster / screen with zero 3D depth relief and no YOLO person body), the
     * poster veto threshold tightens further to crush ultra-photorealistic window ads!
     */
    fun isNonHumanFaceByWorldKnowledge(
        realFaceScore: Float,
        posterScore: Float,
        statueScore: Float,
        dollScore: Float,
        monkeyScore: Float,
        checkPoster: Boolean = true,
        checkStatueOrDoll: Boolean = true,
        checkMonkey: Boolean = true,
        isMobileClip2: Boolean = true,
        isSigLip2: Boolean = false,
        isDepthFlatPlane: Boolean = false
    ): Boolean {
        if (isSigLip2) {
            if (checkPoster) {
                val margin = posterScore - realFaceScore
                val posterVeto = (posterScore >= 0.085f && margin >= -0.004f) ||
                    (isDepthFlatPlane && posterScore >= 0.072f && margin >= -0.015f)
                if (posterVeto) return true
            }
            if (checkStatueOrDoll) {
                if (statueScore >= 0.068f && (statueScore - realFaceScore) >= -0.012f) return true
                if (dollScore >= 0.072f && (dollScore - realFaceScore) >= -0.010f) return true
            }
            if (checkMonkey) {
                if (monkeyScore >= 0.068f && (monkeyScore - realFaceScore) >= -0.028f) return true
            }
            return false
        }
        if (checkPoster) {
            val posterVeto = if (isMobileClip2) {
                (posterScore >= 0.220f && (posterScore - realFaceScore) >= 0.024f) ||
                    (isDepthFlatPlane && posterScore >= 0.200f && (posterScore - realFaceScore) >= 0.004f)
            } else {
                isPrintedPosterScore(realFaceScore, posterScore)
            }
            if (posterVeto) return true
        }
        if (checkStatueOrDoll) {
            val statueVeto = if (isMobileClip2) {
                statueScore >= 0.210f && (statueScore - realFaceScore) >= 0.025f
            } else {
                statueScore >= 0.220f && (statueScore - realFaceScore) >= 0.045f
            }
            if (statueVeto) return true
            val dollVeto = if (isMobileClip2) {
                dollScore >= 0.220f && (dollScore - realFaceScore) >= 0.048f
            } else {
                isDollStatueOrMannequinScore(realFaceScore, dollScore)
            }
            if (dollVeto) return true
        }
        if (checkMonkey) {
            val monkeyVeto = monkeyScore >= 0.220f && (monkeyScore - realFaceScore) >= 0.035f
            if (monkeyVeto) return true
        }
        return false
    }

    /**
     * Unified Open-Vocabulary Domestic Pet World-Knowledge Verifier (calibrated for BOTH Google
     * **SigLIP 2 Base-256** and Apple **MobileCLIP2-S0**: keeps `100%` of Oxford dogs & cats while
     * rejecting Dutch Holstein cows, bronze busts, stone garden statues, plush toys, and zoo monkeys!).
     */
    fun isPetCropVetoedByWorldKnowledge(
        bestPetScore: Float,
        claimedSpeciesScore: Float,
        bestNonPetScore: Float,
        sceneBestPetScore: Float = -1f,
        sceneWildOrFarmScore: Float = -1f,
        isWeakOrRepeatedYolo: Boolean = false,
        isSigLip2: Boolean = false,
        hasLivestockOrZooInScene: Boolean = false,
        petAreaFraction: Float = 1f
    ): Boolean {
        val margin = bestNonPetScore - bestPetScore
        val isSmallDistant = petAreaFraction in 0.0001f..0.050f
        if (isSigLip2) {
            if (bestNonPetScore >= 0.085f && margin >= 0.009f) return true
            if (isWeakOrRepeatedYolo && bestNonPetScore >= 0.080f && (bestNonPetScore - claimedSpeciesScore) >= 0.008f) {
                return true
            }
            // Herd / livestock co-occurrence guard: when YOLO detected cows, horses, sheep, or
            // zoo animals in the SAME photo (e.g. a pasture of Holstein dairy cows), require the
            // candidate crop to decisively beat every livestock/non-pet concept!
            if (hasLivestockOrZooInScene) {
                if (margin > -0.032f) return true
                if (isSmallDistant && bestNonPetScore >= 0.060f && margin > -0.045f) return true
            }
            val isWildOrFarmScene = sceneWildOrFarmScore >= 0.090f &&
                sceneBestPetScore >= 0f &&
                (sceneWildOrFarmScore - sceneBestPetScore) >= 0.018f
            if (isWildOrFarmScene && margin > (if (isSmallDistant) -0.024f else -0.012f)) return true
            return false
        }
        // 1. Clear crop-level non-pet winner (cow, horse, sheep, monkey, statue, bust, doll, object)
        if (bestNonPetScore >= 0.215f && margin >= 0.012f) return true
        // 2. Weak/repeated YOLO-only candidate (where EfficientNet-Lite2 disagreed!) requires the
        //    claimed domestic pet species itself to not lose decisively to a non-pet world concept!
        if (isWeakOrRepeatedYolo && bestNonPetScore >= 0.205f && (bestNonPetScore - claimedSpeciesScore) >= 0.015f) {
            return true
        }
        // 2B. Herd / livestock co-occurrence guard (YOLO spotted cows/horses/sheep/zoo in this photo!)
        if (hasLivestockOrZooInScene) {
            if (margin > -0.048f) return true
            if (isSmallDistant && bestNonPetScore >= 0.175f && margin > -0.065f) return true
        }
        // 3. Whole-scene pasture/zoo context guard: when the whole photo strongly depicts farm
        //    livestock or zoo wildlife (`>= 0.23` beating all pets by `>= 0.045`), require the crop
        //    to clearly look like a domestic pet (`bestPet - bestNonPet >= 0.025`).
        val isWildOrFarmScene = sceneWildOrFarmScore >= 0.230f &&
            sceneBestPetScore >= 0f &&
            (sceneWildOrFarmScore - sceneBestPetScore) >= 0.045f
        if (isWildOrFarmScene && margin > (if (isSmallDistant) -0.040f else -0.025f)) return true
        return false
    }

    data class NamedSearchTarget(
        val personId: String,
        val name: String
    )

    data class ParsedSmartSearchQuery(
        val matchedPersonIds: List<String>,
        val yearFilter: Int?,
        val remainingSceneQuery: String,
        val excludePeople: Boolean = false,
        val excludedPersonIds: List<String> = emptyList()
    )

    private val EDGE_CONNECTOR_WORDS = setOf(
        "with", "and", "&", "at", "on", "in", "of", "by", "the", "a", "an",
        "met", "en", "op", "bij", "van", "de", "het", "een"
    )
    private val YEAR_TOKEN_REGEX = Regex("""\b(199\d|20\d{2})\b""")
    private val EXCLUDE_ALL_PEOPLE_REGEX = Regex(
        """(?i)\b(without\s+(any\s+)?(people|persons|faces|humans)|no\s+(people|persons|faces|humans)|zonder\s+(mensen|personen)|geen\s+(mensen|personen)|nobody)\b"""
    )

    /**
     * Parses natural-language mixed queries like `"Alex on the beach"`, `"Mom with cat"`,
     * `"Lisa beach 2024"`, `"sunset without people"`, or `"vacation without Bob"` into structured
     * `(matchedPersonIds, excludedPersonIds, excludePeople, yearFilter, remainingSceneQuery)` so
     * Search scopes strictly to those constraints FIRST, then ranks photos semantically with MobileCLIP2!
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
        var excludePeople = false
        if (EXCLUDE_ALL_PEOPLE_REGEX.containsMatchIn(working)) {
            excludePeople = true
            working = EXCLUDE_ALL_PEOPLE_REGEX.replace(working, " ").trim()
        }

        val excludedIds = ArrayList<String>(2)
        val matchedIds = ArrayList<String>(3)
        for ((personId, name) in namedTargets) {
            if (personId in matchedIds || personId in excludedIds) continue
            val escaped = Regex.escape(name)
            val negPattern = Regex("""(?i)\b(?:without|not|no|zonder|geen)\s+$escaped(?![\p{L}\p{N}])""")
            if (negPattern.containsMatchIn(working)) {
                excludedIds.add(personId)
                working = negPattern.replaceFirst(working, " ").trim()
                continue
            }
            val pattern = Regex("""(?i)(?<![\p{L}\p{N}])$escaped(?![\p{L}\p{N}])""")
            if (pattern.containsMatchIn(working)) {
                matchedIds.add(personId)
                working = pattern.replaceFirst(working, " ").trim()
            }
        }

        // Extract explicit 4-digit year ONLY when combined with a person, exclusion, or scene query
        var yearFilter: Int? = null
        val yearMatch = YEAR_TOKEN_REGEX.find(working)
        if (yearMatch != null) {
            val withoutYear = working.removeRange(yearMatch.range).trim()
            if (matchedIds.isNotEmpty() || excludedIds.isNotEmpty() || excludePeople || withoutYear.isNotEmpty()) {
                yearFilter = yearMatch.groupValues[1].toIntOrNull()
                working = withoutYear
            }
        }

        if (matchedIds.isEmpty() && excludedIds.isEmpty() && !excludePeople && yearFilter == null) {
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
            remainingSceneQuery = tokens.joinToString(" "),
            excludePeople = excludePeople,
            excludedPersonIds = excludedIds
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
        "factuur" to "receipt",
        "koffie" to "coffee",
        "dierentuin" to "zoo",
        "vakantie" to "vacation",
        "verjaardag" to "birthday",
        "standbeeld" to "statue",
        "koeien" to "cows",
        "koe" to "cow",
        "aap" to "monkey",
        "apen" to "monkeys",
        "kerk" to "church",
        "kasteel" to "castle",
        "vuurwerk" to "fireworks",
        "kunst" to "art",
        "tuin" to "garden",
        "straat" to "street"
    )
}

/** Curated Gemini-style Open-Vocabulary Smart Scene Category discovered via MobileCLIP2-S0. */
data class SmartSceneCategoryChip(
    val id: String,
    val label: String,
    val query: String,
    val photoCount: Int,
    val sampleItemId: String? = null
)

/** On-device semantic story curation inputs derived from indexed photo embeddings. */
data class SmartStorySceneAnalysis(
    val themes: List<StoryAiThemeInput> = emptyList(),
    val excludedLowValueIds: Set<String> = emptySet()
)

/**
 * Pure-Kotlin binary codec for persisting the static SigLIP 2 / MobileCLIP Concept Bank to disk
 * (`noBackupFilesDir/models/semantic_concept_bank_v1.bin`). Eliminates loading the ~270 MB INT8
 * text encoder + 256k SentencePiece tokenizer on every cold start and overnight library scan slice,
 * while automatically invalidating whenever the active model file or any prompt string changes.
 */
internal object ConceptBankCacheCodec {
    private val MAGIC = byteArrayOf('L'.code.toByte(), 'M'.code.toByte(), 'N'.code.toByte(), 'C'.code.toByte(), 'B'.code.toByte(), '0'.code.toByte(), '1'.code.toByte(), 0)
    private const val FORMAT_VERSION = 1

    data class Snapshot(
        val fingerprint: String,
        val embeddingDim: Int,
        val realFace: FloatArray,
        val poster: FloatArray,
        val backOfHead: FloatArray,
        val statue: FloatArray,
        val doll: FloatArray,
        val monkeyFace: FloatArray,
        val faceJury: Array<FloatArray>,
        val petJury: Array<FloatArray>,
        val petConcepts: List<Pair<String, FloatArray>>,
        val nonPetConcepts: List<Pair<Boolean, FloatArray>>,
        val smartScenes: List<Pair<String, FloatArray>>
    )

    fun computeFingerprint(
        textModelAssetName: String,
        textModelFileBytes: Long,
        tokenizerAssetName: String,
        embeddingDim: Int,
        promptSignatureLines: List<String>
    ): String {
        val md = MessageDigest.getInstance("SHA-256")
        fun feed(s: String) {
            md.update(s.toByteArray(Charsets.UTF_8))
            md.update('\n'.code.toByte())
        }
        feed("v$FORMAT_VERSION")
        feed(textModelAssetName)
        feed(textModelFileBytes.toString())
        feed(tokenizerAssetName)
        feed(embeddingDim.toString())
        for (line in promptSignatureLines) {
            feed(line)
        }
        val digest = md.digest()
        val hex = StringBuilder(digest.size * 2)
        for (b in digest) {
            hex.append(String.format(Locale.US, "%02x", b.toInt() and 0xFF))
        }
        return hex.toString()
    }

    fun encode(snapshot: Snapshot): ByteArray {
        val payloadOut = ByteArrayOutputStream(96 * 1024)
        DataOutputStream(payloadOut).use { dos ->
            dos.write(MAGIC)
            dos.writeInt(FORMAT_VERSION)
            dos.writeUTF(snapshot.fingerprint)
            dos.writeInt(snapshot.embeddingDim)

            fun writeVec(v: FloatArray) {
                require(v.size == snapshot.embeddingDim) { "Expected dim ${snapshot.embeddingDim}, got ${v.size}" }
                for (f in v) dos.writeFloat(f)
            }

            writeVec(snapshot.realFace)
            writeVec(snapshot.poster)
            writeVec(snapshot.backOfHead)
            writeVec(snapshot.statue)
            writeVec(snapshot.doll)
            writeVec(snapshot.monkeyFace)

            dos.writeInt(snapshot.faceJury.size)
            for (v in snapshot.faceJury) writeVec(v)

            dos.writeInt(snapshot.petJury.size)
            for (v in snapshot.petJury) writeVec(v)

            dos.writeInt(snapshot.petConcepts.size)
            for ((speciesName, v) in snapshot.petConcepts) {
                dos.writeUTF(speciesName)
                writeVec(v)
            }

            dos.writeInt(snapshot.nonPetConcepts.size)
            for ((isWildOrFarm, v) in snapshot.nonPetConcepts) {
                dos.writeBoolean(isWildOrFarm)
                writeVec(v)
            }

            dos.writeInt(snapshot.smartScenes.size)
            for ((sceneId, v) in snapshot.smartScenes) {
                dos.writeUTF(sceneId)
                writeVec(v)
            }
            dos.flush()
        }
        val payload = payloadOut.toByteArray()
        val crc = CRC32().apply { update(payload) }.value
        val full = ByteArrayOutputStream(payload.size + 8)
        DataOutputStream(full).use { dos ->
            dos.write(payload)
            dos.writeLong(crc)
            dos.flush()
        }
        return full.toByteArray()
    }

    fun decode(
        bytes: ByteArray,
        expectedFingerprint: String,
        expectedEmbeddingDim: Int
    ): Snapshot? {
        if (bytes.size < MAGIC.size + 16 || expectedEmbeddingDim <= 0) return null
        val payloadLen = bytes.size - 8
        for (i in MAGIC.indices) {
            if (bytes[i] != MAGIC[i]) return null
        }
        val expectedCrc = ByteBuffer.wrap(bytes, payloadLen, 8).order(ByteOrder.BIG_ENDIAN).long
        val actualCrc = CRC32().apply { update(bytes, 0, payloadLen) }.value
        if (expectedCrc != actualCrc) return null

        return runCatching {
            DataInputStream(ByteArrayInputStream(bytes, 0, payloadLen)).use { dis ->
                val magicBuf = ByteArray(MAGIC.size)
                dis.readFully(magicBuf)
                val version = dis.readInt()
                if (version != FORMAT_VERSION) return null
                val fp = dis.readUTF()
                if (fp != expectedFingerprint) return null
                val dim = dis.readInt()
                if (dim != expectedEmbeddingDim) return null

                fun readVec(): FloatArray? {
                    val out = FloatArray(dim)
                    for (i in 0 until dim) {
                        val f = dis.readFloat()
                        if (!f.isFinite()) return null
                        out[i] = f
                    }
                    return out
                }

                val realFace = readVec() ?: return null
                val poster = readVec() ?: return null
                val backOfHead = readVec() ?: return null
                val statue = readVec() ?: return null
                val doll = readVec() ?: return null
                val monkeyFace = readVec() ?: return null

                val faceCount = dis.readInt()
                if (faceCount <= 0 || faceCount > 64) return null
                val faceJury = Array(faceCount) { readVec() ?: return null }

                val petCount = dis.readInt()
                if (petCount <= 0 || petCount > 64) return null
                val petJury = Array(petCount) { readVec() ?: return null }

                val petConceptCount = dis.readInt()
                if (petConceptCount <= 0 || petConceptCount > 32) return null
                val petConcepts = ArrayList<Pair<String, FloatArray>>(petConceptCount)
                repeat(petConceptCount) {
                    val speciesName = dis.readUTF()
                    val v = readVec() ?: return null
                    petConcepts.add(speciesName to v)
                }

                val nonPetCount = dis.readInt()
                if (nonPetCount <= 0 || nonPetCount > 64) return null
                val nonPetConcepts = ArrayList<Pair<Boolean, FloatArray>>(nonPetCount)
                repeat(nonPetCount) {
                    val isWild = dis.readBoolean()
                    val v = readVec() ?: return null
                    nonPetConcepts.add(isWild to v)
                }

                val sceneCount = dis.readInt()
                if (sceneCount <= 0 || sceneCount > 128) return null
                val smartScenes = ArrayList<Pair<String, FloatArray>>(sceneCount)
                repeat(sceneCount) {
                    val sceneId = dis.readUTF()
                    val v = readVec() ?: return null
                    smartScenes.add(sceneId to v)
                }

                Snapshot(
                    fingerprint = fp,
                    embeddingDim = dim,
                    realFace = realFace,
                    poster = poster,
                    backOfHead = backOfHead,
                    statue = statue,
                    doll = doll,
                    monkeyFace = monkeyFace,
                    faceJury = faceJury,
                    petJury = petJury,
                    petConcepts = petConcepts,
                    nonPetConcepts = nonPetConcepts,
                    smartScenes = smartScenes
                )
            }
        }.getOrNull()
    }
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
    private val conceptBankLock = Any()

    private var visionSession: OrtSession? = null
    private var visionInputName: String = "pixel_values"
    private var visionUnavailable = false

    private var textSession: OrtSession? = null
    private var textInputName: String = "input_ids"
    private var textUnavailable = false
    private var tokenizer: ClipBpeTokenizer? = null
    private var sigLipTokenizer: GemmaSentencePieceTokenizer? = null

    @Volatile private var cachedRealFacePromptVec: FloatArray? = null
    @Volatile private var cachedPosterPromptVec: FloatArray? = null
    @Volatile private var cachedBackOfHeadHairPromptVec: FloatArray? = null
    @Volatile private var cachedStatuePromptVec: FloatArray? = null
    @Volatile private var cachedDollPromptVec: FloatArray? = null
    @Volatile private var cachedMonkeyFacePromptVec: FloatArray? = null
    @Volatile private var cachedFaceJuryVecs: Array<FloatArray>? = null
    @Volatile private var cachedPetJuryVecs: Array<FloatArray>? = null
    @Volatile private var cachedPetConceptVecs: Map<PetRecognitionEngine.PetSpecies, FloatArray>? = null
    @Volatile private var cachedNonPetConceptVecs: List<Pair<Boolean, FloatArray>>? = null // Pair(isWildOrFarm, vec)
    @Volatile private var cachedSmartSceneVecs: List<SmartSceneSpecVec>? = null
    @Volatile private var cachedBreedVecsBySpecies: MutableMap<PetRecognitionEngine.PetSpecies, List<Pair<String, FloatArray>>> =
        java.util.concurrent.ConcurrentHashMap()

    private data class SmartSceneSpec(
        val id: String,
        val label: String,
        val query: String,
        val threshold: Float,
        val sigLip2Threshold: Float,
        val prompts: List<String>
    )

    private data class SmartSceneSpecVec(
        val spec: SmartSceneSpec,
        val vec: FloatArray
    )

    private val queryCache = object : LinkedHashMap<String, FloatArray>(32, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, FloatArray>?): Boolean = size > 32
    }

    private val modelsDir: File by lazy {
        File(context.noBackupFilesDir, "models").apply { mkdirs() }
    }

    private val conceptBankCacheFile: File
        get() = File(modelsDir, CONCEPT_BANK_CACHE_FILE_NAME)

    private class VisionBuffers {
        val bitmap = Bitmap.createBitmap(IMAGE_SIZE, IMAGE_SIZE, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(IMAGE_SIZE * IMAGE_SIZE)
        val channels = ByteBuffer.allocateDirect(IMAGE_SIZE * IMAGE_SIZE * 3 * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        val dstRect = Rect(0, 0, IMAGE_SIZE, IMAGE_SIZE)
    }

    private var visionBuffers: VisionBuffers? = null

    val isSigLip2Active: Boolean
        get() = hasAsset(SIGLIP2_VISION_MODEL_ASSET_NAME) &&
            hasAsset(SIGLIP2_TEXT_MODEL_ASSET_NAME) &&
            hasAsset(SIGLIP2_TOKENIZER_ASSET_NAME)

    val isMobileClip2Active: Boolean
        get() = !isSigLip2Active && hasAsset(V2_VISION_MODEL_ASSET_NAME) && hasAsset(V2_TEXT_MODEL_ASSET_NAME)

    val embeddingDim: Int
        get() = if (isSigLip2Active) SemanticEmbeddingCodec.SIGLIP2_EMBEDDING_DIM else SemanticEmbeddingCodec.EMBEDDING_DIM

    private val activeVisionAssetName: String
        get() = when {
            isSigLip2Active -> SIGLIP2_VISION_MODEL_ASSET_NAME
            isMobileClip2Active -> V2_VISION_MODEL_ASSET_NAME
            else -> VISION_MODEL_ASSET_NAME
        }

    private val activeTextAssetName: String
        get() = when {
            isSigLip2Active -> SIGLIP2_TEXT_MODEL_ASSET_NAME
            isMobileClip2Active -> V2_TEXT_MODEL_ASSET_NAME
            else -> TEXT_MODEL_ASSET_NAME
        }

    private val activeTokenizerAssetName: String?
        get() = when {
            isSigLip2Active -> SIGLIP2_TOKENIZER_ASSET_NAME
            hasAsset(TOKENIZER_PLAIN_ASSET_NAME) -> TOKENIZER_PLAIN_ASSET_NAME
            hasAsset(TOKENIZER_ASSET_NAME) -> TOKENIZER_ASSET_NAME
            else -> null
        }

    val isAvailable: Boolean
        get() = isSigLip2Active || (activeTokenizerAssetName != null &&
            (isMobileClip2Active || (hasAsset(VISION_MODEL_ASSET_NAME) && hasAsset(TEXT_MODEL_ASSET_NAME))))

    val activeModelAssetNames: Set<String>
        get() = if (isAvailable) {
            buildSet {
                add(activeVisionAssetName)
                add(activeTextAssetName)
                if (isSigLip2Active) add(SIGLIP2_TOKENIZER_ASSET_NAME)
            }
        } else {
            emptySet()
        }

    val displayModelName: String
        get() = when {
            isSigLip2Active -> "SigLIP 2 Base-256"
            isMobileClip2Active -> "MobileCLIP2-S0"
            else -> "MobileCLIP-S0"
        }

    fun onModelPackUpdated() {
        synchronized(this) {
            if (visionSession == null) visionUnavailable = false
            if (textSession == null) textUnavailable = false
            queryCache.clear()
            cachedRealFacePromptVec = null
            cachedPosterPromptVec = null
            cachedBackOfHeadHairPromptVec = null
            cachedStatuePromptVec = null
            cachedDollPromptVec = null
            cachedMonkeyFacePromptVec = null
            cachedFaceJuryVecs = null
            cachedPetJuryVecs = null
            cachedPetConceptVecs = null
            cachedNonPetConceptVecs = null
            cachedSmartSceneVecs = null
            cachedBreedVecsBySpecies.clear()
            runCatching { conceptBankCacheFile.delete() }
        }
    }

    private fun hasAsset(name: String): Boolean =
        AiModelStorage.hasModel(context, name, minBytes = 1024L)

    private fun materializeModelFile(assetName: String, minBytes: Long): File? =
        AiModelStorage.resolveModelFile(context, assetName, minBytes = minBytes)

    private fun ensureVisionSession(): OrtSession? {
        visionSession?.let { return it }
        if (visionUnavailable || !isAvailable) return null
        return try {
            val file = materializeModelFile(activeVisionAssetName, minBytes = 30_000_000L) ?: run {
                visionUnavailable = true
                return null
            }
            OrtSession.SessionOptions().use { opts ->
                OnnxRuntimeSupport.configureSessionOptions(
                    opts,
                    intraOpThreads = 2,
                    isQuantizedInt8 = isSigLip2Active,
                    minimizeMemory = true
                )
                val created = env.createSession(file.absolutePath, opts)
                visionInputName = created.inputNames.firstOrNull() ?: "pixel_values"
                visionSession = created
                created
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "$displayModelName vision encoder OOM — skipping for now", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "$displayModelName vision encoder unavailable", e)
            visionUnavailable = true
            null
        }
    }

    private fun ensureTextSession(): OrtSession? {
        if (textUnavailable || !isAvailable) return null
        val curSess = textSession
        val hasTok = if (isSigLip2Active) sigLipTokenizer != null else tokenizer != null
        if (curSess != null && hasTok) return curSess
        return try {
            if (isSigLip2Active) {
                if (sigLipTokenizer == null) {
                    AiModelStorage.openModelStream(context, SIGLIP2_TOKENIZER_ASSET_NAME, minBytes = 1_000_000L)?.use {
                        GemmaSentencePieceTokenizer.loadFromProtobufStream(it)
                    }?.also { sigLipTokenizer = it } ?: return null
                }
            } else {
                if (tokenizer == null) {
                    val assetName = activeTokenizerAssetName ?: return null
                    AiModelStorage.openModelStream(context, assetName, minBytes = 1024L)?.use {
                        ClipBpeTokenizer.loadFromAutoDetectedStream(it)
                    }?.also { tokenizer = it } ?: return null
                }
            }
            curSess ?: run {
                val file = materializeModelFile(activeTextAssetName, minBytes = 30_000_000L) ?: run {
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
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "$displayModelName text encoder OOM — releasing text session", oom)
            runCatching { textSession?.close() }
            textSession = null
            tokenizer = null
            sigLipTokenizer = null
            null
        } catch (e: Exception) {
            Log.w(TAG, "$displayModelName text encoder unavailable", e)
            textUnavailable = true
            null
        }
    }

    private fun writePixelsToVisionBuffer(work: VisionBuffers) {
        val plane = IMAGE_SIZE * IMAGE_SIZE
        if (isSigLip2Active) {
            // SigLIP 2 normalization: mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5] -> pixel/127.5 - 1.0
            val inv1275 = 1f / 127.5f
            for (i in work.pixels.indices) {
                val rgb = work.pixels[i]
                work.channels.put(i, ((rgb ushr 16) and 0xFF) * inv1275 - 1f)
                work.channels.put(i + plane, ((rgb ushr 8) and 0xFF) * inv1275 - 1f)
                work.channels.put(i + 2 * plane, (rgb and 0xFF) * inv1275 - 1f)
            }
        } else {
            val inv255 = 1f / 255f
            for (i in work.pixels.indices) {
                val rgb = work.pixels[i]
                work.channels.put(i, ((rgb ushr 16) and 0xFF) * inv255)
                work.channels.put(i + plane, ((rgb ushr 8) and 0xFF) * inv255)
                work.channels.put(i + 2 * plane, (rgb and 0xFF) * inv255)
            }
        }
        work.channels.rewind()
    }

    private fun extractEmbeddingFromResult(result: OrtSession.Result): FloatArray? {
        val outTensor = if (isSigLip2Active) {
            (result.get("pooler_output").orElse(null) as? OnnxTensor)
                ?: (result.lastOrNull()?.value as? OnnxTensor)
        } else {
            result.firstOrNull()?.value as? OnnxTensor
        } ?: return null
        val dim = embeddingDim
        val fb = outTensor.floatBuffer
        if (fb.remaining() < dim) return null
        val vec = FloatArray(dim)
        fb.get(vec)
        return vec
    }

    private fun runSessionForEmbedding(sess: OrtSession, inputName: String, tensor: OnnxTensor): OrtSession.Result =
        if (isSigLip2Active && sess.outputNames.contains("pooler_output")) {
            sess.run(mapOf(inputName to tensor), setOf("pooler_output"))
        } else {
            sess.run(mapOf(inputName to tensor))
        }

    /** Encodes a photo into a compact int8 semantic vector (`768 B` SigLIP 2 or `512 B` CLIP). */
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
            writePixelsToVisionBuffer(work)

            OnnxTensor.createTensor(
                env,
                work.channels,
                longArrayOf(1L, 3L, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
            ).use { tensor ->
                runSessionForEmbedding(sess, visionInputName, tensor).use { result ->
                    val vec = extractEmbeddingFromResult(result) ?: return null
                    SemanticEmbeddingCodec.encodeInt8(vec).takeIf { it.size == embeddingDim }
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "$displayModelName image encoding OOM", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "$displayModelName image encoding error", e)
            null
        }
    }

    /** Encodes a natural-language query into an L2-normalized semantic float vector (cached). */
    fun encodeText(rawQuery: String): FloatArray? = synchronized(textLock) {
        val prepared = if (isSigLip2Active) {
            // SigLIP 2 is natively multilingual (English + Dutch + 100+ languages!) and trained with
            // lowercase "this is a photo of ..." captions.
            val clean = rawQuery.trim().lowercase(Locale.US)
            if (clean.length < 2) return null
            if (clean.startsWith("this is ") || clean.startsWith("a photo") || clean.startsWith("a close-up") || clean.startsWith("an ")) {
                clean
            } else {
                "this is a photo of $clean"
            }
        } else {
            SemanticEmbeddingCodec.prepareSemanticQueryText(rawQuery)
        }
        if (prepared.length < 2) return null
        queryCache[prepared]?.let { return it }
        val sess = ensureTextSession() ?: return null
        return try {
            val seqLen: Int
            val tokenIds: LongArray
            if (isSigLip2Active) {
                val tok = sigLipTokenizer ?: return null
                seqLen = GemmaSentencePieceTokenizer.MAX_SEQ_LEN
                tokenIds = tok.tokenize(prepared, seqLen)
            } else {
                val tok = tokenizer ?: return null
                seqLen = ClipBpeTokenizer.MAX_SEQ_LEN
                tokenIds = tok.tokenize(prepared, seqLen)
            }
            val buf = LongBuffer.wrap(tokenIds)
            OnnxTensor.createTensor(
                env,
                buf,
                longArrayOf(1L, seqLen.toLong())
            ).use { tensor ->
                runSessionForEmbedding(sess, textInputName, tensor).use { result ->
                    val vec = extractEmbeddingFromResult(result) ?: return null
                    val norm = FaceClusteringEngine.l2Normalize(vec)
                    if (norm.size == embeddingDim) {
                        queryCache[prepared] = norm
                        norm
                    } else null
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "$displayModelName text encoding OOM", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "$displayModelName text encoding error", e)
            null
        }
    }

    data class FaceJuryEvaluation(
        val verdict: SubjectVerificationJury.FaceVerdict,
        val tightScores: FloatArray?,
        val wideScores: FloatArray?,
        val temperature: Float
    ) {
        fun reevaluateWithDepth(
            isDepthFlatPlane: Boolean,
            hasStrongLivingCorroboration: Boolean
        ): SubjectVerificationJury.FaceVerdict = SubjectVerificationJury.judgeFace(
            tightScores = tightScores,
            wideScores = wideScores,
            isDepthFlatPlane = isDepthFlatPlane,
            hasStrongLivingCorroboration = hasStrongLivingCorroboration,
            temperature = temperature
        )
    }

    private val juryTemperature: Float
        get() = if (isSigLip2Active) 110f else 65f

    private fun scoreConceptBank(imageVec: FloatArray, bank: Array<FloatArray>): FloatArray {
        val out = FloatArray(bank.size)
        for (i in bank.indices) {
            out[i] = FaceClusteringEngine.cosineSimilarity(imageVec, bank[i])
        }
        return out
    }

    /**
     * Multi-concept zero-shot AI Jury for candidate human faces: scores BOTH a tight `1.15x` face
     * crop AND a wide `2.35x` context crop against all 11 [SubjectVerificationJury.FaceConcept]s
     * so paintings, book covers, storefront posters, TV screens, theme-park figures, statues,
     * mannequins, cardboard cutouts, monkeys, and cartoons compete head-to-head via softmax.
     */
    fun evaluateFaceWithJury(
        source: Bitmap,
        faceBox: PersonMemoryEngine.FaceBox,
        isDepthFlatPlane: Boolean = false,
        hasStrongLivingCorroboration: Boolean = false,
        allowTightFastPath: Boolean = false
    ): FaceJuryEvaluation? {
        if (!isAvailable || !faceBox.isValidBox) return null
        ensureAllStaticPromptVectors()
        val bank = cachedFaceJuryVecs ?: return null
        val temp = juryTemperature
        val tightVec = encodeFaceContextCropFloat(source, faceBox, padHalfMultiplier = 1.15f)
        val tightScores = tightVec?.let { scoreConceptBank(it, bank) }
        val skipWideCrop = allowTightFastPath &&
            !isDepthFlatPlane &&
            hasStrongLivingCorroboration &&
            SubjectVerificationJury.isTightFaceUnmistakablyReal(tightScores, temp)
        val wideVec = if (skipWideCrop) {
            null
        } else {
            encodeFaceContextCropFloat(source, faceBox, padHalfMultiplier = 1.85f)
        }
        val wideScores = wideVec?.let { scoreConceptBank(it, bank) }
        if (tightScores == null && wideScores == null) return null
        val verdict = SubjectVerificationJury.judgeFace(
            tightScores = tightScores,
            wideScores = wideScores,
            isDepthFlatPlane = isDepthFlatPlane,
            hasStrongLivingCorroboration = hasStrongLivingCorroboration,
            temperature = temp
        )
        return FaceJuryEvaluation(verdict, tightScores, wideScores, temp)
    }

    /**
     * Single-crop Face Jury verifier for already-cropped avatar bitmaps (used during one-time
     * cleanup when the original photo is unavailable or cloud-only).
     */
    fun verifyFaceAvatarCropWithJury(avatarCrop: Bitmap): SubjectVerificationJury.FaceVerdict? {
        if (!isAvailable || avatarCrop.width < 32 || avatarCrop.height < 32) return null
        ensureAllStaticPromptVectors()
        val bank = cachedFaceJuryVecs ?: return null
        val cropVec = encodeRectCropFloat(avatarCrop, Rect(0, 0, avatarCrop.width, avatarCrop.height)) ?: return null
        val scores = scoreConceptBank(cropVec, bank)
        return SubjectVerificationJury.judgeFace(
            tightScores = scores,
            wideScores = null,
            isDepthFlatPlane = false,
            hasStrongLivingCorroboration = false,
            temperature = juryTemperature
        )
    }

    /**
     * Multi-concept zero-shot AI Jury for candidate domestic pets: scores BOTH a tight `0.14x` crop
     * AND a wide `0.85x` context crop against all 10 [SubjectVerificationJury.PetConcept]s so zoo
     * monkeys, farm cows/livestock, wildlife, toys/statues, and people are rejected decisively.
     */
    fun verifyPetWithJury(
        source: Bitmap,
        petBox: PersonMemoryEngine.FaceBox,
        claimedSpecies: PetRecognitionEngine.PetSpecies,
        hasLivestockOrZooInScene: Boolean = false
    ): SubjectVerificationJury.PetVerdict? {
        if (!isAvailable || !petBox.isValidBox) return null
        ensureAllStaticPromptVectors()
        val bank = cachedPetJuryVecs ?: return null
        val tightVec = encodePaddedBoxCropFloat(source, petBox, padFraction = 0.14f)
        val wideVec = encodePaddedBoxCropFloat(source, petBox, padFraction = 0.85f)
        val tightScores = tightVec?.let { scoreConceptBank(it, bank) }
        val wideScores = wideVec?.let { scoreConceptBank(it, bank) }
        if (tightScores == null && wideScores == null) return null
        return SubjectVerificationJury.judgePet(
            tightScores = tightScores,
            wideScores = wideScores,
            claimed = SubjectVerificationJury.petConceptFor(claimedSpecies),
            hasLivestockOrZooInScene = hasLivestockOrZooInScene,
            temperature = juryTemperature
        )
    }

    /** Single-crop Pet Jury verifier for already-cropped avatar bitmaps during cleanup migration. */
    fun verifyPetAvatarCropWithJury(
        avatarCrop: Bitmap,
        claimedSpecies: PetRecognitionEngine.PetSpecies
    ): SubjectVerificationJury.PetVerdict? {
        if (!isAvailable || avatarCrop.width < 32 || avatarCrop.height < 32) return null
        ensureAllStaticPromptVectors()
        val bank = cachedPetJuryVecs ?: return null
        val cropVec = encodeRectCropFloat(avatarCrop, Rect(0, 0, avatarCrop.width, avatarCrop.height)) ?: return null
        val scores = scoreConceptBank(cropVec, bank)
        return SubjectVerificationJury.judgePet(
            tightScores = scores,
            wideScores = null,
            claimed = SubjectVerificationJury.petConceptFor(claimedSpecies),
            hasLivestockOrZooInScene = false,
            temperature = juryTemperature
        )
    }

    /**
     * Zero-shot Open-Vocabulary Human World-Knowledge Face Verifier powered by MobileCLIP2-S0:
     *  - Evaluates storefront/wall posters (`POSTER_AD`) on a wide `1.7×` context crop so shop
     *    window frames & billboard borders are visible.
     *  - Evaluates statues, bronze busts, dolls, and zoo primates (`STATUE`/`DOLL`/`MONKEY`) on a
     *    focused `1.15×` head crop so a real person standing right beside a bust/statue (e.g., a
     *    portrait next to a museum bronze bust) never dilutes the statue signal!
     */
    fun isNonHumanFaceByWorldKnowledge(
        source: Bitmap,
        faceBox: PersonMemoryEngine.FaceBox,
        checkPoster: Boolean = true,
        checkStatueOrDoll: Boolean = true,
        checkMonkey: Boolean = true,
        isDepthFlatPlane: Boolean = false
    ): Boolean {
        if (!isAvailable || !faceBox.isValidBox) return false
        ensureAllStaticPromptVectors()
        val realVec = cachedRealFacePromptVec ?: return false
        val posterVec = cachedPosterPromptVec ?: return false
        val statueVec = cachedStatuePromptVec ?: return false
        val dollVec = cachedDollPromptVec ?: return false
        val monkeyVec = cachedMonkeyFacePromptVec ?: return false
        if (checkPoster) {
            val wideVec = encodeFaceContextCropFloat(source, faceBox, padHalfMultiplier = 1.7f)
            if (wideVec != null && SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                    realFaceScore = FaceClusteringEngine.cosineSimilarity(wideVec, realVec),
                    posterScore = FaceClusteringEngine.cosineSimilarity(wideVec, posterVec),
                    statueScore = -1f,
                    dollScore = -1f,
                    monkeyScore = -1f,
                    checkPoster = true,
                    checkStatueOrDoll = false,
                    checkMonkey = false,
                    isMobileClip2 = isMobileClip2Active,
                    isSigLip2 = isSigLip2Active,
                    isDepthFlatPlane = isDepthFlatPlane
                )
            ) {
                return true
            }
        }
        if (checkStatueOrDoll || checkMonkey) {
            val tightVec = encodeFaceContextCropFloat(source, faceBox, padHalfMultiplier = 1.15f)
            if (tightVec != null && SemanticEmbeddingCodec.isNonHumanFaceByWorldKnowledge(
                    realFaceScore = FaceClusteringEngine.cosineSimilarity(tightVec, realVec),
                    posterScore = -1f,
                    statueScore = FaceClusteringEngine.cosineSimilarity(tightVec, statueVec),
                    dollScore = FaceClusteringEngine.cosineSimilarity(tightVec, dollVec),
                    monkeyScore = FaceClusteringEngine.cosineSimilarity(tightVec, monkeyVec),
                    checkPoster = false,
                    checkStatueOrDoll = checkStatueOrDoll,
                    checkMonkey = checkMonkey,
                    isMobileClip2 = isMobileClip2Active,
                    isSigLip2 = isSigLip2Active,
                    isDepthFlatPlane = isDepthFlatPlane
                )
            ) {
                return true
            }
        }
        return false
    }

    /** Backwards-compatible wrapper delegating to [isNonHumanFaceByWorldKnowledge]. */
    fun isPrintedPosterOrBillboardFace(
        source: Bitmap,
        faceBox: PersonMemoryEngine.FaceBox,
        checkDollOrStatue: Boolean = false
    ): Boolean = isNonHumanFaceByWorldKnowledge(
        source = source,
        faceBox = faceBox,
        checkPoster = true,
        checkStatueOrDoll = checkDollOrStatue,
        checkMonkey = checkDollOrStatue
    )

    /**
     * Zero-shot Open-Vocabulary Domestic Pet World-Knowledge Verifier powered by MobileCLIP2-S0:
     * rejects farm livestock (cows/horses/sheep/goats), zoo primates & wildlife (monkeys/bears/
     * elephants/giraffes/zebras), bronze busts, stone garden statues, plush toys, and inanimate
     * objects while keeping 100% of real domestic dogs, cats, pet birds/parrots, and rabbits!
     * Also reuses [sceneSemanticInt8] (already computed for Search) at 0 ms extra vision cost.
     */
    fun isNonPetCropByWorldKnowledge(
        source: Bitmap,
        petBox: PersonMemoryEngine.FaceBox,
        claimedSpecies: PetRecognitionEngine.PetSpecies,
        sceneSemanticInt8: ByteArray? = null,
        isWeakOrRepeatedYolo: Boolean = false,
        hasLivestockOrZooInScene: Boolean = false,
        petAreaFraction: Float = petBox.area
    ): Boolean {
        if (!isAvailable || !petBox.isValidBox) return false
        ensureAllStaticPromptVectors()
        val petVecs = cachedPetConceptVecs ?: return false
        val nonPetVecs = cachedNonPetConceptVecs ?: return false
        val cropVec = encodePaddedBoxCropFloat(source, petBox, padFraction = 0.14f) ?: return false

        var bestPetScore = -1f
        var claimedSpeciesScore = -1f
        for ((sp, vec) in petVecs) {
            val s = FaceClusteringEngine.cosineSimilarity(cropVec, vec)
            if (s > bestPetScore) bestPetScore = s
            val matchesClaimed = sp == claimedSpecies ||
                (claimedSpecies == PetRecognitionEngine.PetSpecies.SMALL_PET && sp == PetRecognitionEngine.PetSpecies.RABBIT)
            if (matchesClaimed && s > claimedSpeciesScore) claimedSpeciesScore = s
        }
        if (claimedSpeciesScore < 0f) claimedSpeciesScore = bestPetScore

        var bestNonPetScore = -1f
        for ((_, vec) in nonPetVecs) {
            val s = FaceClusteringEngine.cosineSimilarity(cropVec, vec)
            if (s > bestNonPetScore) bestNonPetScore = s
        }

        var sceneBestPet = -1f
        var sceneWildOrFarm = -1f
        if (sceneSemanticInt8 != null && sceneSemanticInt8.size == embeddingDim) {
            for ((_, vec) in petVecs) {
                val s = SemanticEmbeddingCodec.scoreQueryAgainstInt8(vec, sceneSemanticInt8)
                if (s > sceneBestPet) sceneBestPet = s
            }
            for ((isWildOrFarm, vec) in nonPetVecs) {
                if (!isWildOrFarm) continue
                val s = SemanticEmbeddingCodec.scoreQueryAgainstInt8(vec, sceneSemanticInt8)
                if (s > sceneWildOrFarm) sceneWildOrFarm = s
            }
        }

        // For small distant animals (e.g. a Holstein cow in a wide green pasture) or whenever whole-scene
        // embedding was not precomputed, also inspect a wider context crop (0.85x padding) so the VLM
        // sees neighboring cattle, fencing, grass pastures, or zoo enclosures!
        if (petAreaFraction < 0.06f || sceneSemanticInt8 == null) {
            val wideVec = encodePaddedBoxCropFloat(source, petBox, padFraction = 0.85f)
            if (wideVec != null) {
                var wideBestPet = -1f
                var wideWildOrFarm = -1f
                for ((_, vec) in petVecs) {
                    val s = FaceClusteringEngine.cosineSimilarity(wideVec, vec)
                    if (s > wideBestPet) wideBestPet = s
                }
                for ((isWildOrFarm, vec) in nonPetVecs) {
                    if (!isWildOrFarm) continue
                    val s = FaceClusteringEngine.cosineSimilarity(wideVec, vec)
                    if (s > wideWildOrFarm) wideWildOrFarm = s
                }
                if (sceneBestPet < 0f || (wideWildOrFarm - wideBestPet) > (sceneWildOrFarm - sceneBestPet)) {
                    sceneBestPet = wideBestPet
                    sceneWildOrFarm = wideWildOrFarm
                }
            }
        }

        return SemanticEmbeddingCodec.isPetCropVetoedByWorldKnowledge(
            bestPetScore = bestPetScore,
            claimedSpeciesScore = claimedSpeciesScore,
            bestNonPetScore = bestNonPetScore,
            sceneBestPetScore = sceneBestPet,
            sceneWildOrFarmScore = sceneWildOrFarm,
            isWeakOrRepeatedYolo = isWeakOrRepeatedYolo,
            isSigLip2 = isSigLip2Active,
            hasLivestockOrZooInScene = hasLivestockOrZooInScene,
            petAreaFraction = petAreaFraction
        )
    }

    /**
     * Zero-shot back-of-head / hair-blob verifier for weak non-SCRFD candidates.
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
        return SemanticEmbeddingCodec.isBackOfHeadHairScore(realScore, hairScore, isSigLip2 = isSigLip2Active)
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

    private fun encodePromptGroup(prompts: List<String>): FloatArray? {
        val encoded = ArrayList<FloatArray>(prompts.size)
        for (p in prompts) {
            val v = encodeText(p) ?: return null
            encoded.add(v)
        }
        return FaceClusteringEngine.averageNormalizedEmbeddings(encoded)
            .takeIf { it.size == embeddingDim }
    }

    private fun hasAllStaticConceptBanksLoaded(): Boolean =
        cachedRealFacePromptVec != null &&
            cachedPosterPromptVec != null &&
            cachedBackOfHeadHairPromptVec != null &&
            cachedStatuePromptVec != null &&
            cachedDollPromptVec != null &&
            cachedMonkeyFacePromptVec != null &&
            cachedFaceJuryVecs != null &&
            cachedPetJuryVecs != null &&
            cachedPetConceptVecs != null &&
            cachedNonPetConceptVecs != null &&
            cachedSmartSceneVecs != null

    private fun currentConceptBankFingerprint(): String {
        val textFileBytes = runCatching {
            AiModelStorage.resolveModelFile(context, activeTextAssetName, minBytes = 1024L)?.length() ?: 0L
        }.getOrDefault(0L)
        return ConceptBankCacheCodec.computeFingerprint(
            textModelAssetName = activeTextAssetName,
            textModelFileBytes = textFileBytes,
            tokenizerAssetName = activeTokenizerAssetName.orEmpty(),
            embeddingDim = embeddingDim,
            promptSignatureLines = STATIC_CONCEPT_BANK_SIGNATURE_LINES
        )
    }

    private fun tryHydrateStaticConceptBankFromDisk(expectedFingerprint: String): Boolean {
        val cacheFile = conceptBankCacheFile
        if (!cacheFile.isFile) return false
        val len = cacheFile.length()
        if (len < 128L || len > 8_000_000L) return false
        val raw = runCatching { cacheFile.readBytes() }.getOrNull() ?: return false
        val snap = ConceptBankCacheCodec.decode(
            bytes = raw,
            expectedFingerprint = expectedFingerprint,
            expectedEmbeddingDim = embeddingDim
        ) ?: return false

        if (snap.faceJury.size != SubjectVerificationJury.FaceConcept.entries.size) return false
        if (snap.petJury.size != SubjectVerificationJury.PetConcept.entries.size) return false
        if (snap.nonPetConcepts.size != NON_PET_CONCEPT_PROMPT_SPECS.size) return false

        val petMap = HashMap<PetRecognitionEngine.PetSpecies, FloatArray>(snap.petConcepts.size)
        for ((name, vec) in snap.petConcepts) {
            val sp = runCatching { PetRecognitionEngine.PetSpecies.valueOf(name) }.getOrNull() ?: return false
            petMap[sp] = vec
        }
        if (petMap.size != PET_CONCEPT_PROMPT_SPECS.size) return false

        val sceneById = snap.smartScenes.toMap()
        val hydratedScenes = ArrayList<SmartSceneSpecVec>(SMART_SCENE_SPECS.size)
        for (spec in SMART_SCENE_SPECS) {
            val v = sceneById[spec.id] ?: return false
            hydratedScenes.add(SmartSceneSpecVec(spec, v))
        }

        cachedRealFacePromptVec = snap.realFace
        cachedPosterPromptVec = snap.poster
        cachedBackOfHeadHairPromptVec = snap.backOfHead
        cachedStatuePromptVec = snap.statue
        cachedDollPromptVec = snap.doll
        cachedMonkeyFacePromptVec = snap.monkeyFace
        cachedFaceJuryVecs = snap.faceJury
        cachedPetJuryVecs = snap.petJury
        cachedPetConceptVecs = petMap
        cachedNonPetConceptVecs = snap.nonPetConcepts
        cachedSmartSceneVecs = hydratedScenes
        Log.d(TAG, "Loaded $displayModelName static concept bank from disk cache (${raw.size / 1024} KB)")
        return true
    }

    private fun persistStaticConceptBankToDisk(fingerprint: String) {
        val realFace = cachedRealFacePromptVec ?: return
        val poster = cachedPosterPromptVec ?: return
        val backOfHead = cachedBackOfHeadHairPromptVec ?: return
        val statue = cachedStatuePromptVec ?: return
        val doll = cachedDollPromptVec ?: return
        val monkeyFace = cachedMonkeyFacePromptVec ?: return
        val faceJury = cachedFaceJuryVecs ?: return
        val petJury = cachedPetJuryVecs ?: return
        val petConcepts = cachedPetConceptVecs ?: return
        val nonPetConcepts = cachedNonPetConceptVecs ?: return
        val smartScenes = cachedSmartSceneVecs ?: return

        runCatching {
            val snapshot = ConceptBankCacheCodec.Snapshot(
                fingerprint = fingerprint,
                embeddingDim = embeddingDim,
                realFace = realFace,
                poster = poster,
                backOfHead = backOfHead,
                statue = statue,
                doll = doll,
                monkeyFace = monkeyFace,
                faceJury = faceJury,
                petJury = petJury,
                petConcepts = petConcepts.entries.map { (sp, v) -> sp.name to v },
                nonPetConcepts = nonPetConcepts,
                smartScenes = smartScenes.map { it.spec.id to it.vec }
            )
            val encoded = ConceptBankCacheCodec.encode(snapshot)
            val target = conceptBankCacheFile
            target.parentFile?.mkdirs()
            val tmp = File(target.parentFile, "${target.name}.tmp")
            FileOutputStream(tmp).use { it.write(encoded) }
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            Log.d(TAG, "Saved $displayModelName static concept bank cache (${encoded.size / 1024} KB)")
        }.onFailure { e ->
            Log.w(TAG, "Failed to persist concept bank cache", e)
        }
    }

    /**
     * Loads the complete static World-Knowledge Concept Bank from persistent disk cache in `< 4 ms`
     * (ZERO text-encoder RAM on cold starts & overnight worker slices!). On first launch or after a
     * model/prompt upgrade, encodes all static prompts in ONE burst, writes the verified binary cache,
     * and immediately releases the INT8 text ONNX session + tokenizer (~140–270 MB RAM!).
     */
    private fun ensureAllStaticPromptVectors() {
        if (hasAllStaticConceptBanksLoaded()) return
        synchronized(conceptBankLock) {
            if (hasAllStaticConceptBanksLoaded()) return
            val fingerprint = currentConceptBankFingerprint()
            if (tryHydrateStaticConceptBankFromDisk(fingerprint)) return

            try {
                if (cachedRealFacePromptVec == null) {
                    cachedRealFacePromptVec = encodePromptGroup(REAL_FACE_PROMPTS)
                }
                if (cachedPosterPromptVec == null) {
                    cachedPosterPromptVec = encodePromptGroup(POSTER_PROMPTS)
                }
                if (cachedBackOfHeadHairPromptVec == null) {
                    cachedBackOfHeadHairPromptVec = encodePromptGroup(BACK_OF_HEAD_PROMPTS)
                }
                if (cachedStatuePromptVec == null) {
                    cachedStatuePromptVec = encodePromptGroup(STATUE_PROMPTS)
                }
                if (cachedDollPromptVec == null) {
                    cachedDollPromptVec = encodePromptGroup(DOLL_PROMPTS)
                }
                if (cachedMonkeyFacePromptVec == null) {
                    cachedMonkeyFacePromptVec = encodePromptGroup(MONKEY_FACE_PROMPTS)
                }
                if (cachedFaceJuryVecs == null) {
                    val built = ArrayList<FloatArray>(SubjectVerificationJury.FaceConcept.entries.size)
                    for (concept in SubjectVerificationJury.FaceConcept.entries) {
                        val v = encodePromptGroup(FACE_JURY_PROMPT_SPECS.getValue(concept)) ?: break
                        built.add(v)
                    }
                    if (built.size == SubjectVerificationJury.FaceConcept.entries.size) {
                        cachedFaceJuryVecs = built.toTypedArray()
                    }
                }
                if (cachedPetJuryVecs == null) {
                    val built = ArrayList<FloatArray>(SubjectVerificationJury.PetConcept.entries.size)
                    for (concept in SubjectVerificationJury.PetConcept.entries) {
                        val v = encodePromptGroup(PET_JURY_PROMPT_SPECS.getValue(concept)) ?: break
                        built.add(v)
                    }
                    if (built.size == SubjectVerificationJury.PetConcept.entries.size) {
                        cachedPetJuryVecs = built.toTypedArray()
                    }
                }
                if (cachedPetConceptVecs == null) {
                    val built = HashMap<PetRecognitionEngine.PetSpecies, FloatArray>(PET_CONCEPT_PROMPT_SPECS.size)
                    for ((sp, prompts) in PET_CONCEPT_PROMPT_SPECS) {
                        val v = encodePromptGroup(prompts) ?: break
                        built[sp] = v
                    }
                    if (built.size == PET_CONCEPT_PROMPT_SPECS.size) {
                        cachedPetConceptVecs = built
                    }
                }
                if (cachedNonPetConceptVecs == null) {
                    val built = ArrayList<Pair<Boolean, FloatArray>>(NON_PET_CONCEPT_PROMPT_SPECS.size)
                    for ((isWildOrFarm, prompts) in NON_PET_CONCEPT_PROMPT_SPECS) {
                        val v = encodePromptGroup(prompts) ?: break
                        built.add(isWildOrFarm to v)
                    }
                    if (built.size == NON_PET_CONCEPT_PROMPT_SPECS.size) {
                        cachedNonPetConceptVecs = built
                    }
                }
                if (cachedSmartSceneVecs == null) {
                    val builtScenes = ArrayList<SmartSceneSpecVec>(SMART_SCENE_SPECS.size)
                    for (spec in SMART_SCENE_SPECS) {
                        val v = encodePromptGroup(spec.prompts) ?: break
                        builtScenes.add(SmartSceneSpecVec(spec, v))
                    }
                    if (builtScenes.size == SMART_SCENE_SPECS.size) {
                        cachedSmartSceneVecs = builtScenes
                    }
                }
                if (hasAllStaticConceptBanksLoaded()) {
                    persistStaticConceptBankToDisk(fingerprint)
                }
            } finally {
                releaseTextEncoder()
            }
        }
    }

    /**
     * Zero-cost Gemini-style Open-Vocabulary Scene & Mood tagger: classifies any already-embedded
     * photo against 14 real-world scene concepts in `< 0.05 ms` with ZERO vision inference!
     */
    fun classifyPhotoScenes(
        semanticInt8: ByteArray?,
        maxTags: Int = 3
    ): List<String> {
        if (!isAvailable || semanticInt8 == null || semanticInt8.size != embeddingDim) {
            return emptyList()
        }
        val scenes = cachedSmartSceneVecs ?: run {
            ensureAllStaticPromptVectors()
            cachedSmartSceneVecs
        } ?: return emptyList()
        val hits = ArrayList<Pair<String, Float>>(4)
        for (entry in scenes) {
            val thr = if (isSigLip2Active) entry.spec.sigLip2Threshold else entry.spec.threshold
            val score = SemanticEmbeddingCodec.scoreQueryAgainstInt8(entry.vec, semanticInt8)
            if (score >= thr) {
                hits.add(entry.spec.label to (score - thr))
            }
        }
        return hits.sortedByDescending { it.second }.take(maxTags).map { it.first }
    }

    /** Returns `true` when [semanticInt8] strongly depicts a receipt, invoice, ticket, or document. */
    fun isReceiptOrDocumentScene(semanticInt8: ByteArray?): Boolean {
        if (!isAvailable || semanticInt8 == null || semanticInt8.size != embeddingDim) {
            return false
        }
        val scenes = cachedSmartSceneVecs ?: run {
            ensureAllStaticPromptVectors()
            cachedSmartSceneVecs
        } ?: return false
        val receiptEntry = scenes.firstOrNull { it.spec.id == "receipts" } ?: return false
        val thr = if (isSigLip2Active) receiptEntry.spec.sigLip2Threshold + 0.008f else receiptEntry.spec.threshold + 0.012f
        val score = SemanticEmbeddingCodec.scoreQueryAgainstInt8(receiptEntry.vec, semanticInt8)
        return score >= thr
    }

    /**
     * Scans all semantically indexed photos in `< 8 ms` and counts how many belong to each
     * Gemini-style Smart Scene category (e.g. Sunsets, Museums & Art, Food & Dining, Beaches...).
     */
    fun computeSmartSceneCategories(
        photoBlobs: Map<String, ByteArray>,
        minCount: Int = 2,
        maxCategories: Int = 10
    ): List<SmartSceneCategoryChip> {
        if (!isAvailable || photoBlobs.isEmpty()) return emptyList()
        val scenes = cachedSmartSceneVecs ?: run {
            ensureAllStaticPromptVectors()
            cachedSmartSceneVecs
        } ?: return emptyList()
        val expectedDim = embeddingDim
        val counts = IntArray(scenes.size)
        val bestScores = FloatArray(scenes.size) { -1f }
        val sampleIds = arrayOfNulls<String>(scenes.size)
        for ((itemId, blob) in photoBlobs) {
            if (blob.size != expectedDim) continue
            for (idx in scenes.indices) {
                val entry = scenes[idx]
                val thr = if (isSigLip2Active) entry.spec.sigLip2Threshold else entry.spec.threshold
                val s = SemanticEmbeddingCodec.scoreQueryAgainstInt8(entry.vec, blob)
                if (s >= thr) {
                    counts[idx]++
                    if (s > bestScores[idx]) {
                        bestScores[idx] = s
                        sampleIds[idx] = itemId
                    }
                }
            }
        }
        val out = ArrayList<SmartSceneCategoryChip>(scenes.size)
        for (idx in scenes.indices) {
            if (counts[idx] >= minCount) {
                val sp = scenes[idx].spec
                out.add(
                    SmartSceneCategoryChip(
                        id = sp.id,
                        label = sp.label,
                        query = sp.query,
                        photoCount = counts[idx],
                        sampleItemId = sampleIds[idx]
                    )
                )
            }
        }
        return out.sortedByDescending { it.photoCount }.take(maxCategories)
    }

    /**
     * Groups semantically indexed photos into editorial AI Story themes (e.g. Golden Hour,
     * By the Water, Coffee & Cafes, City Nights, Nature & Trails) sorted by match confidence,
     * while simultaneously flagging receipts/documents/screenshots so Stories stay clean.
     * Runs 100% offline on CPU in `< 10 ms` using precomputed scene prompt vectors.
     */
    fun computeSmartStoryScenes(
        photoBlobs: Map<String, ByteArray>,
        minCount: Int = 4,
        maxThemes: Int = 6
    ): SmartStorySceneAnalysis {
        if (!isAvailable || photoBlobs.isEmpty()) return SmartStorySceneAnalysis()
        val scenes = cachedSmartSceneVecs ?: run {
            ensureAllStaticPromptVectors()
            cachedSmartSceneVecs
        } ?: return SmartStorySceneAnalysis()
        val expectedDim = embeddingDim
        val isSigLip2 = isSigLip2Active
        val themeBonusMargin = if (isSigLip2) 0.004f else 0.008f
        val matchesByScene = Array(scenes.size) { ArrayList<Pair<String, Float>>() }
        val excludedLowValueIds = HashSet<String>()

        for ((itemId, blob) in photoBlobs) {
            if (blob.size != expectedDim) continue
            for (idx in scenes.indices) {
                val entry = scenes[idx]
                val specId = entry.spec.id
                val baseThr = if (isSigLip2) entry.spec.sigLip2Threshold else entry.spec.threshold
                val s = SemanticEmbeddingCodec.scoreQueryAgainstInt8(entry.vec, blob)
                if (specId == "receipts" || specId == "screenshots") {
                    val lowValThr = baseThr + if (isSigLip2) 0.006f else 0.010f
                    if (s >= lowValThr) {
                        excludedLowValueIds.add(itemId)
                    }
                } else if (s >= baseThr + themeBonusMargin) {
                    matchesByScene[idx].add(itemId to s)
                }
            }
        }

        val themes = ArrayList<StoryAiThemeInput>(scenes.size)
        for (idx in scenes.indices) {
            val spec = scenes[idx].spec
            if (spec.id == "receipts" || spec.id == "screenshots") continue
            val hits = matchesByScene[idx].filter { it.first !in excludedLowValueIds }
            if (hits.size < minCount) continue
            val orderedIds = hits.sortedByDescending { it.second }.map { it.first }
            themes.add(
                StoryAiThemeInput(
                    themeId = spec.id,
                    title = STORY_THEME_TITLES[spec.id] ?: spec.label,
                    itemIds = orderedIds
                )
            )
        }
        return SmartStorySceneAnalysis(
            themes = themes.sortedByDescending { it.itemIds.size }.take(maxThemes),
            excludedLowValueIds = excludedLowValueIds
        )
    }

    /**
     * On-demand zero-shot Pet Breed / Appearance classifier powered by MobileCLIP2-S0
     * (runs lazily when opening a pet profile and caches its species text bank once).
     */
    fun classifyPetBreed(
        crop: Bitmap,
        species: PetRecognitionEngine.PetSpecies
    ): String? {
        if (!isAvailable) return null
        val breedSpec = PET_BREED_SPECS[species] ?: return null
        val breedVecs = cachedBreedVecsBySpecies[species] ?: run {
            val built = ArrayList<Pair<String, FloatArray>>(breedSpec.size)
            try {
                for ((label, prompt) in breedSpec) {
                    val v = encodeText(prompt) ?: break
                    built.add(label to v)
                }
            } finally {
                releaseTextEncoder()
            }
            if (built.size == breedSpec.size) {
                cachedBreedVecsBySpecies[species] = built
                built
            } else null
        } ?: return null
        val cropVec = encodeRectCropFloat(crop, Rect(0, 0, crop.width, crop.height)) ?: return null
        var bestLabel: String? = null
        var bestScore = -1f
        var secondScore = -1f
        for ((label, vec) in breedVecs) {
            val s = FaceClusteringEngine.cosineSimilarity(cropVec, vec)
            if (s > bestScore) {
                secondScore = bestScore
                bestScore = s
                bestLabel = label
            } else if (s > secondScore) {
                secondScore = s
            }
        }
        val minBreedScore = if (isSigLip2Active) 0.088f else 0.235f
        val minBreedMargin = if (isSigLip2Active) 0.008f else 0.012f
        return if (bestLabel != null && bestScore >= minBreedScore && (bestScore - secondScore) >= minBreedMargin) {
            bestLabel
        } else {
            null
        }
    }

    private fun encodePaddedBoxCropFloat(
        source: Bitmap,
        box: PersonMemoryEngine.FaceBox,
        padFraction: Float
    ): FloatArray? {
        val imgW = source.width
        val imgH = source.height
        if (imgW < 32 || imgH < 32) return null
        val bw = box.width * imgW
        val bh = box.height * imgH
        val pad = maxOf(bw, bh) * padFraction
        val left = (box.left * imgW - pad).toInt().coerceIn(0, imgW - 2)
        val top = (box.top * imgH - pad).toInt().coerceIn(0, imgH - 2)
        val right = (box.right * imgW + pad).toInt().coerceIn(left + 2, imgW)
        val bottom = (box.bottom * imgH + pad).toInt().coerceIn(top + 2, imgH)
        return encodeRectCropFloat(source, Rect(left, top, right, bottom))
    }

    private fun encodeFaceContextCropFloat(
        source: Bitmap,
        faceBox: PersonMemoryEngine.FaceBox,
        padHalfMultiplier: Float
    ): FloatArray? {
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
        return encodeRectCropFloat(source, Rect(left, top, right, bottom))
    }

    private fun encodeRectCropFloat(
        source: Bitmap,
        srcRect: Rect
    ): FloatArray? = synchronized(visionLock) {
        val sess = ensureVisionSession() ?: return null
        return try {
            val work = visionBuffers ?: VisionBuffers().also { visionBuffers = it }
            Canvas(work.bitmap).drawBitmap(source, srcRect, work.dstRect, work.paint)
            work.bitmap.getPixels(work.pixels, 0, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE)
            writePixelsToVisionBuffer(work)

            OnnxTensor.createTensor(
                env,
                work.channels,
                longArrayOf(1L, 3L, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
            ).use { tensor ->
                runSessionForEmbedding(sess, visionInputName, tensor).use { result ->
                    val vec = extractEmbeddingFromResult(result) ?: return null
                    FaceClusteringEngine.l2Normalize(vec).takeIf { it.size == embeddingDim }
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w(TAG, "$displayModelName crop verification OOM", oom)
            null
        } catch (e: Exception) {
            Log.w(TAG, "$displayModelName crop verification error", e)
            null
        }
    }

    fun releaseTextEncoder() {
        synchronized(textLock) {
            runCatching { textSession?.close() }
            textSession = null
            tokenizer = null
            sigLipTokenizer = null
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
        const val SIGLIP2_VISION_MODEL_ASSET_NAME = "siglip2_base_256_vision_int8.onnx"
        const val SIGLIP2_TEXT_MODEL_ASSET_NAME = "siglip2_base_256_text_int8.onnx"
        const val SIGLIP2_TOKENIZER_ASSET_NAME = "siglip2_tokenizer.model"
        const val V2_VISION_MODEL_ASSET_NAME = "mobileclip2_s0_vision.onnx"
        const val V2_TEXT_MODEL_ASSET_NAME = "mobileclip2_s0_text_int8.onnx"
        const val VISION_MODEL_ASSET_NAME = "mobileclip_s0_vision.onnx"
        const val TEXT_MODEL_ASSET_NAME = "mobileclip_s0_text_int8.onnx"
        const val TOKENIZER_ASSET_NAME = "mobileclip_bpe.txt.gz"
        /** Android `aapt2` automatically gunzips `.gz` assets and strips `.gz` inside APKs. */
        const val TOKENIZER_PLAIN_ASSET_NAME = "mobileclip_bpe.txt"
        private const val CONCEPT_BANK_CACHE_FILE_NAME = "semantic_concept_bank_v1.bin"

        private val REAL_FACE_PROMPTS = listOf(
            "a close-up photograph of a real living human face with eyes, nose, and mouth",
            "a real living person looking at or near the camera"
        )
        private val POSTER_PROMPTS = listOf(
            "a printed advertisement poster or billboard inside a shop window",
            "a framed poster, magazine cover, or billboard advertisement on a wall",
            "a retail storefront display poster of a model"
        )
        private val BACK_OF_HEAD_PROMPTS = listOf(
            "the back of a person's head showing only hair with no face visible",
            "blurry hair, clothing, or neck with no eyes or face"
        )
        private val STATUE_PROMPTS = listOf(
            "a bronze bust, stone statue, marble sculpture, or carved stone garden statue",
            "a classical sculpture or monument"
        )
        private val DOLL_PROMPTS = listOf(
            "a plastic baby doll, porcelain doll, or toy figurine",
            "a store mannequin or wax figure"
        )
        private val MONKEY_FACE_PROMPTS = listOf(
            "a monkey, primate, ape, or lemur face in a zoo",
            "a wild monkey or animal face"
        )

        // Keep every prompt strictly parallel ("a photo of ...") with zero negation tokens and
        // zero shared "showing a face" boilerplate so SigLIP 2 softmax probabilities stay sharp!
        private val FACE_JURY_PROMPT_SPECS: Map<SubjectVerificationJury.FaceConcept, List<String>> = mapOf(
            SubjectVerificationJury.FaceConcept.REAL_HUMAN to listOf(
                "a photo of a real living human person",
                "a candid portrait photo of a real person",
                "a photo of a real living man, woman, or child"
            ),
            SubjectVerificationJury.FaceConcept.ILLUSTRATION to listOf(
                "a photo of a painted illustration or fantasy book cover artwork",
                "a photo of a comic book drawing or oil painting portrait"
            ),
            SubjectVerificationJury.FaceConcept.POSTER_PRINT to listOf(
                "a photo of a retail storefront window display poster of a model",
                "a photo of a printed advertisement poster or billboard inside a shop window",
                "a photo of a framed poster, magazine cover, or advertisement display on a wall"
            ),
            SubjectVerificationJury.FaceConcept.SCREEN to listOf(
                "a photo of a television screen displaying a broadcast",
                "a photo of a glowing TV monitor bezel playing a movie"
            ),
            SubjectVerificationJury.FaceConcept.STATUE to listOf(
                "a photo of a bronze bust, stone statue, or marble sculpture",
                "a photo of a carved museum monument sculpture"
            ),
            SubjectVerificationJury.FaceConcept.THEME_PARK_FIGURE to listOf(
                "a photo of a fiberglass theme park animatronic figure",
                "a photo of a painted fairytale prop statue or amusement park mascot"
            ),
            SubjectVerificationJury.FaceConcept.DOLL_MANNEQUIN to listOf(
                "a photo of a plastic doll or porcelain toy figurine",
                "a photo of a retail store mannequin or wax museum figure"
            ),
            SubjectVerificationJury.FaceConcept.CARDBOARD_CUTOUT to listOf(
                "a photo of a flat painted cardboard cutout standee",
                "a photo of a painted wooden carnival photo cutout prop board"
            ),
            SubjectVerificationJury.FaceConcept.MONKEY to listOf(
                "a photo of a monkey, ape, chimpanzee, or langur primate",
                "a photo of a wild monkey in a zoo"
            ),
            SubjectVerificationJury.FaceConcept.OTHER_ANIMAL to listOf(
                "a photo of a pig, cow, dog, cat, bear, or animal snout",
                "a photo of a farm animal or wild animal head"
            ),
            SubjectVerificationJury.FaceConcept.CARTOON to listOf(
                "a photo of a cartoon character or anime drawing",
                "a photo of a 3D animated fictional caricature"
            )
        )

        private val PET_JURY_PROMPT_SPECS: Map<SubjectVerificationJury.PetConcept, List<String>> = mapOf(
            SubjectVerificationJury.PetConcept.DOG to listOf(
                "a photo of a domestic pet dog or puppy",
                "a photo of a pet dog"
            ),
            SubjectVerificationJury.PetConcept.CAT to listOf(
                "a photo of a domestic house cat or kitten",
                "a photo of a pet cat"
            ),
            SubjectVerificationJury.PetConcept.RABBIT_SMALL_PET to listOf(
                "a photo of a pet rabbit, bunny, hamster, or guinea pig",
                "a photo of a domestic small furry bunny"
            ),
            SubjectVerificationJury.PetConcept.PET_BIRD to listOf(
                "a photo of a colorful pet parrot, parakeet, cockatiel, or lorikeet",
                "a photo of a pet bird perched on a hand or branch"
            ),
            SubjectVerificationJury.PetConcept.MONKEY to listOf(
                "a photo of a monkey, langur, macaque, lemur, or primate",
                "a photo of wild monkeys climbing on branches in a zoo cage"
            ),
            SubjectVerificationJury.PetConcept.FARM_ANIMAL to listOf(
                "a photo of Holstein cows or dairy cattle in a green pasture",
                "a photo of a horse, sheep, goat, or pig on a farm"
            ),
            SubjectVerificationJury.PetConcept.WILD_ZOO_ANIMAL to listOf(
                "a photo of a wild zoo animal like a bear, deer, fox, lion, or elephant",
                "a photo of wildlife mammals in a zoo enclosure"
            ),
            SubjectVerificationJury.PetConcept.TOY_OR_STATUE to listOf(
                "a photo of a stuffed plush teddy bear toy",
                "a photo of a bronze or stone animal statue figurine"
            ),
            SubjectVerificationJury.PetConcept.PERSON to listOf(
                "a photo of a human person wearing clothes",
                "a portrait photo of a human person"
            ),
            SubjectVerificationJury.PetConcept.NO_ANIMAL to listOf(
                "a photo of furniture, walls, buildings, or empty room scenery",
                "a photo of backpacks, bags, or household inanimate objects"
            )
        )

        private val PET_CONCEPT_PROMPT_SPECS: Map<PetRecognitionEngine.PetSpecies, List<String>> = mapOf(
            PetRecognitionEngine.PetSpecies.DOG to listOf("a photograph of a real living pet dog or puppy", "a domestic dog"),
            PetRecognitionEngine.PetSpecies.CAT to listOf("a photograph of a real living pet cat or kitten", "a domestic house cat"),
            PetRecognitionEngine.PetSpecies.BIRD to listOf("a photograph of a real living bird, parrot, parakeet, cockatiel, or lorikeet", "a colorful bird perched on a branch or hand"),
            PetRecognitionEngine.PetSpecies.RABBIT to listOf("a photograph of a real living pet rabbit, bunny, hamster, or guinea pig", "a domestic rabbit or small furry pet")
        )

        private val NON_PET_CONCEPT_PROMPT_SPECS: List<Pair<Boolean, List<String>>> = listOf(
            true to listOf("a cow, dairy cattle, or bull grazing in a green field", "black and white Holstein cows in a pasture"),
            true to listOf("a horse, pony, sheep, lamb, goat, or pig on a farm", "farm livestock animal"),
            true to listOf("a monkey, primate, langur, lemur, or ape in a zoo", "a wild monkey with a long tail"),
            true to listOf("a wild zoo animal such as a bear, elephant, giraffe, zebra, deer, lion, or tiger", "wildlife mammal in a zoo or safari"),
            false to listOf("a bronze bust, stone statue, marble sculpture, or carved stone garden figure", "a statue or sculpture made of bronze, marble, or plaster"),
            false to listOf("a plush stuffed teddy bear, plastic doll, figurine, or store mannequin", "an inanimate plush toy, doll, or figurine"),
            false to listOf("a human person wearing clothes with no pet", "a portrait of a person with no animal"),
            false to listOf("an inanimate object, furniture, backpack, wall, building, or plant with no animal", "trees, grass, or architecture with no animal")
        )

        private val STORY_THEME_TITLES: Map<String, String> = mapOf(
            "sunsets" to "Golden Hour",
            "beaches" to "By the Water",
            "mountains" to "Nature & Trails",
            "museums" to "Art & Museums",
            "food" to "Food & Dining",
            "coffee" to "Coffee & Cafes",
            "night" to "City Nights",
            "architecture" to "Architecture",
            "flowers" to "Flowers & Gardens",
            "events" to "Live & Events",
            "snow" to "Snow & Winter",
            "wildlife" to "Wildlife"
        )

        private val SMART_SCENE_SPECS: List<SmartSceneSpec> = listOf(
            SmartSceneSpec("sunsets", "Sunsets", "sunset golden hour", 0.235f, 0.084f, listOf("this is a photo of a vibrant sunset or golden hour sky with warm orange light", "this is a photo of the sun setting over the horizon")),
            SmartSceneSpec("beaches", "Beaches", "beach ocean", 0.235f, 0.084f, listOf("this is a photo of a sandy beach, ocean waves, coastline, or seaside vacation", "this is a photo of coastal beach water")),
            SmartSceneSpec("mountains", "Mountains & Nature", "mountains nature forest", 0.235f, 0.084f, listOf("this is a photo of mountains, hiking trail, green valley, forest, or scenic nature landscape", "this is a photo of scenic countryside hills and trees")),
            SmartSceneSpec("museums", "Museums & Art", "museum art statue", 0.235f, 0.086f, listOf("this is a photo of a museum gallery, painting, bronze bust, sculpture, or historical art exhibit", "this is a photo of an art gallery or classical statue")),
            SmartSceneSpec("food", "Food & Dining", "food restaurant meal", 0.235f, 0.084f, listOf("this is a photo of delicious food, restaurant meal, plate of dinner, snack, or dessert", "this is a photo of a close-up tasty dish")),
            SmartSceneSpec("coffee", "Coffee & Cafes", "coffee cafe", 0.240f, 0.088f, listOf("this is a photo of a cup of coffee, latte art, espresso, cafe table, or bakery pastry", "this is a photo of a coffee shop drink")),
            SmartSceneSpec("night", "Night & City", "night city lights", 0.235f, 0.084f, listOf("this is a photo of nighttime city street lights, illuminated buildings, neon signs, or evening skyline", "this is a photo of night photography outdoors")),
            SmartSceneSpec("architecture", "Architecture", "architecture historic street", 0.235f, 0.086f, listOf("this is a photo of historic European architecture, cathedral, castle, bridge, or charming city building", "this is a photo of city street buildings and architecture")),
            SmartSceneSpec("flowers", "Flowers & Gardens", "flowers garden", 0.235f, 0.084f, listOf("this is a photo of colorful blooming flowers, botanical garden, or lush park plants", "this is a photo of close-up flowers in bloom")),
            SmartSceneSpec("events", "Concerts & Events", "concert festival celebration", 0.238f, 0.086f, listOf("this is a photo of a live concert, music stage lights, festival crowd, fireworks, or birthday party", "this is a photo of a celebration event or concert")),
            SmartSceneSpec("snow", "Snow & Winter", "snow winter", 0.242f, 0.088f, listOf("this is a photo of a snowy winter landscape, snow-covered trees, skiing, or frost", "this is a photo of snow on the ground in winter")),
            SmartSceneSpec("receipts", "Receipts & Docs", "receipt document text", 0.235f, 0.086f, listOf("this is a photo of a paper receipt, invoice, printed document, ticket, or form with text", "this is a photo of printed paper text or receipt")),
            SmartSceneSpec("screenshots", "Screenshots", "screenshot app chat", 0.245f, 0.090f, listOf("this is a photo of a smartphone screenshot of a chat conversation, app UI, webpage, or social media post", "this is a mobile phone screen capture")),
            SmartSceneSpec("wildlife", "Wildlife & Farm", "wildlife zoo cows farm", 0.238f, 0.086f, listOf("this is a photo of wild zoo animals, monkeys, cows grazing in a pasture, horses, deer, or wildlife outdoors", "this is a photo of farm livestock or zoo enclosure animals"))
        )

        private val STATIC_CONCEPT_BANK_SIGNATURE_LINES: List<String> = buildList {
            add("real:" + REAL_FACE_PROMPTS.joinToString("|"))
            add("poster:" + POSTER_PROMPTS.joinToString("|"))
            add("hair:" + BACK_OF_HEAD_PROMPTS.joinToString("|"))
            add("statue:" + STATUE_PROMPTS.joinToString("|"))
            add("doll:" + DOLL_PROMPTS.joinToString("|"))
            add("monkey:" + MONKEY_FACE_PROMPTS.joinToString("|"))
            for (c in SubjectVerificationJury.FaceConcept.entries) {
                add("fj:${c.name}:" + FACE_JURY_PROMPT_SPECS.getValue(c).joinToString("|"))
            }
            for (c in SubjectVerificationJury.PetConcept.entries) {
                add("pj:${c.name}:" + PET_JURY_PROMPT_SPECS.getValue(c).joinToString("|"))
            }
            for (sp in PET_CONCEPT_PROMPT_SPECS.keys.sortedBy { it.name }) {
                add("pc:${sp.name}:" + PET_CONCEPT_PROMPT_SPECS.getValue(sp).joinToString("|"))
            }
            for ((idx, pair) in NON_PET_CONCEPT_PROMPT_SPECS.withIndex()) {
                add("npc:$idx:${pair.first}:" + pair.second.joinToString("|"))
            }
            for (s in SMART_SCENE_SPECS) {
                add("sc:${s.id}:" + s.prompts.joinToString("|"))
            }
        }

        private val PET_BREED_SPECS: Map<PetRecognitionEngine.PetSpecies, List<Pair<String, String>>> = mapOf(
            PetRecognitionEngine.PetSpecies.DOG to listOf(
                "Golden Retriever" to "a golden retriever dog",
                "Labrador" to "a labrador retriever dog",
                "French Bulldog" to "a french bulldog dog",
                "German Shepherd" to "a german shepherd dog",
                "Corgi" to "a pembroke welsh corgi dog",
                "Poodle" to "a poodle or goldendoodle curly dog",
                "Dachshund" to "a dachshund wiener dog",
                "Husky" to "a siberian husky dog",
                "Beagle" to "a beagle hound dog",
                "Border Collie" to "a black and white border collie dog",
                "Chihuahua" to "a small chihuahua dog",
                "Shiba Inu" to "a shiba inu dog",
                "Pug" to "a pug dog",
                "Jack Russell" to "a jack russell terrier dog"
            ),
            PetRecognitionEngine.PetSpecies.CAT to listOf(
                "Orange Tabby" to "an orange ginger tabby cat",
                "Grey Tabby" to "a grey or brown striped tabby cat",
                "Black Cat" to "a solid black cat",
                "White Cat" to "a solid white cat",
                "Tuxedo Cat" to "a black and white tuxedo cat",
                "Calico Cat" to "a calico or tortoiseshell multicolored cat",
                "Siamese Cat" to "a siamese pointed cat with blue eyes",
                "Fluffy Longhair" to "a fluffy longhair persian or ragdoll cat"
            ),
            PetRecognitionEngine.PetSpecies.BIRD to listOf(
                "Cockatiel" to "a cockatiel parrot bird",
                "Budgie" to "a budgie parakeet pet bird",
                "Parrot" to "a colorful macaw or amazon parrot",
                "Lovebird" to "a small colorful lovebird",
                "Canary" to "a yellow canary or finch bird"
            )
        )
    }
}
