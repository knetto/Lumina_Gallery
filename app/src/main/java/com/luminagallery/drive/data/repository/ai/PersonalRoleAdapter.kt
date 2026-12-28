package com.luminagallery.drive.data.repository.ai

import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Pure-Kotlin, zero-Android-dependency **20-Feature Personalized Ridge Role Residual Adapter**.
 *
 * Replaces single-scalar global role bias with a lightweight L2-regularized Ridge regressor
 * `(X^T X + lambda I) w = X^T y` solved via exact `20 × 20` Cholesky factorization (`< 0.1 ms`)
 * over the user's own explicit role feedback ("Bystander" demotions + manual "+ Add / Link"
 * subject rescues).
 *
 * Learns per-user photography habits (e.g., whether candid averted friends at events or edge
 * faces in family portraits should stay Subject vs. Bystander) while staying strictly safe:
 *  - Inactive (`0f`) until at least [MIN_EXAMPLES_TO_ACTIVATE] (6) corrections are recorded.
 *  - Smoothly ramps confidence from `6..15` examples and caps output to `±[MAX_RESIDUAL_LOGIT]`.
 *  - Persisted atomically in `noBackupFilesDir/personal_role_adapter_v1.bin` (`"PRA1"`).
 */
internal object PersonalRoleAdapter {

    const val FEATURE_DIM: Int = 20
    const val MIN_EXAMPLES_TO_ACTIVATE: Int = 6
    const val MIN_EXAMPLES_PER_CLASS: Int = 2
    const val MAX_STORED_EXAMPLES: Int = 256
    const val MAX_RESIDUAL_LOGIT: Float = 1.05f

    private const val MAGIC_PRA1: Int = 0x50524131 // "PRA1"
    private const val RIDGE_LAMBDA_WEIGHTS: Double = 12.0
    private const val RIDGE_LAMBDA_BIAS: Double = 4.0
    private const val HALF_LIFE_MS: Double = 180.0 * 86_400_000.0 // 180-day gentle recency weighting
    private const val OUTPUT_LOGIT_SCALE: Double = 1.35

    data class FeedbackExample(
        val key: String,
        val features: FloatArray,
        /** `+1f` = user rescued/confirmed as Subject; `-1f` = user marked as Bystander. */
        val label: Float,
        val timestampMs: Long
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is FeedbackExample) return false
            return key == other.key &&
                label == other.label &&
                timestampMs == other.timestampMs &&
                features.contentEquals(other.features)
        }

        override fun hashCode(): Int {
            var r = key.hashCode()
            r = 31 * r + features.contentHashCode()
            r = 31 * r + label.hashCode()
            r = 31 * r + timestampMs.hashCode()
            return r
        }
    }

    class FittedAdapter internal constructor(
        val weights: FloatArray,
        val exampleCount: Int,
        val positiveCount: Int,
        val negativeCount: Int,
        val rampFactor: Float
    ) {
        /**
         * Returns a bounded log-odds residual in `[-MAX_RESIDUAL_LOGIT, +MAX_RESIDUAL_LOGIT]`
         * for [features] (`size == FEATURE_DIM`).
         */
        fun predictResidualLogit(features: FloatArray): Float {
            if (features.size != FEATURE_DIM || weights.size != FEATURE_DIM || rampFactor <= 0f) return 0f
            var dot = 0.0
            for (i in 0 until FEATURE_DIM) {
                val f = features[i]
                if (f.isFinite()) dot += f.toDouble() * weights[i].toDouble()
            }
            if (!dot.isFinite()) return 0f
            val scaled = (dot * OUTPUT_LOGIT_SCALE * rampFactor.toDouble()).toFloat()
            return scaled.coerceIn(-MAX_RESIDUAL_LOGIT, MAX_RESIDUAL_LOGIT)
        }
    }

    /**
     * Extracts the canonical 20-dimensional standardized role feature vector from a Pass-1
     * [FaceClusteringEngine.FaceSalienceInput] and its peer photo list.
     */
    fun extractFeaturesFromSalienceInput(
        face: FaceClusteringEngine.FaceSalienceInput,
        allFaces: List<FaceClusteringEngine.FaceSalienceInput>,
        baseRoleProb: Float = -1f
    ): FloatArray {
        val out = FloatArray(FEATURE_DIM)
        val rw = face.box.width.coerceAtLeast(1e-4f)
        val maxRw = allFaces.maxOfOrNull { it.box.width }?.coerceAtLeast(1e-4f) ?: rw
        val sal = if (face.aiSubjectSaliency >= 0f && face.aiSubjectSaliency.isFinite()) {
            face.aiSubjectSaliency.coerceIn(0f, 1f)
        } else 0.5f
        val maxSal = allFaces.maxOfOrNull {
            if (it.aiSubjectSaliency >= 0f && it.aiSubjectSaliency.isFinite()) it.aiSubjectSaliency.coerceIn(0f, 1f) else 0f
        }?.coerceAtLeast(sal) ?: sal
        val dep = if (face.aiDepthScore >= 0f && face.aiDepthScore.isFinite()) {
            face.aiDepthScore.coerceIn(0f, 1f)
        } else 0.5f
        val maxDep = allFaces.maxOfOrNull {
            if (it.aiDepthScore >= 0f && it.aiDepthScore.isFinite()) it.aiDepthScore.coerceIn(0f, 1f) else 0f
        }?.coerceAtLeast(dep) ?: dep
        val cx = face.box.centerX.coerceIn(0f, 1f)
        val cy = face.box.centerY.coerceIn(0f, 1f)
        val isEdge = face.box.left <= 0.03f || face.box.right >= 0.97f ||
            face.box.top <= 0.02f || face.box.bottom >= 0.98f
        val gaze = if (face.cameraEyeContactScore in 0f..1f) face.cameraEyeContactScore else 0.5f
        val torso = if (face.torsoEngagementScore in 0f..1f) face.torsoEngagementScore else 0.5f

        out[0] = 1f
        out[1] = (rw * 2f).coerceIn(0f, 1f)
        out[2] = (rw / maxRw).coerceIn(0f, 1f)
        out[3] = sal
        out[4] = (sal - maxSal).coerceIn(-1f, 0f)
        out[5] = dep
        out[6] = (dep - maxDep).coerceIn(-1f, 0f)
        out[7] = face.matchedPersonHeight.coerceIn(0f, 1f)
        out[8] = (face.sharpnessScore.coerceAtLeast(0f) / 25f).coerceIn(0f, 1f)
        out[9] = (abs(face.absEulerY) / 60f).coerceIn(0f, 1f)
        out[10] = (abs(cx - 0.5f) * 2f).coerceIn(0f, 1f)
        out[11] = (abs(cy - 0.5f) * 2f).coerceIn(0f, 1f)
        out[12] = if (isEdge) 1f else 0f
        out[13] = (ln(1f + max(1, allFaces.size).toFloat()) / 3.0f).coerceIn(0f, 1f)
        out[14] = (ln(1f + max(0, face.scenePersonCount).toFloat()) / 3.5f).coerceIn(0f, 1f)
        out[15] = gaze
        out[16] = torso
        // Slot 17 intentionally zeroed so Ridge never learns an inverted weight against SRS5 baseLogit
        // (positive rescues come from low baseRoleProb while negative taps come from high baseRoleProb).
        out[17] = 0f
        out[18] = if (face.hasNoForegroundSubject) 1f else 0f
        out[19] = if (face.inForegroundDepthPlane) 1f else 0f
        return out
    }

    /**
     * Extracts the exact same 20-dimensional feature vector from a persisted
     * [QwenRoleReasonerCore.VlmFaceEvidence] row (for Qwen arbitration & Viewer feedback).
     */
    fun extractFeaturesFromVlmEvidence(
        face: QwenRoleReasonerCore.VlmFaceEvidence,
        allFaces: List<QwenRoleReasonerCore.VlmFaceEvidence>,
        scenePersonCount: Int,
        hasNoFg: Boolean
    ): FloatArray {
        val out = FloatArray(FEATURE_DIM)
        val rw = face.relW.coerceAtLeast(1e-4f)
        val maxRw = allFaces.maxOfOrNull { it.relW }?.coerceAtLeast(1e-4f) ?: rw
        val sal = if (face.aiSaliency >= 0f && face.aiSaliency.isFinite()) face.aiSaliency.coerceIn(0f, 1f) else 0.5f
        val maxSal = allFaces.maxOfOrNull {
            if (it.aiSaliency >= 0f && it.aiSaliency.isFinite()) it.aiSaliency.coerceIn(0f, 1f) else 0f
        }?.coerceAtLeast(sal) ?: sal
        val dep = if (face.aiDepth >= 0f && face.aiDepth.isFinite()) face.aiDepth.coerceIn(0f, 1f) else 0.5f
        val maxDep = allFaces.maxOfOrNull {
            if (it.aiDepth >= 0f && it.aiDepth.isFinite()) it.aiDepth.coerceIn(0f, 1f) else 0f
        }?.coerceAtLeast(dep) ?: dep
        val cx = ((face.left + face.right) * 0.5f).coerceIn(0f, 1f)
        val cy = ((face.top + face.bottom) * 0.5f).coerceIn(0f, 1f)
        val isEdge = face.left <= 0.03f || face.right >= 0.97f || face.top <= 0.02f || face.bottom >= 0.98f
        val sharpNorm = if (face.sharpness in 0f..1.05f) {
            face.sharpness.coerceIn(0f, 1f)
        } else {
            (face.sharpness.coerceAtLeast(0f) / 25f).coerceIn(0f, 1f)
        }

        out[0] = 1f
        out[1] = (rw * 2f).coerceIn(0f, 1f)
        out[2] = (rw / maxRw).coerceIn(0f, 1f)
        out[3] = sal
        out[4] = (sal - maxSal).coerceIn(-1f, 0f)
        out[5] = dep
        out[6] = (dep - maxDep).coerceIn(-1f, 0f)
        out[7] = face.matchedPersonHeight.coerceIn(0f, 1f)
        out[8] = sharpNorm
        out[9] = (abs(face.absEulerY) / 60f).coerceIn(0f, 1f)
        out[10] = (abs(cx - 0.5f) * 2f).coerceIn(0f, 1f)
        out[11] = (abs(cy - 0.5f) * 2f).coerceIn(0f, 1f)
        out[12] = if (isEdge) 1f else 0f
        out[13] = (ln(1f + max(1, allFaces.size).toFloat()) / 3.0f).coerceIn(0f, 1f)
        out[14] = (ln(1f + max(0, scenePersonCount).toFloat()) / 3.5f).coerceIn(0f, 1f)
        out[15] = 0.5f
        out[16] = 0.5f
        out[17] = 0f
        out[18] = if (hasNoFg) 1f else 0f
        out[19] = if (face.inForegroundDepthPlane) 1f else 0f
        return out
    }

    /**
     * Fallback lightweight feature builder when a face was indexed before feature snapshots existed
     * (constructed purely from persisted `DetectedFaceEntity` bbox, quality, roleProb & photo peers).
     */
    fun extractFallbackFeaturesFromStoredBox(
        bboxLeft: Float,
        bboxTop: Float,
        bboxRight: Float,
        bboxBottom: Float,
        qualityScore: Float,
        roleProb: Float,
        photoFaceCount: Int,
        maxPhotoFaceRelWidth: Float
    ): FloatArray {
        val out = FloatArray(FEATURE_DIM)
        val rw = (bboxRight - bboxLeft).coerceAtLeast(1e-4f)
        val maxRw = maxPhotoFaceRelWidth.coerceAtLeast(rw)
        val cx = ((bboxLeft + bboxRight) * 0.5f).coerceIn(0f, 1f)
        val cy = ((bboxTop + bboxBottom) * 0.5f).coerceIn(0f, 1f)
        val isEdge = bboxLeft <= 0.03f || bboxRight >= 0.97f || bboxTop <= 0.02f || bboxBottom >= 0.98f

        out[0] = 1f
        out[1] = (rw * 2f).coerceIn(0f, 1f)
        out[2] = (rw / maxRw).coerceIn(0f, 1f)
        out[3] = 0.5f
        out[4] = 0f
        out[5] = 0.5f
        out[6] = 0f
        out[7] = (rw * 3.5f).coerceIn(0f, 1f)
        out[8] = qualityScore.coerceIn(0f, 1f)
        out[9] = 0.35f
        out[10] = (abs(cx - 0.5f) * 2f).coerceIn(0f, 1f)
        out[11] = (abs(cy - 0.5f) * 2f).coerceIn(0f, 1f)
        out[12] = if (isEdge) 1f else 0f
        out[13] = (ln(1f + max(1, photoFaceCount).toFloat()) / 3.0f).coerceIn(0f, 1f)
        out[14] = out[13]
        out[15] = 0.5f
        out[16] = 0.5f
        out[17] = 0f
        out[18] = 0f
        out[19] = 1f
        return out
    }

    /**
     * Fits the `20 × 20` weighted Ridge adapter over [examples] in `< 0.1 ms`.
     * Returns `null` when fewer than [MIN_EXAMPLES_TO_ACTIVATE] valid examples exist.
     */
    fun fit(
        examples: List<FeedbackExample>,
        nowEpochMs: Long = System.currentTimeMillis()
    ): FittedAdapter? {
        val valid = examples.filter { it.features.size == FEATURE_DIM && it.label.isFinite() && it.label != 0f }
        if (valid.size < MIN_EXAMPLES_TO_ACTIVATE) return null
        val totalPos = valid.count { it.label > 0f }
        val totalNeg = valid.size - totalPos
        // Require BOTH positive (subject rescue) and negative (bystander) examples so one-sided
        // bystander cleanup never collapses all future detections to -MAX_RESIDUAL_LOGIT.
        if (totalPos < MIN_EXAMPLES_PER_CLASS || totalNeg < MIN_EXAMPLES_PER_CLASS) return null

        val d = FEATURE_DIM
        val ata = DoubleArray(d * d)
        val atb = DoubleArray(d)
        var pos = 0
        var neg = 0
        val posBalanceW = (valid.size / (2.0 * totalPos)).coerceIn(0.5, 2.0)
        val negBalanceW = (valid.size / (2.0 * totalNeg)).coerceIn(0.5, 2.0)

        for (ex in valid) {
            val isPos = ex.label > 0f
            if (isPos) pos++ else neg++
            val ageMs = if (ex.timestampMs > 0L && nowEpochMs > ex.timestampMs) {
                (nowEpochMs - ex.timestampMs).toDouble()
            } else 0.0
            val recencyW = exp(-ln(2.0) * (ageMs / HALF_LIFE_MS)).coerceIn(0.35, 1.0)
            val sampleW = recencyW * if (isPos) posBalanceW else negBalanceW
            val y = ex.label.toDouble()
            val x = ex.features
            for (i in 0 until d) {
                // Always ignore legacy stored slot 17 (baseLogitNorm) during fitting as well.
                val xi = if (i != 17 && x[i].isFinite()) x[i].toDouble() else 0.0
                val wxi = sampleW * xi
                atb[i] += wxi * y
                val rowOff = i * d
                for (j in i until d) {
                    val xj = if (j != 17 && x[j].isFinite()) x[j].toDouble() else 0.0
                    ata[rowOff + j] += wxi * xj
                }
            }
        }
        // Symmetrize & add L2 ridge penalty (milder on bias, stronger on feature slopes to prevent overfitting)
        for (i in 0 until d) {
            val lambda = if (i == 0) RIDGE_LAMBDA_BIAS else RIDGE_LAMBDA_WEIGHTS
            ata[i * d + i] += lambda
            for (j in (i + 1) until d) {
                ata[j * d + i] = ata[i * d + j]
            }
        }

        val chol = choleskyDecompose(ata, d) ?: return null
        val sol = DoubleArray(d)
        solveCholesky(chol, d, atb, sol)
        val weights = FloatArray(d) { i ->
            val v = sol[i]
            if (v.isFinite()) v.toFloat() else 0f
        }
        val ramp = ((valid.size - (MIN_EXAMPLES_TO_ACTIVATE - 1)).toFloat() / 10f).coerceIn(0.15f, 1.0f)
        return FittedAdapter(
            weights = weights,
            exampleCount = valid.size,
            positiveCount = pos,
            negativeCount = neg,
            rampFactor = ramp
        )
    }

    /** Applies a bounded residual log-odds shift to [baseProb] cleanly. */
    fun applyResidualLogit(baseProb: Float, residualLogit: Float): Float {
        if (baseProb !in 0f..1f || !residualLogit.isFinite() || residualLogit == 0f) return baseProb
        val p = baseProb.coerceIn(1e-4f, 1f - 1e-4f).toDouble()
        val logit = ln(p / (1.0 - p)) + residualLogit.coerceIn(-MAX_RESIDUAL_LOGIT, MAX_RESIDUAL_LOGIT).toDouble()
        return (1.0 / (1.0 + exp(-logit.coerceIn(-16.0, 16.0)))).toFloat()
    }

    /** Encodes [examples] compactly into a `"PRA1"` binary blob (`~96 bytes/example`). */
    fun encodeExamples(examples: List<FeedbackExample>): ByteArray {
        val capped = examples.takeLast(MAX_STORED_EXAMPLES)
        var byteSize = 8
        val encodedKeys = ArrayList<ByteArray>(capped.size)
        for (ex in capped) {
            val kb = ex.key.toByteArray(Charsets.UTF_8).let { if (it.size > 128) it.copyOf(128) else it }
            encodedKeys.add(kb)
            byteSize += 2 + kb.size + 4 + 8 + FEATURE_DIM * 4
        }
        val buf = ByteBuffer.allocate(byteSize).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(MAGIC_PRA1)
        buf.putInt(capped.size)
        for (idx in capped.indices) {
            val ex = capped[idx]
            val kb = encodedKeys[idx]
            buf.putShort(kb.size.toShort())
            buf.put(kb)
            buf.putFloat(ex.label)
            buf.putLong(ex.timestampMs)
            for (d in 0 until FEATURE_DIM) {
                buf.putFloat(if (d < ex.features.size && ex.features[d].isFinite()) ex.features[d] else 0f)
            }
        }
        return buf.array()
    }

    /** Decodes a `"PRA1"` binary blob back into [FeedbackExample] rows. */
    fun decodeExamples(bytes: ByteArray): List<FeedbackExample> {
        if (bytes.size < 8) return emptyList()
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        if (buf.getInt() != MAGIC_PRA1) return emptyList()
        val count = buf.getInt().coerceIn(0, MAX_STORED_EXAMPLES)
        val out = ArrayList<FeedbackExample>(count)
        for (i in 0 until count) {
            if (buf.remaining() < 2) break
            val keyLen = buf.getShort().toInt() and 0xFFFF
            if (keyLen > 128 || buf.remaining() < keyLen + 4 + 8 + FEATURE_DIM * 4) break
            val kb = ByteArray(keyLen)
            buf.get(kb)
            val label = buf.getFloat()
            val ts = buf.getLong()
            val feats = FloatArray(FEATURE_DIM) { buf.getFloat() }
            out.add(FeedbackExample(String(kb, Charsets.UTF_8), feats, label, ts))
        }
        return out
    }

    /**
     * Thread-safe on-device persistent store for user role feedback + live cached [FittedAdapter]
     * + bounded LRU snapshot cache of recently scanned face feature vectors (`max 4,096`).
     */
    class Store(private val storageFile: File) {
        private val lock = Any()
        private var loaded = false
        private val examples = LinkedHashMap<String, FeedbackExample>(64)
        private val recentFaceFeatures = object : LinkedHashMap<String, FloatArray>(512, 0.75f, true) {
            override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, FloatArray>?): Boolean =
                size > 4_096
        }
        @Volatile
        private var cachedAdapter: FittedAdapter? = null

        private fun ensureLoadedLocked() {
            if (loaded) return
            loaded = true
            runCatching {
                if (storageFile.isFile && storageFile.length() in 8L..1_000_000L) {
                    for (ex in decodeExamples(storageFile.readBytes())) {
                        examples[ex.key] = ex
                    }
                    cachedAdapter = fit(examples.values.toList())
                }
            }
        }

        fun cacheScannedFaceFeatures(faceId: String, features: FloatArray) {
            if (faceId.isBlank() || features.size != FEATURE_DIM) return
            synchronized(lock) {
                recentFaceFeatures[faceId] = features.copyOf()
            }
        }

        fun getCachedFaceFeatures(faceId: String): FloatArray? = synchronized(lock) {
            recentFaceFeatures[faceId]?.copyOf()
        }

        fun recordFeedback(
            key: String,
            features: FloatArray,
            isSubject: Boolean,
            timestampMs: Long = System.currentTimeMillis()
        ): FittedAdapter? {
            if (key.isBlank() || features.size != FEATURE_DIM) return currentAdapter()
            val cleanFeats = FloatArray(FEATURE_DIM) { i -> if (features[i].isFinite()) features[i] else 0f }
            val updated = synchronized(lock) {
                ensureLoadedLocked()
                examples[key] = FeedbackExample(
                    key = key,
                    features = cleanFeats,
                    label = if (isSubject) 1f else -1f,
                    timestampMs = timestampMs
                )
                while (examples.size > MAX_STORED_EXAMPLES) {
                    val eldest = examples.keys.firstOrNull() ?: break
                    examples.remove(eldest)
                }
                val list = examples.values.toList()
                val fitted = fit(list, nowEpochMs = timestampMs)
                cachedAdapter = fitted
                persistLocked(list)
                fitted
            }
            return updated
        }

        fun currentAdapter(): FittedAdapter? {
            cachedAdapter?.let { return it }
            synchronized(lock) {
                ensureLoadedLocked()
                return cachedAdapter
            }
        }

        fun predictResidualLogit(features: FloatArray): Float =
            currentAdapter()?.predictResidualLogit(features) ?: 0f

        fun exampleCount(): Int = synchronized(lock) {
            ensureLoadedLocked()
            examples.size
        }

        fun clear() = synchronized(lock) {
            loaded = true
            examples.clear()
            recentFaceFeatures.clear()
            cachedAdapter = null
            runCatching { storageFile.delete() }
        }

        private fun persistLocked(list: List<FeedbackExample>) {
            runCatching {
                storageFile.parentFile?.mkdirs()
                val bytes = encodeExamples(list)
                val tmp = File(storageFile.parentFile, "${storageFile.name}.tmp")
                FileOutputStream(tmp).use { it.write(bytes) }
                if (!tmp.renameTo(storageFile)) {
                    tmp.copyTo(storageFile, overwrite = true)
                    tmp.delete()
                }
            }
        }
    }

    private fun choleskyDecompose(a: DoubleArray, n: Int): DoubleArray? {
        val l = DoubleArray(n * n)
        for (i in 0 until n) {
            val iOff = i * n
            for (j in 0..i) {
                val jOff = j * n
                var sum = a[iOff + j]
                for (k in 0 until j) sum -= l[iOff + k] * l[jOff + k]
                if (i == j) {
                    if (!sum.isFinite() || sum <= 1e-9) return null
                    l[iOff + j] = sqrt(sum)
                } else {
                    l[iOff + j] = sum / l[jOff + j]
                }
            }
        }
        return l
    }

    private fun solveCholesky(l: DoubleArray, n: Int, b: DoubleArray, out: DoubleArray) {
        for (i in 0 until n) {
            val iOff = i * n
            var sum = b[i]
            for (k in 0 until i) sum -= l[iOff + k] * out[k]
            out[i] = sum / l[iOff + i]
        }
        for (i in (n - 1) downTo 0) {
            var sum = out[i]
            for (k in (i + 1) until n) sum -= l[k * n + i] * out[k]
            out[i] = sum / l[i * n + i]
        }
    }
}
