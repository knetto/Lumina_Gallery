package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

/**
 * Opt-in, 100% read-only developer live AI recognition monitor.
 *
 * When enabled via Settings -> "Live AI recognition monitor", streams structured single-line JSON
 * events simultaneously to:
 *  1. `adb logcat -s LuminaAiMonitor:I` (real-time live inspection over USB/Wi-Fi ADB), and
 *  2. `Android/data/com.luminagallery.drive/files/diagnostics/ai_live_monitor.jsonl` (durable
 *     session log with bounded size rotation so nothing is lost if ADB disconnects or screen locks).
 *
 * Never writes raw float embedding blobs, never modifies or deletes any user photo or Room row,
 * and incurs only a single volatile boolean check when disabled.
 */
class LiveAiRecognitionMonitor(
    private val context: Context?,
    private val diagnosticsDirOverride: File? = null
) {
    companion object {
        const val LOG_TAG = "LuminaAiMonitor"
        const val DIAGNOSTICS_DIR_NAME = AiClusterAuditExporter.DIAGNOSTICS_DIR_NAME
        const val LOG_FILE_NAME = "ai_live_monitor.jsonl"
        const val PREV_LOG_FILE_NAME = "ai_live_monitor.prev.jsonl"
        const val BASELINE_AUDIT_FILE_NAME = "ai_cluster_audit_t0_rebuild.json"

        /** Rotates current JSONL into `.prev.jsonl` once it crosses 24 MB (max ~48 MB total). */
        const val MAX_LOG_FILE_BYTES = 24L * 1024L * 1024L

        fun diagnosticsDir(context: Context): File? =
            context.getExternalFilesDir(DIAGNOSTICS_DIR_NAME)

        fun logFile(context: Context): File? =
            diagnosticsDir(context)?.let { File(it, LOG_FILE_NAME) }

        fun prevLogFile(context: Context): File? =
            diagnosticsDir(context)?.let { File(it, PREV_LOG_FILE_NAME) }

        fun baselineAuditFile(context: Context): File? =
            diagnosticsDir(context)?.let { File(it, BASELINE_AUDIT_FILE_NAME) }

        fun escapeJson(value: String): String {
            val sb = StringBuilder(value.length + 8)
            for (ch in value) {
                when (ch) {
                    '\\' -> sb.append("\\\\")
                    '"' -> sb.append("\\\"")
                    '\n' -> sb.append("\\n")
                    '\r' -> sb.append("\\r")
                    '\t' -> sb.append("\\t")
                    else -> if (ch.code < 0x20) {
                        sb.append(String.format(Locale.US, "\\u%04x", ch.code))
                    } else {
                        sb.append(ch)
                    }
                }
            }
            return sb.toString()
        }
    }

    data class MonitorStats(
        val isEnabled: Boolean = false,
        val sessionId: String = "",
        val eventCount: Long = 0L,
        val fileSizeBytes: Long = 0L,
        val hasBaselineSnapshot: Boolean = false,
        val lastEventType: String = "",
        val lastEventEpochMs: Long = 0L
    )

    class JsonBuilder @PublishedApi internal constructor(private val sb: StringBuilder) {
        private var hasField = true

        private fun nextKey(key: String) {
            if (hasField) sb.append(',')
            hasField = true
            sb.append('"').append(escapeJson(key)).append("\":")
        }

        fun str(key: String, value: String?) {
            if (value == null) return
            nextKey(key)
            sb.append('"').append(escapeJson(value)).append('"')
        }

        fun strNonBlank(key: String, value: String?) {
            if (value.isNullOrBlank()) return
            str(key, value)
        }

        fun int(key: String, value: Int) {
            nextKey(key)
            sb.append(value)
        }

        fun long(key: String, value: Long) {
            nextKey(key)
            sb.append(value)
        }

        fun bool(key: String, value: Boolean) {
            nextKey(key)
            sb.append(if (value) "true" else "false")
        }

        fun float(key: String, value: Float, decimals: Int = 4) {
            if (!value.isFinite()) return
            nextKey(key)
            sb.append(String.format(Locale.US, "%.${decimals}f", value))
        }

        fun nullableFloat(key: String, value: Float?, decimals: Int = 4) {
            if (value == null || !value.isFinite()) return
            float(key, value, decimals)
        }

        fun strList(key: String, values: Collection<String>) {
            nextKey(key)
            sb.append('[')
            var first = true
            for (v in values) {
                if (!first) sb.append(',')
                first = false
                sb.append('"').append(escapeJson(v)).append('"')
            }
            sb.append(']')
        }

        fun floatArray(key: String, values: FloatArray, decimals: Int = 3) {
            nextKey(key)
            sb.append('[')
            for (i in values.indices) {
                if (i > 0) sb.append(',')
                val v = values[i]
                sb.append(if (v.isFinite()) String.format(Locale.US, "%.${decimals}f", v) else "0")
            }
            sb.append(']')
        }
    }

    @Volatile
    private var enabled: Boolean = false

    @Volatile
    private var sessionId: String = newSessionId()

    private val seqCounter = AtomicLong(0L)
    private val eventCounter = AtomicLong(0L)
    private val fileLock = Any()

    private val writerExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "LuminaAiMonitorWriter").apply { isDaemon = true }
    }

    private val _stats = MutableStateFlow(MonitorStats())
    val stats: StateFlow<MonitorStats> = _stats.asStateFlow()

    val isEnabled: Boolean
        get() = enabled

    private fun newSessionId(): String = UUID.randomUUID().toString().take(8)

    private fun resolveDiagnosticsDir(): File? =
        diagnosticsDirOverride ?: context?.let { diagnosticsDir(it) }

    fun resolveLogFile(): File? = resolveDiagnosticsDir()?.let { File(it, LOG_FILE_NAME) }

    fun resolvePrevLogFile(): File? = resolveDiagnosticsDir()?.let { File(it, PREV_LOG_FILE_NAME) }

    fun resolveBaselineAuditFile(): File? = resolveDiagnosticsDir()?.let { File(it, BASELINE_AUDIT_FILE_NAME) }

    fun setEnabled(
        enable: Boolean,
        appVersion: String = "",
        modelsSummary: String = ""
    ) {
        val wasEnabled = enabled
        enabled = enable
        if (enable && !wasEnabled) {
            if (sessionId.isBlank()) sessionId = newSessionId()
            refreshDiskStats()
            record("MONITOR_SESSION_START") {
                strNonBlank("appVersion", appVersion)
                strNonBlank("models", modelsSummary)
            }
        } else if (!enable && wasEnabled) {
            // Emit one final marker synchronously queued before flipping off stats.
            emitLineInternal("MONITOR_SESSION_STOP") {}
            _stats.value = _stats.value.copy(isEnabled = false)
        } else {
            _stats.value = _stats.value.copy(isEnabled = enable)
        }
    }

    fun startNewSessionMarker(reason: String, block: JsonBuilder.() -> Unit = {}) {
        if (!enabled) return
        sessionId = newSessionId()
        record("SESSION_MARKER") {
            str("reason", reason)
            block()
        }
    }

    inline fun record(type: String, block: JsonBuilder.() -> Unit) {
        if (!isEnabled) return
        val now = System.currentTimeMillis()
        val seq = nextSeq()
        val sid = currentSessionId()
        val sb = StringBuilder(256)
        sb.append("{\"ts\":").append(now)
            .append(",\"seq\":").append(seq)
            .append(",\"sid\":\"").append(escapeJson(sid))
            .append("\",\"type\":\"").append(escapeJson(type)).append('"')
        val builder = JsonBuilder(sb)
        builder.block()
        sb.append('}')
        emitPreparedLine(type, now, sid, sb.toString())
    }

    fun recordTrace(photoContext: String?, rawTrace: String) {
        if (!enabled) return
        val sepIdx = photoContext?.indexOf('|') ?: -1
        val itemId = if (sepIdx > 0) photoContext?.substring(0, sepIdx) else photoContext
        val fileName = if (sepIdx > 0 && photoContext != null && sepIdx + 1 < photoContext.length) {
            photoContext.substring(sepIdx + 1)
        } else null
        emitLineInternal("TRACE") {
            strNonBlank("itemId", itemId)
            strNonBlank("file", fileName)
            str("msg", rawTrace)
        }
    }

    @PublishedApi
    internal fun nextSeq(): Long = seqCounter.incrementAndGet()

    @PublishedApi
    internal fun currentSessionId(): String = sessionId

    private fun emitLineInternal(type: String, block: JsonBuilder.() -> Unit) {
        val now = System.currentTimeMillis()
        val seq = seqCounter.incrementAndGet()
        val sid = sessionId
        val sb = StringBuilder(256)
        sb.append("{\"ts\":").append(now)
            .append(",\"seq\":").append(seq)
            .append(",\"sid\":\"").append(escapeJson(sid))
            .append("\",\"type\":\"").append(escapeJson(type)).append('"')
        val builder = JsonBuilder(sb)
        builder.block()
        sb.append('}')
        emitPreparedLine(type, now, sid, sb.toString())
    }

    @PublishedApi
    internal fun emitPreparedLine(type: String, now: Long, sid: String, line: String) {
        // 1. Live stream to Android logcat (safe no-op in pure JVM unit tests)
        try {
            Log.i(LOG_TAG, line)
        } catch (_: Throwable) {
            // Unmocked android.util.Log in unit tests.
        }

        // 2. Durable append to external diagnostics JSONL file on single background writer thread
        val count = eventCounter.incrementAndGet()
        writerExecutor.execute {
            val bytes = appendLineToDisk(line)
            val hasBaseline = resolveBaselineAuditFile()?.let { it.isFile && it.length() > 0L } == true
            _stats.value = MonitorStats(
                isEnabled = enabled,
                sessionId = sid,
                eventCount = count,
                fileSizeBytes = bytes,
                hasBaselineSnapshot = hasBaseline,
                lastEventType = type,
                lastEventEpochMs = now
            )
        }
    }

    private fun appendLineToDisk(line: String): Long = synchronized(fileLock) {
        val dir = resolveDiagnosticsDir() ?: return@synchronized 0L
        return@synchronized runCatching {
            if (!dir.exists()) dir.mkdirs()
            val nomedia = File(dir, ".nomedia")
            if (!nomedia.exists()) runCatching { nomedia.createNewFile() }

            val file = File(dir, LOG_FILE_NAME)
            if (file.isFile && file.length() >= MAX_LOG_FILE_BYTES) {
                val prev = File(dir, PREV_LOG_FILE_NAME)
                if (prev.exists()) prev.delete()
                file.renameTo(prev)
            }
            BufferedWriter(OutputStreamWriter(FileOutputStream(file, true), Charsets.UTF_8)).use { w ->
                w.write(line)
                w.newLine()
            }
            file.length()
        }.getOrDefault(0L)
    }

    /**
     * Copies a freshly exported `ai_cluster_audit.json` into a frozen T0 post-rebuild baseline file
     * (`ai_cluster_audit_t0_rebuild.json`) so subsequent user review taps never overwrite the raw
     * post-rebuild state.
     */
    fun saveFrozenBaselineFromAuditFile(auditFile: File?): File? = synchronized(fileLock) {
        if (auditFile == null || !auditFile.isFile || auditFile.length() <= 0L) return@synchronized null
        val target = resolveBaselineAuditFile() ?: return@synchronized null
        return@synchronized runCatching {
            target.parentFile?.mkdirs()
            val tmp = File(target.parentFile, "$BASELINE_AUDIT_FILE_NAME.tmp")
            auditFile.copyTo(tmp, overwrite = true)
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            val current = _stats.value
            _stats.value = current.copy(hasBaselineSnapshot = true)
            target
        }.getOrNull()
    }

    fun refreshDiskStats(): MonitorStats = synchronized(fileLock) {
        val file = resolveLogFile()
        val size = if (file != null && file.isFile) file.length() else 0L
        val hasBaseline = resolveBaselineAuditFile()?.let { it.isFile && it.length() > 0L } == true
        val existingCount = if (eventCounter.get() == 0L && size > 0L && file != null) {
            runCatching { file.useLines { seq -> seq.count().toLong() } }.getOrDefault(0L)
        } else {
            eventCounter.get()
        }
        if (existingCount > eventCounter.get()) {
            eventCounter.set(existingCount)
        }
        val updated = _stats.value.copy(
            isEnabled = enabled,
            sessionId = sessionId,
            eventCount = existingCount,
            fileSizeBytes = size,
            hasBaselineSnapshot = hasBaseline
        )
        _stats.value = updated
        updated
    }

    /** Deletes ONLY the live monitor JSONL logs and frozen T0 baseline snapshot. */
    fun clearLogs(): Boolean {
        eventCounter.set(0L)
        seqCounter.set(0L)
        sessionId = newSessionId()
        val future = writerExecutor.submit<Boolean> {
            synchronized(fileLock) {
                var ok = true
                for (f in listOfNotNull(resolveLogFile(), resolvePrevLogFile(), resolveBaselineAuditFile())) {
                    if (f.exists()) {
                        ok = runCatching { f.delete() }.getOrDefault(false) && ok
                    }
                }
                _stats.value = MonitorStats(
                    isEnabled = enabled,
                    sessionId = sessionId,
                    eventCount = 0L,
                    fileSizeBytes = 0L,
                    hasBaselineSnapshot = false
                )
                ok
            }
        }
        return runCatching { future.get(3, TimeUnit.SECONDS) }.getOrDefault(false)
    }

    /** Flushes any queued log writes (used by unit tests and clean teardown). */
    fun flushForTests(timeoutMs: Long = 3_000L): Boolean {
        val f = writerExecutor.submit {}
        return runCatching {
            f.get(timeoutMs, TimeUnit.MILLISECONDS)
            true
        }.getOrDefault(false)
    }
}
