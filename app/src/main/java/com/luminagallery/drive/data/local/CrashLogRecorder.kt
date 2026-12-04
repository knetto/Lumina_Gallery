package com.luminagallery.drive.data.local

import android.content.Context
import android.os.Build
import com.luminagallery.drive.BuildConfig
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Lightweight, zero-overhead persistent crash recorder:
 *  - Chains cleanly to the existing system `UncaughtExceptionHandler` without altering Android's
 *    normal crash lifecycle.
 *  - Writes a bounded (`<= 12 KB`) diagnostic report to `noBackupFilesDir/last_crash.txt` so if
 *    an unexpected crash ever happens on a user's phone, they can 1-tap copy the exact stack trace
 *    and memory snapshot from Settings → On-device AI Diagnostics.
 */
object CrashLogRecorder {

    private const val CRASH_FILE_NAME = "last_crash.txt"
    private const val MAX_REPORT_CHARS = 12_000
    private val installed = AtomicBoolean(false)

    fun install(context: Context) {
        if (!installed.compareAndSet(false, true)) return
        val appContext = context.applicationContext
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
            runCatching {
                val rt = Runtime.getRuntime()
                val usedMb = ((rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)).coerceAtLeast(0L)
                val maxMb = (rt.maxMemory() / (1024L * 1024L)).coerceAtLeast(1L)
                val report = formatCrashReport(
                    versionName = BuildConfig.VERSION_NAME,
                    versionCode = BuildConfig.VERSION_CODE,
                    androidApi = Build.VERSION.SDK_INT,
                    deviceLabel = "${Build.MANUFACTURER} ${Build.MODEL}".trim(),
                    threadName = thread.name,
                    usedHeapMb = usedMb,
                    maxHeapMb = maxMb,
                    timestampEpochMs = System.currentTimeMillis(),
                    throwable = throwable
                )
                val target = File(appContext.noBackupFilesDir, CRASH_FILE_NAME)
                target.writeText(report, Charsets.UTF_8)
            }
            previous?.uncaughtException(thread, throwable)
        }
    }

    fun readLastCrashReport(context: Context): String? = runCatching {
        val file = File(context.applicationContext.noBackupFilesDir, CRASH_FILE_NAME)
        if (!file.isFile || file.length() <= 0L) return null
        file.readText(Charsets.UTF_8).trim().takeIf { it.isNotEmpty() }
    }.getOrNull()

    fun clearLastCrashReport(context: Context) {
        runCatching {
            val file = File(context.applicationContext.noBackupFilesDir, CRASH_FILE_NAME)
            if (file.exists()) file.delete()
        }
    }

    internal fun formatCrashReport(
        versionName: String,
        versionCode: Int,
        androidApi: Int,
        deviceLabel: String,
        threadName: String,
        usedHeapMb: Long,
        maxHeapMb: Long,
        timestampEpochMs: Long,
        throwable: Throwable
    ): String {
        val dateStr = runCatching {
            SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date(timestampEpochMs))
        }.getOrDefault(timestampEpochMs.toString())
        val sw = StringWriter(2048)
        PrintWriter(sw).use { pw -> throwable.printStackTrace(pw) }
        val stack = sw.toString()
        val header = buildString {
            appendLine("Lumina Gallery Crash Report")
            appendLine("Version: $versionName (code $versionCode)")
            appendLine("Device: ${deviceLabel.ifBlank { "Unknown" }} · Android API $androidApi")
            appendLine("Time: $dateStr")
            appendLine("Thread: ${threadName.ifBlank { "unknown" }}")
            appendLine("Heap: ${usedHeapMb} MB / ${maxHeapMb} MB")
            appendLine("---")
        }
        val combined = header + stack
        return if (combined.length <= MAX_REPORT_CHARS) {
            combined
        } else {
            combined.take(MAX_REPORT_CHARS - 16) + "\n...[truncated]"
        }
    }
}
