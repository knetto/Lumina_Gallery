package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.AiClusterAuditExporter
import com.luminagallery.drive.data.repository.ai.LiveAiRecognitionMonitor
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class LiveAiRecognitionMonitorTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun disabledMonitor_neverInvokesBuilderOrCreatesFiles() {
        val dir = tempFolder.newFolder("diag_disabled")
        val monitor = LiveAiRecognitionMonitor(context = null, diagnosticsDirOverride = dir)

        var builderInvoked = false
        monitor.record("FACE_ASSIGN") {
            builderInvoked = true
            str("outcome", "MATCH_PRIMARY")
        }
        monitor.recordTrace("item_1|IMG_001.jpg", "G2_DROP idx=0")
        assertTrue(monitor.flushForTests())

        assertFalse("Disabled monitor must short-circuit before invoking lambda", builderInvoked)
        assertFalse(File(dir, LiveAiRecognitionMonitor.LOG_FILE_NAME).exists())
        assertEquals(0L, monitor.stats.value.eventCount)
    }

    @Test
    fun enabledMonitor_writesStructuredJsonl_escapesStrings_andTracksStats() {
        val dir = tempFolder.newFolder("diag_enabled")
        val monitor = LiveAiRecognitionMonitor(context = null, diagnosticsDirOverride = dir)

        monitor.setEnabled(true, appVersion = "2.10.15", modelsSummary = "AdaFace-IR101 + LVFace-S")
        monitor.record("USER_MERGE_ACCEPT") {
            str("via", "MERGE_PROMPT")
            str("targetName", "Jane \"O'Neil\"\nTest")
            float("centroidSim", 0.6425f)
            float("ignoredNaN", Float.NaN)
            int("targetCount", 12)
            bool("sameOuting", true)
        }
        monitor.recordTrace("media_42|IMG_2026.jpg", "PB3_DROP idx=2 reason=passerby")
        assertTrue(monitor.flushForTests())

        val logFile = File(dir, LiveAiRecognitionMonitor.LOG_FILE_NAME)
        assertTrue("JSONL log file must exist", logFile.isFile)
        assertTrue(".nomedia must be created inside diagnostics dir", File(dir, ".nomedia").isFile)

        val lines = logFile.readLines()
        assertEquals("Expect session start + user merge + trace lines", 3, lines.size)
        assertTrue(lines[0].contains("\"type\":\"MONITOR_SESSION_START\""))
        assertTrue(lines[0].contains("\"appVersion\":\"2.10.15\""))

        val mergeLine = lines[1]
        assertTrue(mergeLine.contains("\"type\":\"USER_MERGE_ACCEPT\""))
        assertTrue(mergeLine.contains("\"targetName\":\"Jane \\\"O'Neil\\\"\\nTest\""))
        assertTrue(mergeLine.contains("\"centroidSim\":0.6425"))
        assertFalse("NaN floats must be omitted so JSON remains valid", mergeLine.contains("ignoredNaN"))
        assertTrue(mergeLine.contains("\"targetCount\":12"))
        assertTrue(mergeLine.contains("\"sameOuting\":true"))

        val traceLine = lines[2]
        assertTrue(traceLine.contains("\"type\":\"TRACE\""))
        assertTrue(traceLine.contains("\"itemId\":\"media_42\""))
        assertTrue(traceLine.contains("\"file\":\"IMG_2026.jpg\""))
        assertTrue(traceLine.contains("PB3_DROP idx=2 reason=passerby"))

        val stats = monitor.stats.value
        assertTrue(stats.isEnabled)
        assertEquals(3L, stats.eventCount)
        assertTrue(stats.fileSizeBytes > 0L)
        assertEquals("TRACE", stats.lastEventType)
    }

    @Test
    fun frozenBaselineAndClearLogs_preserveRegularAuditFile() {
        val dir = tempFolder.newFolder("diag_baseline")
        val monitor = LiveAiRecognitionMonitor(context = null, diagnosticsDirOverride = dir)

        val regularAudit = File(dir, AiClusterAuditExporter.AUDIT_FILE_NAME).apply {
            writeText("{\"meta\":{\"test\":true}}", Charsets.UTF_8)
        }
        monitor.setEnabled(true)
        monitor.startNewSessionMarker("REBUILD_START") {
            bool("preserveNames", true)
        }
        val baseline = monitor.saveFrozenBaselineFromAuditFile(regularAudit)
        assertTrue(monitor.flushForTests())

        assertNotNull(baseline)
        assertTrue(baseline!!.isFile)
        assertEquals(regularAudit.readText(), baseline.readText())
        assertTrue(monitor.stats.value.hasBaselineSnapshot)

        assertTrue(monitor.clearLogs())
        assertFalse(File(dir, LiveAiRecognitionMonitor.LOG_FILE_NAME).exists())
        assertFalse(File(dir, LiveAiRecognitionMonitor.BASELINE_AUDIT_FILE_NAME).exists())
        assertTrue("Clearing live monitor logs must never delete ai_cluster_audit.json", regularAudit.isFile)
        assertEquals(0L, monitor.stats.value.eventCount)
        assertFalse(monitor.stats.value.hasBaselineSnapshot)
    }
}
