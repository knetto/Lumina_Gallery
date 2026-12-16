package com.luminagallery.drive

import android.content.ComponentCallbacks2
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager
import com.luminagallery.drive.data.repository.ai.SmartRecognitionManager.Companion.MemoryTrimAction
import com.luminagallery.drive.data.repository.sync.SmartLibraryScanWorker
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ScanPowerPolicyTest {

    private fun delay(bg: Boolean, charging: Boolean, battery: Int) =
        SmartRecognitionManager.computeThermalThrottleDelayMs(
            thermalStatus = 0,
            isCharging = charging,
            isPowerSaveMode = false,
            runningInBackground = bg,
            batteryPercent = battery
        )

    @Test
    fun backgroundScan_pausesBelowBatteryFloorOnlyWhenUnplugged() {
        val pause = SmartRecognitionManager.THERMAL_PAUSE_SENTINEL_MS
        assertEquals(pause, delay(bg = true, charging = false, battery = 14))
        assertEquals(pause, delay(bg = true, charging = false, battery = 1))
        assertNotEquals(pause, delay(bg = true, charging = false, battery = 15))
        // Charging, the user watching the scan, or an unknown level never pauses.
        assertNotEquals(pause, delay(bg = true, charging = true, battery = 5))
        assertNotEquals(pause, delay(bg = false, charging = false, battery = 5))
        assertNotEquals(pause, delay(bg = true, charging = false, battery = 0))
        assertNotEquals(pause, delay(bg = true, charging = false, battery = -1))
    }

    @Suppress("DEPRECATION")
    @Test
    fun leavingTheApp_doesNotUnloadModelsMidScan() {
        assertEquals(MemoryTrimAction.RELEASE_IF_IDLE, SmartRecognitionManager.memoryTrimActionFor(ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN))
        assertEquals(MemoryTrimAction.RELEASE_IF_IDLE, SmartRecognitionManager.memoryTrimActionFor(ComponentCallbacks2.TRIM_MEMORY_BACKGROUND))
        assertEquals(MemoryTrimAction.PRESSURE, SmartRecognitionManager.memoryTrimActionFor(ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW))
        assertEquals(MemoryTrimAction.CRITICAL, SmartRecognitionManager.memoryTrimActionFor(ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL))
        assertEquals(MemoryTrimAction.CRITICAL, SmartRecognitionManager.memoryTrimActionFor(ComponentCallbacks2.TRIM_MEMORY_COMPLETE))
        assertEquals(MemoryTrimAction.NONE, SmartRecognitionManager.memoryTrimActionFor(ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE))
    }

    @Test
    fun lowBatteryPause_waitsForTheChargerInsteadOfContinuing() {
        val plan = SmartLibraryScanWorker.planOvernightContinuation(
            outcome = SmartRecognitionManager.ScanRunOutcome.PARTIAL_BATCH,
            isPausedByUser = false,
            isFullScanPending = true,
            isCharging = false,
            isOnWifi = true,
            requireWifi = false,
            isBatteryTooLow = true
        )
        assertEquals(SmartLibraryScanWorker.OvernightContinuationAction.WAIT_FOR_CHARGING_OR_WIFI, plan.action)
    }

    @Test
    fun waitingForWifi_defersCleanlyWithoutInfiniteRetrySpin() {
        assertTrue(
            SmartLibraryScanWorker.shouldDeferToNetworkConstrainedResume(
                outcome = SmartRecognitionManager.ScanRunOutcome.WAITING_FOR_WIFI,
                pendingFullScan = true,
                pausedByUser = false,
                batteryTooLow = false
            )
        )
        assertFalse(
            SmartLibraryScanWorker.shouldDeferToNetworkConstrainedResume(
                outcome = SmartRecognitionManager.ScanRunOutcome.WAITING_FOR_WIFI,
                pendingFullScan = true,
                pausedByUser = true,
                batteryTooLow = false
            )
        )
        assertFalse(
            SmartLibraryScanWorker.shouldDeferToNetworkConstrainedResume(
                outcome = SmartRecognitionManager.ScanRunOutcome.WAITING_FOR_WIFI,
                pendingFullScan = true,
                pausedByUser = false,
                batteryTooLow = true
            )
        )
        assertFalse(
            SmartLibraryScanWorker.shouldDeferToNetworkConstrainedResume(
                outcome = SmartRecognitionManager.ScanRunOutcome.PARTIAL_BATCH,
                pendingFullScan = true,
                pausedByUser = false,
                batteryTooLow = false
            )
        )
    }
}
