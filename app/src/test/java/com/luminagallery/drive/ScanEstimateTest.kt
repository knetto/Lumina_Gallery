package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.ScanEstimate
import com.luminagallery.drive.data.repository.ai.formatScanEta
import com.luminagallery.drive.data.repository.ai.scanPercent
import org.junit.Assert.*
import org.junit.Test

class ScanEstimateTest {
    @Test fun excludesPreviouslyIndexedPhotosAndWarmup() {
        val estimate = ScanEstimate()
        assertNull(estimate.update(800, 200, 500L))
        assertNull(estimate.update(802, 198, 2500L))
        assertEquals(190_000L, estimate.update(810, 190, 10500L))
        assertNull(estimate.update(1000, 0, 200500L))
    }

    @Test fun changingLibraryOrRestartDiscardsOldSpeed() {
        val estimate = ScanEstimate()
        estimate.update(0, 100, 0L)
        assertEquals(90_000L, estimate.update(10, 90, 10000L))
        assertNull(estimate.update(20, 200, 20000L))
        assertNull(estimate.update(0, 220, 100000L))
        assertEquals(100_000L, estimate.update(20, 200, 110000L))
    }

    @Test fun progressCannotRoundToCompleteEarly() {
        assertEquals(0, scanPercent(-4, 0))
        assertEquals(99, scanPercent(99999, 100000))
        assertEquals(100, scanPercent(Int.MAX_VALUE, Int.MAX_VALUE))
        assertEquals("Under a minute left", formatScanEta(42000))
        assertEquals("About 1 min left", formatScanEta(60000))
        assertEquals("About 1 h 30 min left", formatScanEta(5400000))
    }
}
