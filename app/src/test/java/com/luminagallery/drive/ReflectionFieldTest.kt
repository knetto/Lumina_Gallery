package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.GlassPoint
import com.luminagallery.drive.data.repository.ai.GlassSelection
import com.luminagallery.drive.data.repository.ai.GlassStroke
import com.luminagallery.drive.data.repository.ai.ReflectionField
import org.junit.Assert.*
import org.junit.Test
import java.nio.FloatBuffer

class ReflectionFieldTest {
    private fun grey(v: Int) = -0x1000000 or (v * 0x010101)

    private fun field(vararg target: Int) = ReflectionField.fromTransmission(
        ReflectionField.rgbInput(IntArray(4) { grey(100) }),
        ReflectionField.rgbInput(IntArray(4) { grey(target[it]) }), 2
    )

    @Test fun rgbPlanesAndModelScaleMatchReleaseContract() {
        val input = ReflectionField.rgbInput(intArrayOf(0xffff8000.toInt(), 0xff0020ff.toInt()))
        assertArrayEquals(floatArrayOf(1f, 0f, 128f / 255, 32f / 255, 0f, 1f), input.array(), .00001f)
        assertEquals(640, ReflectionField.SIZE)
    }

    @Test fun smallerDecoderMatchesBilinearInputAndPreservesOriginalDetail() {
        val rgb = ReflectionField.rgbInput(intArrayOf(0xffff0000.toInt(), 0xff00ff00.toInt(), grey(0), grey(255)))
        assertArrayEquals(floatArrayOf(.5f, .5f, .25f), ReflectionField.halfSizeInput(rgb, 2).array(), .00001f)
        val texture = IntArray(16) { grey(it * 15) }
        val half = ReflectionField.halfSizeInput(ReflectionField.rgbInput(texture), 4)
        val unchanged = ReflectionField.fromTransmission(half, half, 2)
        val result = texture.copyOf()
        unchanged.applyRows(result, 4, 4, 0, 4, 1f, null)
        assertArrayEquals(texture, result)
    }

    @Test fun invalidModelOutputIsRejected() {
        val input = FloatBuffer.allocate(12)
        assertThrows(IllegalArgumentException::class.java) {
            ReflectionField.fromTransmission(input, FloatBuffer.allocate(11), 2)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ReflectionField.fromTransmission(input, FloatBuffer.allocate(12).put(0, Float.NaN), 2)
        }
    }

    @Test fun correctionPreservesDetailAlphaAndUnselectedPixels() {
        val map = field(60, 60, 60, 60)
        val pixels = intArrayOf(grey(160), grey(185), 0x80112233.toInt(), grey(0), grey(225))
        map.applyRows(pixels, 2, 2, 0, 2, .5f, floatArrayOf(1f, 1f, 1f, 0f))
        assertArrayEquals(intArrayOf(grey(140), grey(165), 0x80000e1f.toInt(), grey(0), grey(225)), pixels)
        val same = pixels.copyOf()
        map.applyRows(pixels, 2, 2, 0, 2, 0f, null)
        assertArrayEquals(same, pixels)
    }

    @Test fun mappingMatchesRotationThenScreenRelativeFlips() {
        val map = field(10, 20, 30, 40)
        fun check(rotation: Int, h: Boolean, v: Boolean, vararg expected: Int) {
            val pixels = IntArray(4) { grey(100) }
            map.oriented(rotation, h, v).applyRows(pixels, 2, 2, 0, 2, 1f, null)
            assertArrayEquals(expected.map(::grey).toIntArray(), pixels)
        }
        check(0, false, false, 10, 20, 30, 40)
        check(90, false, false, 30, 10, 40, 20)
        check(180, false, false, 40, 30, 20, 10)
        check(270, false, false, 20, 40, 10, 30)
        check(90, true, false, 10, 30, 20, 40)
        check(270, false, true, 10, 30, 20, 40)
    }

    @Test fun tiledExportAndPreviewUseIdenticalPixelCenters() {
        val map = field(10, 20, 30, 40)
        val all = IntArray(35) { grey(100) }
        map.applyRows(all, 7, 5, 0, 5, 1f, null)
        assertEquals(grey(25), all[17])
        for (row in 0..4) {
            val strip = IntArray(7) { grey(100) }
            map.applyRows(strip, 7, 5, row, 1, 1f, null)
            assertArrayEquals(all.copyOfRange(row * 7, row * 7 + 7), strip)
        }
    }

    @Test fun brushSwitchesToLocalSelectionAndRestoreSubtractsFromEitherMode() {
        val auto = GlassSelection(amount = 1f)
        val stroke = GlassStroke(listOf(GlassPoint(0f, .5f), GlassPoint(1f, .5f)), .2f, false)
        val local = auto.paint(stroke)
        val mask = requireNotNull(local.mask(101, 200, 100))
        assertNull(auto.mask(101, 200, 100))
        assertTrue((0..100).all { mask[50 * 101 + it] == 1f })
        assertEquals(0f, mask[0])
        val erase = GlassStroke(listOf(GlassPoint(.5f, .5f)), .12f, true)
        val restored = requireNotNull(local.paint(erase).mask(101, 200, 100))
        assertEquals(0f, restored[50 * 101 + 50])
        assertEquals(1f, restored[50 * 101 + 10])
        val global = requireNotNull(auto.paint(erase).mask(101, 200, 100))
        assertEquals(0f, global[50 * 101 + 50])
        assertEquals(1f, global[0])
        assertTrue(global.any { it > 0f && it < 1f })
    }
}
