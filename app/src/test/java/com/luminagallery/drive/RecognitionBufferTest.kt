package com.luminagallery.drive

import com.luminagallery.drive.data.repository.ai.FaceEmbeddingEngine
import com.luminagallery.drive.data.repository.ai.PetVisualEmbeddingEngine
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RecognitionBufferTest {
    @Test fun adaFaceTrialAssetAndPreL2FusionPreferSharperViews() {
        assertEquals("adaface_ir_101_fp16.onnx", FaceEmbeddingEngine.ADAFACE_101_ASSET_NAME)
        val crisp = FloatArray(512).apply { this[0] = 24f }
        val blurry = FloatArray(512).apply { this[1] = 10f }
        val fused = FaceEmbeddingEngine.fusePreL2NormWeightedEmbeddings(listOf(crisp to 1f, blurry to 1f))
        assertTrue(fused[0] > fused[1] * 2f)
    }

    @Test fun adaFaceTrialBatchMatchesVerifierInput() {
        val pixels = intArrayOf(0xff1020e0.toInt(), 0xffc04010.toInt(), 0xff527e6a.toInt(), 0xff8a94b4.toInt())
        val dst = java.nio.FloatBuffer.allocate(24)
        FaceEmbeddingEngine.writeFaceViews(pixels, 2, 2, dst, 0, includeFlip = true, bgr = true)
        val expected = com.luminagallery.drive.data.repository.ai.AdaFaceVerifier.bgrPair(pixels, 2)
        assertArrayEquals(expected, dst.array(), 1e-6f)
    }

    @Test fun mirroredBatchMatchesIndependentNormalization() {
        val rng = Random(31)
        for ((w, h) in listOf(112 to 112, 5 to 3)) {
            val plane = w * h
            val pixels = IntArray(plane) { rng.nextInt() }
            for (flip in listOf(false, true)) {
                val offset = 6 * plane
                val expected = FloatArray(12 * plane)
                val dst = ByteBuffer.allocateDirect(expected.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
                FaceEmbeddingEngine.writeFaceViews(pixels, w, h, dst, offset, flip)
                for (view in 0..(if (flip) 1 else 0)) {
                    for (i in pixels.indices) {
                        val src = if (view == 0) i else (i / w + 1) * w - 1 - i % w
                        for (c in 0..2) {
                            val channel = (pixels[src] ushr (16 - 8 * c)) and 255
                            expected[offset + (view * 3 + c) * plane + i] = (channel - 127.5f) * (1f / 127.5f)
                        }
                    }
                }
                assertArrayEquals(expected, FloatArray(expected.size).also { dst.get(it) }, 0f)
            }
        }
    }

    @Test fun pooledPetVectorsDoNotAliasReusedTokenStorage() {
        val rng = Random(42)
        for (tokens in listOf(257, 261)) {
            val dim = 768
            val weights = FloatArray(256) { rng.nextFloat() }
            val batch = FloatArray(tokens * dim * 2) { rng.nextFloat() - .5f }
            fun pool(view: FloatArray) = PetVisualEmbeddingEngine.poolDinoClsAndMaskedPatches(view, tokens, dim, weights)
            val first = pool(batch)
            val second = pool(batch.copyOfRange(batch.size / 2, batch.size))
            val shared = FloatArray(batch.size / 2)
            val buffer = java.nio.FloatBuffer.wrap(batch)
            buffer.get(shared)
            val a = pool(shared)
            buffer.get(shared)
            val b = pool(shared)
            shared.fill(Float.NaN)
            assertArrayEquals(first, a, 0f)
            assertArrayEquals(second, b, 0f)
        }
    }
}
