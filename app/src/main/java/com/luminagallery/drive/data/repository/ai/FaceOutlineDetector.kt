package com.luminagallery.drive.data.repository.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.util.Log
import com.qualcomm.qti.QnnDelegate
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/** MediaPipe's face oval in mesh order, projected from the selected face back to the original photo. */
internal class FaceOutlineDetector(private val context: Context) {
    private var interpreter: Interpreter? = null
    private var qnnDelegate: QnnDelegate? = null
    private var unavailable = false

    val isUsingQnnNpu: Boolean
        get() = qnnDelegate != null
    private var reusableCrop: Bitmap? = null
    private var reusableCanvas: Canvas? = null
    private val pixels = IntArray(SIZE * SIZE)
    private val histogram = IntArray(256)
    private val inputFloats = FloatArray(SIZE * SIZE * 3)
    private val input by lazy { ByteBuffer.allocateDirect(pixels.size * 12).order(ByteOrder.nativeOrder()) }
    private val inputFloatBuf by lazy { input.asFloatBuffer() }
    private val landmarks = ByteBuffer.allocateDirect(468 * 3 * 4).order(ByteOrder.nativeOrder())
    private val presence = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)

    /**
     * Zero-extra-FLOP 3D geometry extracted directly from the already-decoded 468×3 FaceMesh tensor:
     * - `zConvexity`: nose-tip protrusion relative to cheeks & temples (normalized by inter-ocular
     *   distance; positive on real 3D faces, near-zero on flat posters/screens).
     * - `eyeAspectRatio` (EAR): vertical eyelid opening / horizontal eye width.
     * - `mouthApertureRatio` (MAR): inner lip opening / mouth width.
     */
    data class FaceMesh3DMetrics(
        val contour: List<FaceClusteringEngine.Point2D>,
        val zConvexity: Float,
        val eyeAspectRatio: Float,
        val mouthApertureRatio: Float,
        val mouthCornerLift: Float = 0f
    )

    fun confirmsLowContrastFace(source: Bitmap, box: PersonMemoryEngine.FaceBox, roll: Float): Boolean {
        if (contour(source, box, roll, normalizeContrast = true) != null) return true
        // A few pixels of eye-position error can skew a tiny upright face's roll estimate.
        return kotlin.math.abs(roll) in 2f..20f && contour(source, box, normalizeContrast = true) != null
    }

    @Synchronized
    fun contour(
        source: Bitmap,
        box: PersonMemoryEngine.FaceBox,
        rotation: Float = 0f,
        normalizeContrast: Boolean = false
    ): List<FaceClusteringEngine.Point2D>? =
        analyzeMesh3D(source, box, rotation, normalizeContrast)?.contour

    @Synchronized
    fun analyzeMesh3D(
        source: Bitmap,
        box: PersonMemoryEngine.FaceBox,
        rotation: Float = 0f,
        normalizeContrast: Boolean = false
    ): FaceMesh3DMetrics? {
        if (unavailable || !box.isValidBox) return null
        val padding = if (normalizeContrast) 1.35f else 1.5f
        val touchesHorizBorderEarly = box.left <= 0.035f || box.right >= 0.965f
        val bwPx = box.width * source.width
        val bhPx = box.height * source.height
        val effWidthPx = if (touchesHorizBorderEarly) maxOf(bwPx, bhPx * 0.75f) else bwPx
        val span = maxOf(effWidthPx, bhPx) * padding
        if (span < 12f) return null
        val targetCx = when {
            box.left <= 0.035f && source.width >= 32 -> (box.right * source.width - effWidthPx * 0.5f)
            box.right >= 0.965f && source.width >= 32 -> (box.left * source.width + effWidthPx * 0.5f)
            else -> box.centerX * source.width
        }
        val targetCy = box.centerY * source.height
        val matrix = Matrix().apply {
            postTranslate(-targetCx, -targetCy)
            postRotate(rotation)
            postScale(SIZE / span, SIZE / span)
            postTranslate(SIZE / 2f, SIZE / 2f)
        }
        val inverse = Matrix()
        if (!matrix.invert(inverse)) return null
        val crop = reusableCrop?.takeUnless { it.isRecycled }
            ?: Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888).also {
                reusableCrop = it
                reusableCanvas = Canvas(it)
            }
        val canvas = reusableCanvas ?: Canvas(crop).also { reusableCanvas = it }
        val detector = interpreter ?: try {
            context.assets.openFd("face_landmark.tflite").use { fd ->
                FileInputStream(fd.fileDescriptor).use { stream ->
                    val model = stream.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.length)
                    val verified = QnnLiteRtSupport.createInterpreterWithQnnFallback(
                        context = context,
                        modelBuffer = model,
                        modelKey = "face_landmark.tflite",
                        modelSizeBytes = model.capacity().toLong(),
                        quantizedInt8 = false,
                        cpuFallbackThreads = OnnxRuntimeSupport.optimalInferenceThreads(),
                        probeOutputVector = { interp -> probeMeshOutput(interp) }
                    )
                    qnnDelegate = verified.qnnDelegate
                    verified.interpreter.also { interpreter = it }
                }
            }
        } catch (oom: OutOfMemoryError) {
            Log.w("FaceOutline", "Mesh OOM during load", oom)
            return null
        } catch (e: Exception) {
            Log.w("FaceOutline", "Mesh unavailable, using ML Kit contours", e)
            unavailable = true
            return null
        }
        try {
            crop.eraseColor(Color.BLACK)
            val touchesAnyBorder = box.left <= 0.035f || box.right >= 0.965f ||
                box.top <= 0.035f || box.bottom >= 0.965f
            if (touchesAnyBorder && source.width >= 32 && source.height >= 32) {
                val half = span * 0.65f
                val rL = kotlin.math.floor(targetCx - half).toInt()
                val rT = kotlin.math.floor(targetCy - half).toInt()
                val rR = kotlin.math.ceil(targetCx + half).toInt()
                val rB = kotlin.math.ceil(targetCy + half).toInt()
                if ((rR - rL).toLong() * (rB - rT).toLong() <= 4_000_000L) {
                    val mirrored = BorderReflectionHelper.extractMirrorPaddedRoi(source, rL, rT, rR, rB)
                    try {
                        val mShift = Matrix(matrix).apply { preTranslate(rL.toFloat(), rT.toFloat()) }
                        canvas.drawBitmap(mirrored, mShift, paint)
                    } finally {
                        mirrored.recycle()
                    }
                } else {
                    canvas.drawBitmap(source, matrix, paint)
                }
            } else {
                canvas.drawBitmap(source, matrix, paint)
            }
            crop.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
            if (normalizeContrast) {
                histogram.fill(0)
                for (i in pixels.indices) {
                    val rgb = pixels[i]
                    val luma = (77 * ((rgb ushr 16) and 255) + 150 * ((rgb ushr 8) and 255) + 29 * (rgb and 255)) ushr 8
                    pixels[i] = luma
                    histogram[luma]++
                }
                val tail = pixels.size / 100
                var low = 0
                var high = 255
                var below = histogram[low]
                var above = histogram[high]
                while (low < high && below <= tail) {
                    low++
                    below += histogram[low]
                }
                while (high > low && above <= tail) {
                    high--
                    above += histogram[high]
                }
                if (high - low < 24) return null
                val invRange = 1f / (high - low).toFloat()
                var o = 0
                for (luma in pixels) {
                    val value = ((luma - low) * invRange).coerceIn(0f, 1f)
                    inputFloats[o++] = value
                    inputFloats[o++] = value
                    inputFloats[o++] = value
                }
            } else {
                var o = 0
                val inv255 = 1f / 255f
                for (rgb in pixels) {
                    inputFloats[o++] = ((rgb ushr 16) and 255) * inv255
                    inputFloats[o++] = ((rgb ushr 8) and 255) * inv255
                    inputFloats[o++] = (rgb and 255) * inv255
                }
            }
            inputFloatBuf.clear()
            inputFloatBuf.put(inputFloats)
            inputFloatBuf.rewind()
            input.rewind()
            landmarks.clear()
            presence.clear()
            detector.runForMultipleInputsOutputs(arrayOf(input), mapOf(0 to landmarks, 1 to presence))
            if (!(presence.getFloat(0) >= 2.197225f)) return null // sigmoid(logit) >= 0.90
            val xy = FloatArray(OVAL.size * 2)
            for ((i, vertex) in OVAL.withIndex()) {
                xy[2 * i] = landmarks.getFloat(vertex * 12)
                xy[2 * i + 1] = landmarks.getFloat(vertex * 12 + 4)
            }
            inverse.mapPoints(xy)
            val points = OVAL.indices.map { i ->
                FaceClusteringEngine.Point2D(
                    (xy[2 * i] / source.width).coerceIn(0f, 1f),
                    (xy[2 * i + 1] / source.height).coerceIn(0f, 1f)
                )
            }
            if (!FaceClusteringEngine.isValidFaceContourForBox(points, box)) return null

            fun lx(idx: Int): Float = landmarks.getFloat(idx * 12)
            fun ly(idx: Int): Float = landmarks.getFloat(idx * 12 + 4)
            fun lz(idx: Int): Float = landmarks.getFloat(idx * 12 + 8)
            fun dist2d(a: Int, b: Int): Float =
                kotlin.math.hypot((lx(a) - lx(b)).toDouble(), (ly(a) - ly(b)).toDouble()).toFloat()

            val interOcular = dist2d(33, 263).coerceAtLeast(1e-3f)
            // In MediaPipe FaceMesh Z is negative toward the camera; positive zConvexity = 3D nose protrusion.
            val perimeterMeanZ = (lz(234) + lz(454) + lz(127) + lz(356)) * 0.25f
            val zConvexity = ((perimeterMeanZ - lz(1)) / interOcular).coerceIn(-1f, 2f)

            val leftEyeW = dist2d(33, 133).coerceAtLeast(1e-3f)
            val leftEyeH = dist2d(159, 145)
            val rightEyeW = dist2d(362, 263).coerceAtLeast(1e-3f)
            val rightEyeH = dist2d(386, 374)
            val ear = (0.5f * (leftEyeH / leftEyeW + rightEyeH / rightEyeW)).coerceIn(0f, 1.5f)

            val mouthW = dist2d(78, 308).coerceAtLeast(1e-3f)
            val mouthH = dist2d(13, 14)
            val mar = (mouthH / mouthW).coerceIn(0f, 2.0f)
            // Positive mouthCornerLift indicates upturned smiling mouth corners (landmarks 61/291 vs 13/14)
            val outerMouthW = dist2d(61, 291).coerceAtLeast(1e-3f)
            val centerMouthY = (ly(13) + ly(14)) * 0.5f
            val cornersMouthY = (ly(61) + ly(291)) * 0.5f
            val mouthCornerLift = ((centerMouthY - cornersMouthY) / outerMouthW).coerceIn(-0.6f, 0.6f)
            if (!zConvexity.isFinite() || !ear.isFinite() || !mar.isFinite() || !mouthCornerLift.isFinite()) return null

            return FaceMesh3DMetrics(
                contour = points,
                zConvexity = zConvexity,
                eyeAspectRatio = ear,
                mouthApertureRatio = mar,
                mouthCornerLift = mouthCornerLift
            )
        } catch (oom: OutOfMemoryError) {
            Log.w("FaceOutline", "Mesh inference OOM", oom)
            return null
        } catch (e: Exception) {
            Log.w("FaceOutline", "Mesh inference error on bitmap", e)
            return null
        }
    }

    private fun probeMeshOutput(interp: Interpreter): FloatArray? {
        val probeIn = ByteBuffer.allocateDirect(SIZE * SIZE * 12).order(ByteOrder.nativeOrder())
        for (i in 0 until SIZE * SIZE * 3) probeIn.putFloat(((i % 29) - 14) * 0.03f + 0.5f)
        probeIn.rewind()
        val probeLm = ByteBuffer.allocateDirect(468 * 3 * 4).order(ByteOrder.nativeOrder())
        val probePres = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
        interp.runForMultipleInputsOutputs(arrayOf(probeIn), mapOf(0 to probeLm, 1 to probePres))
        val out = FloatArray(OVAL.size * 2 + 1)
        for ((i, vertex) in OVAL.withIndex()) {
            out[2 * i] = probeLm.getFloat(vertex * 12)
            out[2 * i + 1] = probeLm.getFloat(vertex * 12 + 4)
        }
        out[OVAL.size * 2] = probePres.getFloat(0)
        return out.takeIf { it.all { v -> v.isFinite() } }
    }

    @Synchronized
    fun close() {
        runCatching { interpreter?.close() }
        runCatching { qnnDelegate?.close() }
        interpreter = null
        qnnDelegate = null
        reusableCrop?.recycle()
        reusableCrop = null
        reusableCanvas = null
        unavailable = false
    }

    private companion object {
        const val SIZE = 192
        // FACEMESH_FACE_OVAL from MediaPipe face_mesh_connections.py (Apache 2.0).
        val OVAL = intArrayOf(10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,
            400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109)
    }
}
