package com.luminagallery.drive.data.repository.ai

import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Keeps faces whole in a cutout. A segmenter works on pixels and happily slices a forehead, an ear
 * or half a neighbour's face; people never want that. Every face the mask touches is therefore
 * decided as one unit: it comes along completely (with its hair), or it is left behind completely.
 *
 * All boxes are fractions of the full photo. Masks may cover only a crop of it.
 */
internal object FaceCompletenessGuard {
    enum class Decision { KEEP_WHOLE, LEAVE_OUT, UNTOUCHED }

    /** Head-and-hair probabilities for one face, or just the face oval when [alpha] is null. */
    class Head(
        val face: PersonMemoryEngine.FaceBox,
        val region: PersonMemoryEngine.FaceBox = face,
        val alpha: FloatArray? = null,
        val width: Int = 0,
        val height: Int = 0
    )

    class Result(
        val alpha: FloatArray,
        val width: Int,
        val height: Int,
        val box: PersonMemoryEngine.FaceBox,
        /** Pixels that later edge refinement is not allowed to thin out. */
        val core: FloatArray?
    )

    /**
     * @param coverage share of the face already inside the mask.
     * @param tapped the finger was on this face, so it is wanted no matter how poor the mask is.
     * @param personTarget false when the user lifted an object or animal and faces are bystanders.
     */
    fun decide(coverage: Float, tapped: Boolean, personTarget: Boolean, hasTap: Boolean): Decision {
        if (tapped && personTarget) return Decision.KEEP_WHOLE
        val keepFrom = when {
            !personTarget -> 0.80f
            hasTap -> 0.45f
            else -> 0.30f
        }
        return when {
            coverage >= keepFrom -> Decision.KEEP_WHOLE
            coverage > 0.015f -> Decision.LEAVE_OUT
            else -> Decision.UNTOUCHED
        }
    }

    /** Share of the face oval that is selected. Parts outside the mask's crop count as missing. */
    fun coverage(
        alpha: FloatArray,
        width: Int,
        height: Int,
        box: PersonMemoryEngine.FaceBox,
        face: PersonMemoryEngine.FaceBox
    ): Float {
        var hit = 0f
        var total = 0
        val steps = 24
        for (gy in 0 until steps) for (gx in 0 until steps) {
            val fx = (gx + 0.5f) / steps
            val fy = (gy + 0.5f) / steps
            val ox = (fx - 0.5f) * 2f
            val oy = (fy - 0.5f) * 2f
            if (ox * ox + oy * oy > 0.92f) continue
            total++
            hit += sample(alpha, width, height, box, face.left + fx * face.width, face.top + fy * face.height)
        }
        return if (total == 0) 0f else hit / total
    }

    fun complete(
        alpha: FloatArray,
        width: Int,
        height: Int,
        box: PersonMemoryEngine.FaceBox,
        keep: List<Head>,
        leaveOut: List<Head>
    ): Result {
        if (keep.isEmpty() && leaveOut.isEmpty()) return Result(alpha, width, height, box, null)

        // A crop around the detected body often stops at the hairline. Make room for whole heads.
        var l = box.left
        var t = box.top
        var r = box.right
        var b = box.bottom
        for (head in keep) {
            val need = occupied(head)
            l = min(l, need.left); t = min(t, need.top); r = max(r, need.right); b = max(b, need.bottom)
        }
        val outBox = PersonMemoryEngine.FaceBox(l.coerceIn(0f, 1f), t.coerceIn(0f, 1f), r.coerceIn(0f, 1f), b.coerceIn(0f, 1f))
        val grown = outBox != box
        val shrink = if (grown) {
            min(1f, MAX_SIDE / max(width * outBox.width / box.width, height * outBox.height / box.height))
        } else 1f
        val w = if (grown) ceil(width * outBox.width / box.width * shrink).toInt().coerceAtLeast(width.coerceAtMost(64)) else width
        val h = if (grown) ceil(height * outBox.height / box.height * shrink).toInt().coerceAtLeast(height.coerceAtMost(64)) else height

        val out = if (grown) {
            FloatArray(w * h) { i ->
                val u = outBox.left + (i % w).toFloat() / (w - 1).coerceAtLeast(1) * outBox.width
                val v = outBox.top + (i / w).toFloat() / (h - 1).coerceAtLeast(1) * outBox.height
                sample(alpha, width, height, box, u, v)
            }
        } else alpha.copyOf()
        val core = FloatArray(w * h)

        for (head in keep) paint(head, outBox, w, h) { i, probability, oval ->
            core[i] = max(core[i], max(oval, smoothstep(0.62f, 0.90f, probability)))
            out[i] = max(out[i], max(oval, smoothstep(0.42f, 0.78f, probability)))
        }
        for (head in leaveOut) paint(head, outBox, w, h) { i, probability, oval ->
            // Where two heads touch, the one being kept always wins.
            val remove = max(oval, smoothstep(0.35f, 0.65f, probability)) * (1f - core[i])
            out[i] *= 1f - remove
        }
        return Result(out, w, h, outBox, core.takeIf { keep.isNotEmpty() })
    }

    private inline fun paint(
        head: Head,
        box: PersonMemoryEngine.FaceBox,
        w: Int,
        h: Int,
        apply: (index: Int, probability: Float, oval: Float) -> Unit
    ) {
        val area = occupied(head)
        val x0 = (((area.left - box.left) / box.width) * (w - 1)).toInt().coerceIn(0, w - 1)
        val x1 = ceil(((area.right - box.left) / box.width) * (w - 1)).toInt().coerceIn(0, w - 1)
        val y0 = (((area.top - box.top) / box.height) * (h - 1)).toInt().coerceIn(0, h - 1)
        val y1 = ceil(((area.bottom - box.top) / box.height) * (h - 1)).toInt().coerceIn(0, h - 1)
        val face = head.face
        // Without a mask of the head, the oval is all there is, so it has to hold the whole face.
        val reach = 0.5f * if (head.alpha == null) FULL_OVAL else OVAL
        for (y in y0..y1) for (x in x0..x1) {
            val u = box.left + x.toFloat() / (w - 1).coerceAtLeast(1) * box.width
            val v = box.top + y.toFloat() / (h - 1).coerceAtLeast(1) * box.height
            val ox = (u - face.centerX) / (face.width * reach)
            val oy = (v - face.centerY) / (face.height * reach)
            val oval = 1f - smoothstep(0.84f, 1.08f, ox * ox + oy * oy)
            val matte = head.alpha
            val probability = if (matte == null) 0f else sample(matte, head.width, head.height, head.region, u, v)
            if (oval > 0f || probability > 0f) apply(y * w + x, probability, oval)
        }
    }

    /** Where this head actually has pixels, not the whole generous crop it was segmented in. */
    private fun occupied(head: Head): PersonMemoryEngine.FaceBox {
        val matte = head.alpha ?: return head.face
        var l = head.width
        var t = head.height
        var r = -1
        var b = -1
        for (y in 0 until head.height) for (x in 0 until head.width) {
            if (matte[y * head.width + x] >= 0.42f) {
                l = min(l, x); r = max(r, x); t = min(t, y); b = max(b, y)
            }
        }
        if (r < 0) return head.face
        val sx = head.region.width / (head.width - 1).coerceAtLeast(1)
        val sy = head.region.height / (head.height - 1).coerceAtLeast(1)
        return PersonMemoryEngine.FaceBox(
            min(head.face.left, head.region.left + (l - 1) * sx).coerceIn(0f, 1f),
            min(head.face.top, head.region.top + (t - 1) * sy).coerceIn(0f, 1f),
            max(head.face.right, head.region.left + (r + 1) * sx).coerceIn(0f, 1f),
            max(head.face.bottom, head.region.top + (b + 1) * sy).coerceIn(0f, 1f)
        )
    }

    private fun sample(
        map: FloatArray,
        w: Int,
        h: Int,
        box: PersonMemoryEngine.FaceBox,
        u: Float,
        v: Float
    ): Float {
        if (u < box.left || u > box.right || v < box.top || v > box.bottom) return 0f
        val fx = ((u - box.left) / box.width.coerceAtLeast(1e-5f) * (w - 1)).coerceIn(0f, w - 1f)
        val fy = ((v - box.top) / box.height.coerceAtLeast(1e-5f) * (h - 1)).coerceIn(0f, h - 1f)
        val x0 = fx.toInt()
        val y0 = fy.toInt()
        val x1 = min(x0 + 1, w - 1)
        val y1 = min(y0 + 1, h - 1)
        val tx = fx - x0
        val ty = fy - y0
        val top = map[y0 * w + x0] * (1 - tx) + map[y0 * w + x1] * tx
        val bottom = map[y1 * w + x0] * (1 - tx) + map[y1 * w + x1] * tx
        return top * (1 - ty) + bottom * ty
    }

    private fun smoothstep(lo: Float, hi: Float, x: Float): Float {
        val t = ((x - lo) / (hi - lo)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    /** Detector boxes hug the face, so their corners are background. A slightly smaller oval is safe. */
    private const val OVAL = 0.86f
    private const val FULL_OVAL = 1.06f
    private const val MAX_SIDE = 1400f
}
