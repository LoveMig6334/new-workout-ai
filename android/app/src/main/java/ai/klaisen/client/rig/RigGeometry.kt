package ai.klaisen.client.rig

import kotlin.math.min

data class Pt(val x: Float, val y: Float)

data class FitRect(val left: Float, val top: Float, val width: Float, val height: Float)

/**
 * Maps the server's pose (normalized coords of the upright, unmirrored uplink
 * frame — `space: "upright_norm"`) onto the on-screen preview:
 *
 * 1. quarter-turn from the analysis frame's rotation to the preview's (non-zero
 *    only when the phone is physically turned: the UI is portrait-locked, the
 *    uplink follows the phone);
 * 2. mirror for the front camera (PreviewView mirrors it, the uplink does not);
 * 3. scale into PreviewView's FIT_CENTER rect.
 *
 * Pure, so it is JVM-tested; the Compose overlay only draws.
 */
object RigGeometry {
    /** COCO-17 bones — same pairs as `engine.overlay.SKELETON`. */
    val SKELETON = listOf(
        5 to 7, 7 to 9, 6 to 8, 8 to 10, 5 to 6, 5 to 11, 6 to 12, 11 to 12,
        11 to 13, 13 to 15, 12 to 14, 14 to 16, 0 to 1, 0 to 2, 1 to 3, 2 to 4,
    )

    fun previewTurns(analysisRotation: Int, previewRotation: Int): Int =
        (((previewRotation - analysisRotation) % 360) + 360) % 360

    /** Rotate a normalized point with its image by `degreesCw` (0/90/180/270). */
    fun rotate(p: Pt, degreesCw: Int): Pt = when (degreesCw) {
        90 -> Pt(1f - p.y, p.x)
        180 -> Pt(1f - p.x, 1f - p.y)
        270 -> Pt(p.y, 1f - p.x)
        else -> p
    }

    fun fitCenter(viewW: Float, viewH: Float, contentAspect: Float): FitRect {
        if (viewW <= 0f || viewH <= 0f || contentAspect <= 0f) return FitRect(0f, 0f, viewW, viewH)
        val scale = min(viewW / contentAspect, viewH)
        val h = scale
        val w = scale * contentAspect
        return FitRect((viewW - w) / 2f, (viewH - h) / 2f, w, h)
    }

    fun pt(xy: List<Double>?): Pt? =
        if (xy == null || xy.size < 2) null else Pt(xy[0].toFloat(), xy[1].toFloat())

    fun visibleBones(scores: List<Double?>, threshold: Double = 0.3): List<Pair<Int, Int>> {
        fun ok(i: Int) = (scores.getOrNull(i) ?: 0.0) >= threshold
        return SKELETON.filter { (a, b) -> ok(a) && ok(b) }
    }
}

/** Everything needed to place one pose on the preview. */
data class PreviewMapping(val turnsCw: Int, val mirror: Boolean, val contentAspect: Float) {
    fun toView(p: Pt?, viewW: Float, viewH: Float): Pt? {
        if (p == null) return null
        var q = RigGeometry.rotate(p, turnsCw)
        if (mirror) q = Pt(1f - q.x, q.y)
        val r = RigGeometry.fitCenter(viewW, viewH, contentAspect)
        return Pt(r.left + q.x * r.width, r.top + q.y * r.height)
    }

    companion object {
        /**
         * @param frameW raw analysis frame width (before rotation), as uplinked
         * @param analysisRotation the uplink header's rotation (makes it upright)
         * @param previewRotation the rotation PreviewView applies (sensor vs portrait)
         */
        fun of(frameW: Int, frameH: Int, analysisRotation: Int, previewRotation: Int, mirror: Boolean): PreviewMapping {
            val quarter = analysisRotation == 90 || analysisRotation == 270
            val (uw, uh) = if (quarter) frameH to frameW else frameW to frameH
            val turns = RigGeometry.previewTurns(analysisRotation, previewRotation)
            val (cw, ch) = if (turns == 90 || turns == 270) uh to uw else uw to uh
            return PreviewMapping(turns, mirror, if (ch > 0) cw.toFloat() / ch else 1f)
        }
    }
}
