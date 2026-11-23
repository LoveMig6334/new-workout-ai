package ai.klaisen.client.ui

import ai.klaisen.client.net.PoseMessage
import ai.klaisen.client.rig.PreviewMapping
import ai.klaisen.client.rig.Pt
import ai.klaisen.client.rig.RigGeometry
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.dp

private fun Pt.offset() = Offset(x, y)

/**
 * The server's 2D skeleton over the preview + the neck-stretch guide: a wedge
 * for the tolerance band, a dashed target line from the shoulder midpoint and
 * a ring where the nose should go. Green when in target, amber otherwise.
 */
@Composable
fun RigOverlay(pose: PoseMessage?, mapping: () -> PreviewMapping?) {
    if (pose == null || pose.space != "upright_norm") return
    Canvas(Modifier.fillMaxSize()) {
        val m = mapping() ?: return@Canvas
        val w = size.width
        val h = size.height
        val pts = pose.kps.map { m.toView(RigGeometry.pt(it), w, h) }
        val boneW = 4.dp.toPx()

        pose.guide?.let { g ->
            val o = m.toView(RigGeometry.pt(g.origin), w, h)
            val tip = m.toView(RigGeometry.pt(g.tip), w, h)
            val lo = m.toView(RigGeometry.pt(g.lo), w, h)
            val hi = m.toView(RigGeometry.pt(g.hi), w, h)
            if (o != null && tip != null && lo != null && hi != null) {
                val color = if (g.inTarget) Accent else Warn
                val wedge = Path().apply {
                    moveTo(o.x, o.y)
                    lineTo(lo.x, lo.y)
                    lineTo(tip.x, tip.y)
                    lineTo(hi.x, hi.y)
                    close()
                }
                drawPath(wedge, color.copy(alpha = 0.22f))
                drawLine(
                    color, o.offset(), tip.offset(), strokeWidth = 5.dp.toPx(), cap = StrokeCap.Round,
                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(18.dp.toPx(), 10.dp.toPx())),
                )
                drawCircle(color, radius = 16.dp.toPx(), center = tip.offset(), style = Stroke(4.dp.toPx()))
            }
        }

        for ((a, b) in RigGeometry.visibleBones(pose.scores)) {
            val pa = pts.getOrNull(a) ?: continue
            val pb = pts.getOrNull(b) ?: continue
            drawLine(Color.White.copy(alpha = 0.85f), pa.offset(), pb.offset(), strokeWidth = boneW, cap = StrokeCap.Round)
        }
        pts.forEachIndexed { i, p ->
            if (p != null && (pose.scores.getOrNull(i) ?: 0.0) >= 0.3) {
                drawCircle(Color(0xFF34C77B), radius = 5.dp.toPx(), center = p.offset())
            }
        }
    }
}
