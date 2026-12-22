package ai.klaisen.client.ui

import ai.klaisen.client.net.GuideLevel
import ai.klaisen.client.net.HudText
import ai.klaisen.client.net.PoseMessage
import ai.klaisen.client.net.ThaiText
import ai.klaisen.client.rig.PreviewMapping
import ai.klaisen.client.rig.Pt
import ai.klaisen.client.rig.RigGeometry
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

private fun Pt.offset() = Offset(x, y)

fun levelColor(l: GuideLevel): Color = when (l) {
    GuideLevel.GOOD -> Accent
    GuideLevel.NEAR -> Warn
    GuideLevel.OFF -> Danger
    GuideLevel.NEUTRAL -> Color.White
}

/**
 * The server's 2D skeleton over the preview + the neck-stretch guide:
 *  - fixed zones from the shoulder midpoint: the tolerance band (yellow) with
 *    the "on the line" band inside it (green);
 *  - the dashed target line ending in a ring where the nose should go;
 *  - the measured head line, coloured by accuracy — green on the line, yellow
 *    inside the tolerance, red outside, white while the countdown runs — plus
 *    a "เอียงอีก N°" pill at the ring (hidden in the clean view).
 */
@Composable
fun RigOverlay(pose: PoseMessage?, showHint: Boolean = true, text: HudText = ThaiText, mapping: () -> PreviewMapping?) {
    if (pose == null || pose.space != "upright_norm") return
    val measurer = rememberTextMeasurer()
    Canvas(Modifier.fillMaxSize()) {
        val m = mapping() ?: return@Canvas
        val w = size.width
        val h = size.height
        fun view(p: List<Double>?) = p?.let { m.toView(RigGeometry.pt(it), w, h) }
        val pts = pose.kps.map { m.toView(RigGeometry.pt(it), w, h) }
        val boneW = 4.dp.toPx()

        pose.guide?.let { g ->
            val o = view(g.origin)
            val tip = view(g.tip)
            val lo = view(g.lo)
            val hi = view(g.hi)
            if (o != null && tip != null && lo != null && hi != null) {
                val level = GuideLevel.of(g)
                val color = levelColor(level)
                fun wedge(a: Pt, b: Pt) = Path().apply {
                    moveTo(o.x, o.y)
                    lineTo(a.x, a.y)
                    lineTo(tip.x, tip.y)
                    lineTo(b.x, b.y)
                    close()
                }
                drawPath(wedge(lo, hi), Warn.copy(alpha = 0.18f))
                val gLo = view(g.goodLo)
                val gHi = view(g.goodHi)
                if (gLo != null && gHi != null) drawPath(wedge(gLo, gHi), Accent.copy(alpha = 0.30f))
                drawLine(
                    Color.White.copy(alpha = 0.9f), o.offset(), tip.offset(), strokeWidth = 3.dp.toPx(),
                    cap = StrokeCap.Round,
                    pathEffect = PathEffect.dashPathEffect(floatArrayOf(14.dp.toPx(), 10.dp.toPx())),
                )
                drawCircle(color, radius = 18.dp.toPx(), center = tip.offset(), style = Stroke(4.dp.toPx()))
                view(g.current)?.let { cur ->
                    drawLine(color, o.offset(), cur.offset(), strokeWidth = 7.dp.toPx(), cap = StrokeCap.Round)
                    drawCircle(color, radius = 8.dp.toPx(), center = cur.offset())
                }
                GuideLevel.hint(g, text)?.takeIf { showHint }?.let { hint ->
                    val layout = measurer.measure(
                        hint, TextStyle(color = Color.Black, fontSize = 20.sp, fontWeight = FontWeight.SemiBold),
                    )
                    val padX = 10.dp.toPx()
                    val padY = 4.dp.toPx()
                    val bw = layout.size.width + 2 * padX
                    val bh = layout.size.height + 2 * padY
                    // Beside the ring, on the side away from the shoulder midpoint.
                    val gap = 26.dp.toPx()
                    val left = (if (tip.x >= o.x) tip.x + gap else tip.x - gap - bw).coerceIn(0f, w - bw)
                    val top = (tip.y - bh / 2).coerceIn(0f, h - bh)
                    drawRoundRect(color, Offset(left, top), Size(bw, bh), CornerRadius(bh / 2, bh / 2))
                    drawText(layout, topLeft = Offset(left + padX, top + padY))
                }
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
