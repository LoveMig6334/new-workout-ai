package ai.klaisen.client.ui

import ai.klaisen.client.net.Hud
import ai.klaisen.client.net.HudSummary
import ai.klaisen.client.net.HudText
import ai.klaisen.client.net.HudTone
import ai.klaisen.client.net.Lang
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// Sized to be read from ~1 m: the phone sits on a stand facing the user
// (front camera) for the whole routine. Thai renders with the system's
// Noto Sans Thai fallback, so no font is bundled.

private val Scrim = Color(0xB3000000)

fun toneColor(t: HudTone): Color = when (t) {
    HudTone.GOOD -> Accent
    HudTone.OFF -> Danger
    HudTone.NEUTRAL -> Color.White
}

/** ไทย / English: what the coach speaks and this screen shows. */
@Composable
fun LanguageSwitch(current: Lang, enabled: Boolean, onPick: (Lang) -> Unit) {
    Row(Modifier.clip(RoundedCornerShape(50)).background(Scrim).padding(4.dp)) {
        Lang.entries.forEach { lang ->
            val on = lang == current
            Text(
                lang.label,
                color = if (on) Color(0xFF00210F) else Color.White,
                fontSize = 16.sp,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier
                    .clip(RoundedCornerShape(50))
                    .background(if (on) Accent else Color.Transparent)
                    .selectable(selected = on, enabled = enabled, role = Role.RadioButton) { if (!on) onPick(lang) }
                    .padding(horizontal = 14.dp, vertical = 12.dp),
            )
        }
    }
}

/** Coloured frame around the whole preview: green = in target, red = off. */
@Composable
fun ToneFrame(tone: HudTone) {
    if (tone == HudTone.NEUTRAL) return
    Box(Modifier.fillMaxSize().border(6.dp, toneColor(tone).copy(alpha = 0.85f)))
}

@Composable
fun PhaseCard(hud: Hud) {
    Column(
        Modifier.clip(RoundedCornerShape(12.dp)).background(Scrim).padding(horizontal = 14.dp, vertical = 8.dp),
    ) {
        Text(hud.phaseLabel, color = Color.White, fontSize = 26.sp, fontWeight = FontWeight.SemiBold)
        hud.setLabel?.let { Text(it, color = Color(0xFFD0D8D4), fontSize = 18.sp) }
    }
}

@Composable
fun RotateBanner(t: HudText) {
    Text(
        t.faceCamera,
        color = Color.Black,
        fontSize = 22.sp,
        fontWeight = FontWeight.SemiBold,
        textAlign = TextAlign.Center,
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(Warn)
            .padding(10.dp),
    )
}

@Composable
fun BigCountdown(n: Int) {
    Text(
        n.toString(),
        color = Color.White,
        fontSize = 180.sp,
        fontWeight = FontWeight.Bold,
        modifier = Modifier.clip(RoundedCornerShape(32.dp)).background(Color(0x66000000)).padding(horizontal = 36.dp),
    )
}

/** Hold / positioning ring with the remaining seconds (or %) in the middle. */
@Composable
fun ProgressRing(progress: Float, label: String?, tone: HudTone, diameter: Dp = 150.dp) {
    val animated by animateFloatAsState(progress, tween(250), label = "ring")
    val color = toneColor(tone)
    Box(Modifier.size(diameter), contentAlignment = Alignment.Center) {
        Canvas(Modifier.fillMaxSize()) {
            val stroke = 14.dp.toPx()
            val inset = stroke / 2
            val arcSize = Size(size.width - stroke, size.height - stroke)
            drawCircle(Scrim, radius = size.minDimension / 2)
            drawArc(Color(0x40FFFFFF), 0f, 360f, false, Offset(inset, inset), arcSize, style = Stroke(stroke))
            drawArc(
                color, -90f, 360f * animated, false, Offset(inset, inset), arcSize,
                style = Stroke(stroke, cap = StrokeCap.Round),
            )
        }
        label?.let { Text(it, color = Color.White, fontSize = 44.sp, fontWeight = FontWeight.Bold) }
    }
}

@Composable
fun ScoreCard(t: HudText, score: Int, angle: String?, tone: HudTone) {
    Column(
        Modifier.clip(RoundedCornerShape(12.dp)).background(Scrim).padding(horizontal = 14.dp, vertical = 8.dp),
        horizontalAlignment = Alignment.End,
    ) {
        Text("$score", color = toneColor(tone), fontSize = 52.sp, fontWeight = FontWeight.Bold)
        Text(t.score, color = Color(0xFFD0D8D4), fontSize = 14.sp)
        angle?.let { Text(it, color = Color.White, fontSize = 18.sp) }
    }
}

@Composable
fun CoachCard(text: String) {
    Text(
        text,
        color = Color.White,
        fontSize = 24.sp,
        lineHeight = 32.sp,
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(Scrim)
            .padding(horizontal = 14.dp, vertical = 10.dp),
    )
}

@Composable
fun PausedVeil(t: HudText) {
    Box(Modifier.fillMaxSize().background(Color(0x99000000)), contentAlignment = Alignment.Center) {
        Text(t.paused, color = Color.White, fontSize = 40.sp, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
fun SummaryCard(t: HudText, s: HudSummary) {
    Column(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(Color(0xE6161A18)).padding(18.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(t.summary, color = Color.White, fontSize = 26.sp, fontWeight = FontWeight.SemiBold)
        Text("${s.average}", color = Accent, fontSize = 72.sp, fontWeight = FontWeight.Bold)
        Text(t.averageScore, color = Color(0xFFD0D8D4), fontSize = 16.sp)
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            s.setScores.forEachIndexed { i, v ->
                Column(
                    Modifier.clip(RoundedCornerShape(10.dp)).background(Color(0xFF222826)).padding(10.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Text(t.set(i + 1), color = Color(0xFFA9B4AF), fontSize = 14.sp)
                    Text("$v", color = Color.White, fontSize = 26.sp, fontWeight = FontWeight.SemiBold)
                }
            }
        }
        s.text?.let { Text(it, color = Color.White, fontSize = 18.sp, lineHeight = 26.sp) }
    }
}

@Composable
fun CueToast(text: String?) {
    var last by remember { mutableStateOf("") }
    if (text != null) last = text // keep the words on screen while fading out
    AnimatedVisibility(text != null, enter = fadeIn(), exit = fadeOut()) {
        Text(
            last,
            color = Color.Black,
            fontSize = 24.sp,
            fontWeight = FontWeight.SemiBold,
            modifier = Modifier.clip(RoundedCornerShape(50)).background(Accent).padding(horizontal = 20.dp, vertical = 10.dp),
        )
    }
}
