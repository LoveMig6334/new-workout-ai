package ai.klaisen.client.ui

import ai.klaisen.client.StreamViewModel
import ai.klaisen.client.camera.CameraController
import ai.klaisen.client.camera.Facing
import ai.klaisen.client.net.LinkState
import ai.klaisen.client.net.LinkStatus
import android.app.Activity
import androidx.camera.view.PreviewView
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle

/** Full-bleed camera preview + the routine HUD (see [ai.klaisen.client.net.Hud]) + ▶/⏸. */
@Composable
fun StreamScreen(vm: StreamViewModel) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val link by vm.link.collectAsStateWithLifecycle()
    val state by vm.serverState.collectAsStateWithLifecycle()
    val hud by vm.hud.collectAsStateWithLifecycle()
    val cue by vm.cue.collectAsStateWithLifecycle()
    val pose by vm.pose.collectAsStateWithLifecycle()
    val settings by vm.settings.collectAsStateWithLifecycle()
    val cameraError by vm.cameraError.collectAsStateWithLifecycle()
    val clean by vm.clean.collectAsStateWithLifecycle()
    val controller = remember { CameraController(context) }
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    val view = LocalView.current
    DisposableEffect(Unit) {
        view.keepScreenOn = true // the phone sits on a stand for the whole routine
        onDispose { view.keepScreenOn = false }
    }
    DisposableEffect(settings.facing, settings.resolution) {
        controller.bind(owner, previewView, settings, vm::onCameraError, vm::onFrame)
        onDispose { controller.unbind() }
    }
    DisposableEffect(Unit) { onDispose { controller.shutdown() } }
    // Clean view hides the status / navigation bars too (swipe shows them briefly).
    DisposableEffect(clean) {
        val window = (context as? Activity)?.window
        val bars = window?.let { WindowCompat.getInsetsController(it, view) }
        if (clean) {
            bars?.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            bars?.hide(WindowInsetsCompat.Type.systemBars())
        } else {
            bars?.show(WindowInsetsCompat.Type.systemBars())
        }
        onDispose { bars?.show(WindowInsetsCompat.Type.systemBars()) }
    }

    // Long-press anywhere toggles the clean view (camera + skeleton + guide, no text).
    Box(
        Modifier.fillMaxSize().background(Color.Black)
            .pointerInput(Unit) { detectTapGestures(onLongPress = { vm.toggleClean() }) },
    ) {
        AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())
        if (settings.showRig) {
            RigOverlay(pose, showHint = !clean, text = hud.lang.text) {
                vm.previewMapping(controller.previewRotation, mirror = controller.boundFacing == Facing.FRONT)
            }
        }
        if (clean) return@Box
        ToneFrame(hud.tone)
        if (hud.paused) PausedVeil(hud.lang.text)

        Column(
            Modifier.safeDrawingPadding().padding(12.dp).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            ConnectionPill(link, settings.facing)
            Row(verticalAlignment = Alignment.Top, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Box(Modifier.weight(1f)) {
                    if (state != null || link.status == LinkStatus.STREAMING) PhaseCard(hud)
                }
                if (hud.canSwitchLang) {
                    LanguageSwitch(hud.lang, enabled = link.status == LinkStatus.STREAMING) { vm.setLanguage(it) }
                }
            }
            if (hud.rotateBanner) RotateBanner(hud.lang.text)
            (cameraError ?: link.message)?.let {
                Text(
                    it,
                    color = if (link.status == LinkStatus.FAILED || cameraError != null) Danger else Warn,
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(Color(0xB3000000))
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                )
            }
        }

        hud.bigCountdown?.let { Box(Modifier.align(Alignment.Center)) { BigCountdown(it) } }
        Box(Modifier.align(Alignment.Center)) { CueToast(cue.takeIf { hud.summary == null }) }
        hud.summary?.let {
            Box(Modifier.align(Alignment.Center).padding(16.dp)) { SummaryCard(hud.lang.text, it) }
        }

        Column(
            Modifier.align(Alignment.BottomCenter).safeDrawingPadding().padding(16.dp).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            if (hud.progress != null || hud.score != null) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.Bottom) {
                    hud.progress?.let { ProgressRing(it, hud.progressLabel, hud.tone) }
                    Spacer(Modifier.weight(1f))
                    hud.score?.let { ScoreCard(hud.lang.text, it, hud.angleLabel, hud.tone) }
                }
            }
            if (hud.summary == null) hud.coachText?.let { CoachCard(it) }
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp, Alignment.CenterHorizontally),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                hud.control?.let { c ->
                    Button(
                        onClick = { vm.control(c) },
                        enabled = link.status == LinkStatus.STREAMING,
                        modifier = Modifier.height(64.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = Accent, contentColor = Color(0xFF00210F)),
                    ) { Text(c.label(hud.lang.text), fontSize = 24.sp, fontWeight = FontWeight.SemiBold) }
                }
                Button(
                    onClick = vm::disconnect,
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xCC222826), contentColor = Color.White),
                ) { Text(if (link.status == LinkStatus.FAILED) "Back" else "Disconnect") }
            }
        }
    }
}

@Composable
private fun ConnectionPill(link: LinkState, facing: Facing) {
    val (dot, label) = when (link.status) {
        LinkStatus.STREAMING -> Accent to "Streaming"
        LinkStatus.CONNECTING -> Warn to "Connecting…"
        LinkStatus.RECONNECTING -> Warn to "Reconnecting…"
        LinkStatus.FAILED -> Danger to "Stopped"
        LinkStatus.IDLE -> Color.Gray to "Idle"
    }
    Row(
        Modifier
            .clip(RoundedCornerShape(50))
            .background(Color(0xB3000000))
            .padding(horizontal = 12.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Box(Modifier.size(10.dp).clip(CircleShape).background(dot))
        val rtt = link.rttMs?.let { "rtt $it ms" } ?: "rtt —"
        val glass = link.glassMs?.let { " · g2s $it ms" } ?: ""
        val details = if (link.status == LinkStatus.STREAMING) {
            " · %.0f fps · %.1f Mbit/s · %s%s · skipped %d".format(link.fps, link.mbps, rtt, glass, link.skipped)
        } else {
            ""
        }
        Text(
            "$label$details · ${if (facing == Facing.FRONT) "front" else "back"}",
            color = Color.White,
            style = MaterialTheme.typography.labelMedium,
        )
    }
}
