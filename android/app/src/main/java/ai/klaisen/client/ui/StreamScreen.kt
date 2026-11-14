package ai.klaisen.client.ui

import ai.klaisen.client.StreamViewModel
import ai.klaisen.client.camera.CameraController
import ai.klaisen.client.camera.Facing
import ai.klaisen.client.net.LinkState
import ai.klaisen.client.net.LinkStatus
import ai.klaisen.client.net.StateMessage
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle

/** Full-bleed camera preview with the connection pill. (The routine HUD is phase 4.) */
@Composable
fun StreamScreen(vm: StreamViewModel) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val link by vm.link.collectAsStateWithLifecycle()
    val state by vm.serverState.collectAsStateWithLifecycle()
    val settings by vm.settings.collectAsStateWithLifecycle()
    val cameraError by vm.cameraError.collectAsStateWithLifecycle()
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

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())

        Column(
            Modifier.safeDrawingPadding().padding(12.dp).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            ConnectionPill(link, settings.facing)
            state?.let { RoutineLine(it) }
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

        Row(
            Modifier.align(Alignment.BottomCenter).safeDrawingPadding().padding(16.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Button(
                onClick = vm::disconnect,
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xCC222826), contentColor = Color.White),
            ) { Text(if (link.status == LinkStatus.FAILED) "Back" else "Disconnect") }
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
        val details = if (link.status == LinkStatus.STREAMING) {
            " · %.0f fps · %.1f Mbit/s · %s · skipped %d".format(link.fps, link.mbps, rtt, link.skipped)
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

/** Minimal echo of the engine state so the user can tell the Mac is listening. */
@Composable
private fun RoutineLine(s: StateMessage) {
    val text = buildString {
        append(s.status)
        if (s.phase.isNotEmpty() && s.phase != "setup") {
            append(" · ").append(s.phase)
            if (s.setsTotal > 0) append(" ${s.setIndex + 1}/${s.setsTotal}")
        }
        if (s.paused) append(" · paused")
    }
    Text(
        text,
        color = Color.White,
        style = MaterialTheme.typography.labelMedium,
        modifier = Modifier
            .clip(RoundedCornerShape(8.dp))
            .background(Color(0x80000000))
            .padding(horizontal = 10.dp, vertical = 4.dp),
    )
}
