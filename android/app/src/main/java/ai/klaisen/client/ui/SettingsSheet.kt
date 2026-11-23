package ai.klaisen.client.ui

import ai.klaisen.client.StreamViewModel
import ai.klaisen.client.camera.Facing
import ai.klaisen.client.camera.StreamResolution
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

/** Camera facing, resolution, fps cap, JPEG quality. Applied on the next connect. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsSheet(vm: StreamViewModel, onDismiss: () -> Unit) {
    val s by vm.settings.collectAsStateWithLifecycle()
    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            Modifier.padding(horizontal = 20.dp).navigationBarsPadding(),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text("Camera settings", style = MaterialTheme.typography.titleLarge)

            Text("Camera", style = MaterialTheme.typography.titleSmall)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Facing.entries.forEach { f ->
                    FilterChip(
                        selected = s.facing == f,
                        onClick = { vm.saveSettings(s.copy(facing = f)) },
                        label = { Text(if (f == Facing.BACK) "Back" else "Front") },
                    )
                }
            }

            Text("Resolution", style = MaterialTheme.typography.titleSmall)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                StreamResolution.entries.forEach { r ->
                    FilterChip(
                        selected = s.resolution == r,
                        onClick = { vm.saveSettings(s.copy(resolution = r)) },
                        label = { Text(r.label) },
                    )
                }
            }

            Text("Frame rate cap", style = MaterialTheme.typography.titleSmall)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(15, 24, 30).forEach { fps ->
                    FilterChip(
                        selected = s.fps == fps,
                        onClick = { vm.saveSettings(s.copy(fps = fps)) },
                        label = { Text("$fps fps") },
                    )
                }
            }

            Text("JPEG quality ${s.jpegQuality}", style = MaterialTheme.typography.titleSmall)
            Slider(
                value = s.jpegQuality.toFloat(),
                onValueChange = { vm.saveSettings(s.copy(jpegQuality = it.roundToInt())) },
                valueRange = 50f..90f,
                steps = 7,
            )
            ToggleRow("Coach voice on the phone", "The Mac stays quiet while the phone speaks", s.coachAudio) {
                vm.saveSettings(s.copy(coachAudio = it))
            }
            ToggleRow("Show skeleton + guide line", "The server's pose and the neck-stretch target", s.showRig) {
                vm.saveSettings(s.copy(showRig = it))
            }
            Text(
                "960×540 at 30 fps, quality 70 is ~1.5 MB/s — fine on 5 GHz Wi-Fi or USB.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(16.dp))
        }
    }
}

@Composable
private fun ToggleRow(title: String, detail: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleSmall)
            Text(detail, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Switch(checked = checked, onCheckedChange = onChange)
    }
}
