package ai.klaisen.client.ui

import ai.klaisen.client.audio.AuditionPlayer
import ai.klaisen.client.audio.Auditions
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle

/** Listen to the pushed coach-voice auditions on the phone's speaker. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AuditionsSheet(onDismiss: () -> Unit) {
    val context = LocalContext.current
    val files = remember { Auditions.list(context) }
    val player = remember { AuditionPlayer() }
    val playing by player.playing.collectAsStateWithLifecycle()
    DisposableEffect(Unit) { onDispose { player.stop() } }

    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            Modifier.padding(horizontal = 20.dp).navigationBarsPadding().verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Text("Coach voice auditions", style = MaterialTheme.typography.titleLarge)
            Text(
                "Tap to play · tap again to stop. Each clip reads the same line, so compare tone, age and energy. " +
                    "Then tell Claude which one to promote.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(8.dp))
            files.forEachIndexed { i, f ->
                val active = playing == f.name
                Row(
                    Modifier
                        .fillMaxWidth()
                        .clickable { player.toggle(f) }
                        .padding(vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        if (active) "■" else "▶",
                        color = if (active) Accent else MaterialTheme.colorScheme.onSurface,
                        fontSize = 22.sp,
                        modifier = Modifier.padding(end = 14.dp),
                    )
                    Column(Modifier.weight(1f)) {
                        Text(
                            Auditions.label(f.name),
                            fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                            fontSize = 17.sp,
                        )
                        Text(
                            f.name.removeSuffix(".wav"),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Text("#${i + 1}", color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                HorizontalDivider()
            }
            Spacer(Modifier.height(16.dp))
        }
    }
}
