package ai.klaisen.client.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

val Accent = Color(0xFF34C77B)
val Warn = Color(0xFFF2B33D)
val Danger = Color(0xFFE5534B)

private val Scheme = darkColorScheme(
    primary = Accent,
    onPrimary = Color(0xFF00210F),
    secondary = Color(0xFF8FD3B0),
    background = Color(0xFF0E1110),
    surface = Color(0xFF161A18),
    surfaceVariant = Color(0xFF222826),
    onSurface = Color(0xFFE6ECE9),
    onSurfaceVariant = Color(0xFFA9B4AF),
    error = Danger,
)

/** Dark only: the app is used propped up on a stand, often in a dim room. */
@Composable
fun KlaiSenTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = Scheme, content = content)
}
