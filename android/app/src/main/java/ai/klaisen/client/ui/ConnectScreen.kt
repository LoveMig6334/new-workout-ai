package ai.klaisen.client.ui

import ai.klaisen.client.StreamViewModel
import ai.klaisen.client.net.PairingUrl
import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.codescanner.GmsBarcodeScannerOptions
import com.google.mlkit.vision.codescanner.GmsBarcodeScanning

/** Pair with the Mac: scan the dashboard's QR, or type/pick a URL; optional USB. */
@Composable
fun ConnectScreen(vm: StreamViewModel) {
    val context = LocalContext.current
    val recent by vm.recent.collectAsStateWithLifecycle()
    var url by rememberSaveable { mutableStateOf(recent.firstOrNull().orEmpty()) }
    var usb by rememberSaveable { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    var showSettings by remember { mutableStateOf(false) }
    var showAuditions by remember { mutableStateOf(false) }
    val hasAuditions = remember { ai.klaisen.client.audio.Auditions.list(context).isNotEmpty() }

    val parsed = PairingUrl.parse(url)
    val target = parsed.getOrNull()?.let { if (usb) it.viaUsb() else it }

    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted && target != null) error = vm.connect(target.toString())
        else if (!granted) error = "Camera permission is needed to stream."
    }

    fun go() {
        val t = target ?: run {
            error = parsed.exceptionOrNull()?.message ?: "Enter the URL shown on the dashboard"
            return
        }
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            error = vm.connect(t.toString())
        } else {
            permission.launch(Manifest.permission.CAMERA)
        }
    }

    fun scan() {
        val options = GmsBarcodeScannerOptions.Builder()
            .setBarcodeFormats(Barcode.FORMAT_QR_CODE)
            .enableAutoZoom()
            .build()
        GmsBarcodeScanning.getClient(context, options).startScan()
            .addOnSuccessListener { code ->
                val raw = code.rawValue.orEmpty()
                if (PairingUrl.parse(raw).isSuccess) {
                    url = raw
                    usb = false
                    error = null
                } else {
                    error = "That QR is not a KlaiSen pairing code."
                }
            }
            .addOnFailureListener { error = "Scanner unavailable: ${it.message}" }
    }

    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(
            Modifier
                .safeDrawingPadding()
                .imePadding()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 24.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Text("KlaiSen", style = MaterialTheme.typography.headlineLarge, color = MaterialTheme.colorScheme.primary)
            Text(
                "Stream this camera to the coach on your Mac.",
                style = MaterialTheme.typography.bodyLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            Button(onClick = ::scan, modifier = Modifier.fillMaxWidth().height(56.dp)) {
                Text("Scan the QR on the dashboard")
            }

            OutlinedTextField(
                value = url,
                onValueChange = {
                    url = it
                    error = null
                },
                label = { Text("Pairing URL") },
                placeholder = { Text("ws://192.168.0.10:8765/v1/stream?token=…") },
                singleLine = true,
                textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                modifier = Modifier.fillMaxWidth(),
            )

            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Connect over USB", style = MaterialTheme.typography.titleSmall)
                    Text(
                        "For networks that block phone↔Mac. Run on the Mac: " +
                            "adb reverse tcp:${parsed.getOrNull()?.port ?: 8765} tcp:${parsed.getOrNull()?.port ?: 8765}",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(checked = usb, onCheckedChange = { usb = it })
            }

            error?.let { Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium) }

            Button(
                onClick = ::go,
                enabled = target != null,
                modifier = Modifier.fillMaxWidth().height(56.dp),
            ) {
                Text(if (target != null) "Connect to ${target.host}" else "Connect")
            }

            if (recent.isNotEmpty()) {
                HorizontalDivider()
                Text("Recent", style = MaterialTheme.typography.titleSmall)
                recent.forEach { r ->
                    Text(
                        r.substringBefore("?"),
                        style = MaterialTheme.typography.bodyMedium.copy(fontFamily = FontFamily.Monospace),
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable {
                                url = r
                                usb = PairingUrl.parse(r).getOrNull()?.isUsb == true
                                error = null
                            }
                            .padding(vertical = 8.dp),
                    )
                }
            }

            Spacer(Modifier.height(8.dp))
            Row(horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                OutlinedButton(onClick = { showSettings = true }) { Text("Camera settings") }
                TextButton(onClick = {}, enabled = false) { Text("${vm.deviceName} · v${ai.klaisen.client.BuildConfig.VERSION_NAME}") }
            }
            if (hasAuditions) {
                OutlinedButton(onClick = { showAuditions = true }, modifier = Modifier.fillMaxWidth()) {
                    Text("Voice auditions")
                }
            }
        }
    }

    if (showSettings) {
        SettingsSheet(vm, onDismiss = { showSettings = false })
    }
    if (showAuditions) {
        AuditionsSheet(onDismiss = { showAuditions = false })
    }
}
