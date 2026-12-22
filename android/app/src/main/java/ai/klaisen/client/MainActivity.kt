package ai.klaisen.client

import ai.klaisen.client.ui.ConnectScreen
import ai.klaisen.client.ui.KlaiSenTheme
import ai.klaisen.client.ui.StreamScreen
import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.runtime.getValue
import androidx.lifecycle.compose.collectAsStateWithLifecycle

class MainActivity : ComponentActivity() {
    private val vm: StreamViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        if (savedInstanceState == null) handlePairExtra(intent)
        setContent {
            KlaiSenTheme {
                val screen by vm.screen.collectAsStateWithLifecycle()
                when (screen) {
                    Screen.CONNECT -> ConnectScreen(vm)
                    Screen.STREAM -> StreamScreen(vm)
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handlePairExtra(intent)
    }

    /**
     * `adb shell am start -n ai.klaisen.client/.MainActivity --es pair_url ws://…`
     * connects straight away — used for scripted on-device checks. Ignored
     * unless the camera permission is already granted (the UI asks for it).
     * `--ez clean true` starts in the clean view (no app text, no system bars).
     */
    private fun handlePairExtra(intent: Intent?) {
        if (intent?.hasExtra(EXTRA_CLEAN) == true) vm.setClean(intent.getBooleanExtra(EXTRA_CLEAN, false))
        val url = intent?.getStringExtra(EXTRA_PAIR_URL) ?: return
        if (checkSelfPermission(android.Manifest.permission.CAMERA) ==
            android.content.pm.PackageManager.PERMISSION_GRANTED
        ) {
            vm.connect(url)
        }
    }

    companion object {
        const val EXTRA_PAIR_URL = "pair_url"
        const val EXTRA_CLEAN = "clean"
    }
}
