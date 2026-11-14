package ai.klaisen.client

import ai.klaisen.client.camera.FrameEncoder
import ai.klaisen.client.camera.StreamSettings
import ai.klaisen.client.data.SettingsStore
import ai.klaisen.client.net.CameraInfo
import ai.klaisen.client.net.ControlAction
import ai.klaisen.client.net.FpsThrottle
import ai.klaisen.client.net.FrameHeader
import ai.klaisen.client.net.HelloMessage
import ai.klaisen.client.net.LinkState
import ai.klaisen.client.net.PairingUrl
import ai.klaisen.client.net.Protocol
import ai.klaisen.client.net.StateMessage
import ai.klaisen.client.net.StreamClient
import ai.klaisen.client.net.encodeFrame
import android.app.Application
import android.os.Build
import android.provider.Settings
import android.util.Log
import androidx.camera.core.ImageProxy
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

enum class Screen { CONNECT, STREAM }

class StreamViewModel(app: Application) : AndroidViewModel(app) {
    private val store = SettingsStore(app)
    private val client = StreamClient(viewModelScope)
    private val encoder = FrameEncoder()

    val settings: StateFlow<StreamSettings> =
        store.settings.stateIn(viewModelScope, SharingStarted.Eagerly, StreamSettings())
    val recent: StateFlow<List<String>> =
        store.recent.stateIn(viewModelScope, SharingStarted.Eagerly, emptyList())
    val link: StateFlow<LinkState> = client.link
    val serverState: StateFlow<StateMessage?> = client.serverState

    private val _screen = MutableStateFlow(Screen.CONNECT)
    val screen: StateFlow<Screen> = _screen.asStateFlow()

    private val _cameraError = MutableStateFlow<String?>(null)
    val cameraError: StateFlow<String?> = _cameraError.asStateFlow()

    @Volatile private var throttle = FpsThrottle(30)
    @Volatile private var quality = 70
    @Volatile private var frontCamera = false

    val deviceName: String = run {
        val named = Settings.Global.getString(app.contentResolver, Settings.Global.DEVICE_NAME)
        if (!named.isNullOrBlank()) named else "${Build.MANUFACTURER} ${Build.MODEL}"
    }

    fun connect(rawUrl: String): String? {
        val url = PairingUrl.parse(rawUrl).getOrElse { return it.message }
        val s = settings.value
        throttle = FpsThrottle(s.fps)
        quality = s.jpegQuality
        frontCamera = s.facing == ai.klaisen.client.camera.Facing.FRONT
        _cameraError.value = null
        viewModelScope.launch { store.remember(url.toString()) }
        client.connect(
            url.toString(),
            HelloMessage(
                device = deviceName,
                app = BuildConfig.VERSION_NAME,
                camera = CameraInfo(
                    facing = if (frontCamera) "front" else "back",
                    w = s.resolution.width,
                    h = s.resolution.height,
                    fps = s.fps,
                ),
            ),
        )
        _screen.value = Screen.STREAM
        return null
    }

    fun disconnect() {
        client.disconnect()
        _screen.value = Screen.CONNECT
    }

    fun control(action: ControlAction) = client.sendControl(action)

    fun saveSettings(s: StreamSettings) = viewModelScope.launch { store.save(s) }

    fun onCameraError(message: String) {
        _cameraError.value = message
    }

    /** Analyzer thread. Always closes the frame. */
    fun onFrame(image: ImageProxy) {
        try {
            if (!throttle.allow(System.currentTimeMillis())) return
            client.sendFrame { seq ->
                val encoded = encoder.encode(image, quality)
                val header = FrameHeader(
                    seq = seq,
                    captureTsUs = image.imageInfo.timestamp / 1000,
                    width = encoded.width,
                    height = encoded.height,
                    rotation = image.imageInfo.rotationDegrees,
                    flags = if (frontCamera) Protocol.FLAG_FRONT_CAMERA else 0,
                )
                encodeFrame(header, encoded.jpeg, encoded.length)
            }
        } catch (e: Exception) {
            Log.w("KlaiSen", "frame dropped: ${e.message}")
        } finally {
            image.close()
        }
    }

    override fun onCleared() {
        client.disconnect()
    }
}
