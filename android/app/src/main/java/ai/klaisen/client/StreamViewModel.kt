package ai.klaisen.client

import ai.klaisen.client.audio.CoachVoice
import ai.klaisen.client.camera.FrameEncoder
import ai.klaisen.client.camera.StreamSettings
import ai.klaisen.client.data.SettingsStore
import ai.klaisen.client.net.CameraInfo
import ai.klaisen.client.net.ControlAction
import ai.klaisen.client.net.EncodeTimings
import ai.klaisen.client.net.FpsThrottle
import ai.klaisen.client.net.FrameHeader
import ai.klaisen.client.net.HelloMessage
import ai.klaisen.client.net.Hud
import ai.klaisen.client.net.HudControl
import ai.klaisen.client.net.Lang
import ai.klaisen.client.net.LinkState
import ai.klaisen.client.net.PairingUrl
import ai.klaisen.client.net.PoseMessage
import ai.klaisen.client.net.Protocol
import ai.klaisen.client.net.StateMessage
import ai.klaisen.client.net.StreamClient
import ai.klaisen.client.net.cueFor
import ai.klaisen.client.net.encodeFrame
import ai.klaisen.client.net.statsLine
import ai.klaisen.client.rig.PreviewMapping
import android.app.Application
import android.os.Build
import android.provider.Settings
import android.util.Log
import androidx.camera.core.ImageProxy
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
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
    val pose: StateFlow<PoseMessage?> = client.pose
    private val voice = CoachVoice(app, viewModelScope)

    /** Raw size + rotation of the last uplinked frame (analyzer thread writes). */
    @Volatile private var frameGeometry: Triple<Int, Int, Int>? = null
    val hud: StateFlow<Hud> = combine(serverState, settings) { state, s -> Hud.from(state, Lang.of(s.language) ?: Lang.TH) }
        .stateIn(viewModelScope, SharingStarted.Eagerly, Hud.from(null))

    /** A short toast for set results / calibration, cleared after [CUE_MS]. */
    private val _cue = MutableStateFlow<String?>(null)
    val cue: StateFlow<String?> = _cue.asStateFlow()
    private var cueJob: Job? = null

    private val _screen = MutableStateFlow(Screen.CONNECT)
    val screen: StateFlow<Screen> = _screen.asStateFlow()

    /** Clean view: camera + skeleton + guide only, no text (screenshots). Not persisted. */
    private val _clean = MutableStateFlow(false)
    val clean: StateFlow<Boolean> = _clean.asStateFlow()
    fun setClean(on: Boolean) { _clean.value = on }
    fun toggleClean() { _clean.value = !_clean.value }

    private val _cameraError = MutableStateFlow<String?>(null)
    val cameraError: StateFlow<String?> = _cameraError.asStateFlow()

    init {
        viewModelScope.launch { // remember the server's language for the next cold start
            serverState.map { it?.language }.distinctUntilChanged().collect { wire ->
                if (Lang.of(wire) != null) store.saveLanguage(wire!!)
            }
        }
        viewModelScope.launch {
            client.audio.collect { clip -> if (settings.value.coachAudio) voice.enqueue(clip) }
        }
        viewModelScope.launch {
            client.events.collect { ev ->
                val text = cueFor(ev, hud.value.lang.text) ?: return@collect
                cueJob?.cancel()
                _cue.value = text
                cueJob = launch {
                    delay(CUE_MS)
                    _cue.value = null
                }
            }
        }
    }

    @Volatile private var throttle = FpsThrottle(30)
    @Volatile private var quality = 70
    @Volatile private var frontCamera = false
    private val timings = EncodeTimings()
    private var statsWindowStart = 0L // analyzer thread only

    val deviceName: String = run {
        val named = Settings.Global.getString(app.contentResolver, Settings.Global.DEVICE_NAME)
        if (!named.isNullOrBlank()) named else "${Build.MANUFACTURER} ${Build.MODEL}"
    }

    fun connect(rawUrl: String): String? {
        val url = PairingUrl.parse(rawUrl).getOrElse { return it.message }
        _cameraError.value = null
        _screen.value = Screen.STREAM
        viewModelScope.launch {
            store.remember(url.toString())
            // The SAVED settings, not `settings.value`: a scripted cold start
            // (adb `--es pair_url`) connects before DataStore's first emission,
            // which used to send the defaults (back camera, 960x540) in hello
            // and the wrong front-camera flag in every frame header.
            val s = store.settings.first()
            throttle = FpsThrottle(s.fps)
            quality = s.jpegQuality
            frontCamera = s.facing == ai.klaisen.client.camera.Facing.FRONT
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
                    audio = s.coachAudio,
                ),
            )
        }
        return null
    }

    fun disconnect() {
        client.disconnect()
        _cue.value = null
        _screen.value = Screen.CONNECT
    }

    fun control(action: ControlAction) = client.sendControl(action)

    /** How to place the server's pose on the preview right now; null before the first frame. */
    fun previewMapping(previewRotation: Int, mirror: Boolean): PreviewMapping? {
        val (w, h, rot) = frameGeometry ?: return null
        return PreviewMapping.of(w, h, rot, previewRotation, mirror)
    }

    fun control(c: HudControl) = control(c.action)

    /** Ask the server to switch; the HUD follows when its next state says so. */
    fun setLanguage(lang: Lang) = client.sendControl(ControlAction.LANGUAGE, lang.wire)

    fun saveSettings(s: StreamSettings) = viewModelScope.launch { store.save(s) }

    fun onCameraError(message: String) {
        _cameraError.value = message
    }

    /** Analyzer thread. Always closes the frame. */
    fun onFrame(image: ImageProxy) {
        try {
            val now = System.currentTimeMillis()
            frameGeometry = Triple(image.width, image.height, image.imageInfo.rotationDegrees)
            timings.onSeen()
            logStats(now, image)
            if (!throttle.allow(now)) return
            client.sendFrame { seq ->
                val encoded = encoder.encode(image, quality)
                timings.onEncoded(encoded.packNs, encoded.jpegNs)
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

    /** Every [STATS_PERIOD_MS] while streaming: one `KlaiSen/stats` line for device checks. */
    private fun logStats(now: Long, image: ImageProxy) {
        if (statsWindowStart == 0L) statsWindowStart = now
        val elapsed = now - statsWindowStart
        if (elapsed < STATS_PERIOD_MS) return
        statsWindowStart = now
        val w = timings.drain(elapsed)
        Log.i(STATS_TAG, statsLine(link.value, w, image.width, image.height, image.imageInfo.rotationDegrees))
    }

    override fun onCleared() {
        client.disconnect()
    }

    companion object {
        const val STATS_TAG = "KlaiSen/stats"
        private const val STATS_PERIOD_MS = 5_000L
        private const val CUE_MS = 3_500L
    }
}
