package ai.klaisen.client.net

import android.os.SystemClock
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString

enum class LinkStatus { IDLE, CONNECTING, STREAMING, RECONNECTING, FAILED }

data class LinkState(
    val status: LinkStatus = LinkStatus.IDLE,
    val fps: Double = 0.0,
    val mbps: Double = 0.0,
    val rttMs: Long? = null,
    val skipped: Long = 0,
    val sent: Long = 0,
    val message: String? = null,
    val server: String? = null,
    /** Glass-to-score p50 (camera capture → HUD state on this phone), ms. */
    val glassMs: Long? = null,
)

/**
 * The phone side of protocol v1 over an OkHttp WebSocket.
 *
 * - connect → send `hello` → wait for `welcome` → STREAMING
 * - [sendFrame] is called from the camera analyzer thread; the [SendGate]
 *   decides BEFORE encoding whether the link can take another frame (skip,
 *   never queue), so a slow link costs no CPU.
 * - drops reconnect with [Backoff]; a rejected token / replaced session /
 *   protocol error stops with a message instead ([ClosePolicy]).
 */
class StreamClient(
    private val scope: CoroutineScope,
    private val clock: () -> Long = SystemClock::elapsedRealtime,
    /** (REALTIME µs, UPTIME µs) — the two clocks CameraX may stamp frames with. */
    private val captureClocks: () -> Pair<Long, Long> = {
        SystemClock.elapsedRealtimeNanos() / 1000 to SystemClock.uptimeMillis() * 1000
    },
    private val http: OkHttpClient = OkHttpClient.Builder()
        .readTimeout(0, TimeUnit.MILLISECONDS)
        .pingInterval(5, TimeUnit.SECONDS) // detect a vanished Mac
        .build(),
) {
    private val gate = SendGate()
    private val backoff = Backoff()
    private val stats = LinkStats()
    private val latency = GlassToScore()
    private val seq = AtomicLong(0)
    private val generation = AtomicLong(0)

    @Volatile private var socket: WebSocket? = null
    @Volatile private var streaming = false
    private var url: String? = null
    private var hello: HelloMessage? = null
    private var reconnectJob: Job? = null
    private var tickerJob: Job? = null

    private val _link = MutableStateFlow(LinkState())
    val link: StateFlow<LinkState> = _link.asStateFlow()

    private val _serverState = MutableStateFlow<StateMessage?>(null)
    val serverState: StateFlow<StateMessage?> = _serverState.asStateFlow()

    private val _events = MutableSharedFlow<EventMessage>(extraBufferCapacity = 32)
    val events: SharedFlow<EventMessage> = _events.asSharedFlow()

    private val _pose = MutableStateFlow<PoseMessage?>(null)
    val pose: StateFlow<PoseMessage?> = _pose.asStateFlow()

    /** Coach voice clips (only sent when hello said `"audio": true`). */
    private val _audio = MutableSharedFlow<AudioClip>(
        extraBufferCapacity = 4,
        onBufferOverflow = BufferOverflow.DROP_OLDEST,
    )
    val audio: SharedFlow<AudioClip> = _audio.asSharedFlow()

    fun connect(url: String, hello: HelloMessage) {
        disconnect()
        this.url = url
        this.hello = hello
        backoff.reset()
        stats.reset()
        latency.reset()
        tickerJob = scope.launch {
            while (true) {
                publish()
                delay(500)
            }
        }
        open(LinkStatus.CONNECTING)
    }

    fun disconnect() {
        generation.incrementAndGet() // orphan callbacks from the old socket
        reconnectJob?.cancel()
        tickerJob?.cancel()
        streaming = false
        socket?.close(1000, "bye")
        socket = null
        gate.reset()
        _serverState.value = null
        _pose.value = null
        _link.value = LinkState()
    }

    /**
     * Send one frame if the link can take it. [build] runs only when the gate
     * admitted the frame, so encoding is skipped for frames that would be
     * dropped anyway. Returns true if sent.
     */
    fun sendFrame(build: (seq: Long) -> ByteArray?): Boolean {
        val ws = socket
        if (!streaming || ws == null) return false
        val now = clock()
        val s = seq.incrementAndGet() and 0xFFFF_FFFFL
        if (!gate.tryAcquire(s, now)) {
            stats.onSkipped()
            return false
        }
        val msg = try {
            build(s)
        } catch (e: Exception) {
            null
        }
        if (msg == null || !ws.send(msg.toByteString())) {
            gate.release(s)
            return false
        }
        stats.onSent(now, msg.size)
        return true
    }

    fun sendControl(action: ControlAction, language: String? = null): Boolean {
        val ws = socket ?: return false
        return ws.send(Protocol.json.encodeToString(ControlMessage.serializer(), ControlMessage(action = action.wire, language = language)))
    }

    // ── internals ──────────────────────────────────────────────────────────

    private fun open(status: LinkStatus) {
        val target = url ?: return
        val gen = generation.incrementAndGet()
        _link.value = _link.value.copy(status = status, message = null)
        val request = try {
            Request.Builder().url(target).build()
        } catch (e: IllegalArgumentException) {
            fail("invalid URL: ${e.message}")
            return
        }
        socket = http.newWebSocket(request, Listener(gen))
    }

    private inner class Listener(private val gen: Long) : WebSocketListener() {
        private fun current() = gen == generation.get()

        override fun onOpen(webSocket: WebSocket, response: Response) {
            if (!current()) return
            val h = hello ?: return
            webSocket.send(Protocol.json.encodeToString(HelloMessage.serializer(), h))
        }

        override fun onMessage(webSocket: WebSocket, text: String) {
            if (!current()) return
            when (val msg = ServerMessage.parse(text)) {
                is ServerMessage.Welcome -> {
                    streaming = true
                    backoff.reset()
                    gate.reset()
                    _link.value = _link.value.copy(status = LinkStatus.STREAMING, message = null, server = msg.session)
                }
                is ServerMessage.Ack -> gate.ack(msg.seq, clock())?.let { stats.onAck(it) }
                is ServerMessage.State -> {
                    val (realtimeUs, uptimeUs) = captureClocks()
                    latency.onState(msg.state.captureTsUs, realtimeUs, uptimeUs)
                    _serverState.value = msg.state
                }
                is ServerMessage.Event -> _events.tryEmit(msg.event)
                is ServerMessage.Pose -> _pose.value = msg.pose
                is ServerMessage.Error -> _link.value = _link.value.copy(message = msg.message)
                else -> Unit
            }
        }

        override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
            if (!current()) return
            try {
                _audio.tryEmit(AudioClip.parse(bytes.toByteArray()))
            } catch (e: ProtocolException) {
                // not an audio clip this client understands: ignore, never fatal
            }
        }

        override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
            webSocket.close(code, null)
        }

        override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
            if (current()) ended(ClosePolicy.decide(code, reason, null))
        }

        override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
            if (current()) ended(ClosePolicy.decide(null, t.message, response?.code), t.message)
        }
    }

    private fun ended(decision: CloseDecision, detail: String? = null) {
        streaming = false
        socket = null
        gate.reset()
        when (decision) {
            is CloseDecision.Fail -> fail(decision.message)
            CloseDecision.Retry -> {
                val wait = backoff.next()
                _link.value = _link.value.copy(
                    status = LinkStatus.RECONNECTING,
                    message = "reconnecting in ${"%.1f".format(wait / 1000.0)} s" +
                        (detail?.let { " ($it)" } ?: ""),
                )
                val gen = generation.get()
                reconnectJob = scope.launch {
                    delay(wait)
                    if (gen == generation.get()) open(LinkStatus.RECONNECTING)
                }
            }
        }
    }

    private fun fail(message: String) {
        streaming = false
        _link.value = _link.value.copy(status = LinkStatus.FAILED, message = message)
    }

    private fun publish() {
        val now = clock()
        _link.value = _link.value.copy(
            fps = stats.fps(now),
            mbps = stats.mbps(now),
            rttMs = stats.rttMedianMs(),
            skipped = stats.skipped,
            sent = stats.totalSent,
            glassMs = latency.p50Ms(),
        )
    }
}
