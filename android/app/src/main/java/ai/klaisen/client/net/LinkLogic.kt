package ai.klaisen.client.net

import java.net.URI

/**
 * Pure decision logic of the uplink, kept free of Android/OkHttp so it is
 * unit-tested on the JVM. Times are milliseconds from an injected clock.
 */

/**
 * Drop-stale send gate: at most [maxInFlight] frames may await their `ack`.
 * A frame that cannot be sent is SKIPPED, never queued (same philosophy as the
 * server's one-slot buffer and LLMWorker). Unacked entries older than
 * [ackTimeoutMs] are forgotten so a lost ack cannot stall the stream.
 */
class SendGate(private val maxInFlight: Int = 2, private val ackTimeoutMs: Long = 2000) {
    private val inFlight = LinkedHashMap<Long, Long>() // seq -> sent at

    @Synchronized fun tryAcquire(seq: Long, now: Long): Boolean {
        val it = inFlight.entries.iterator()
        while (it.hasNext()) if (now - it.next().value > ackTimeoutMs) it.remove()
        if (inFlight.size >= maxInFlight) return false
        inFlight[seq] = now
        return true
    }

    /** Returns the round trip in ms, or null for an unknown/expired seq. */
    @Synchronized fun ack(seq: Long, now: Long): Long? = inFlight.remove(seq)?.let { now - it }

    @Synchronized fun release(seq: Long) {
        inFlight.remove(seq)
    }

    @Synchronized fun reset() = inFlight.clear()

    @get:Synchronized val size: Int get() = inFlight.size
}

/** Exponential reconnect backoff: 0.5 s, 1, 2, 4, 8, 8, ... */
class Backoff(private val initialMs: Long = 500, private val maxMs: Long = 8000) {
    private var next = initialMs

    fun next(): Long = next.also { next = (next * 2).coerceAtMost(maxMs) }

    fun reset() {
        next = initialMs
    }
}

/**
 * Caps the sent frame rate below the camera's — a token bucket, so it caps the
 * AVERAGE rate and tolerates uneven delivery: a 30 fps cap passes every frame
 * of a bursty 30 fps camera, a 15 fps cap every other one. (The old min-gap
 * rule dropped ~10 % of the Xiaomi 13T Pro's 30 fps analysis frames, which
 * arrive in bursts, at a 30 fps cap.)
 */
class FpsThrottle(fps: Int, private val burst: Double = 2.0) {
    private val periodMs = if (fps <= 0) 0.0 else 1000.0 / fps
    private var credit = burst
    private var last = Long.MIN_VALUE

    fun allow(now: Long): Boolean {
        if (periodMs == 0.0) return true
        if (last != Long.MIN_VALUE) credit = minOf(burst, credit + (now - last) / periodMs)
        last = now
        if (credit < 1.0) return false
        credit -= 1.0
        return true
    }
}

/** What to do when the socket ends. */
sealed interface CloseDecision {
    data object Retry : CloseDecision
    data class Fail(val message: String) : CloseDecision
}

object ClosePolicy {
    const val PROTOCOL_ERROR = 4400
    const val REPLACED = 4409

    /** [httpCode] is the HTTP status when the upgrade itself was refused. */
    fun decide(closeCode: Int?, reason: String?, httpCode: Int?): CloseDecision = when {
        httpCode == 401 -> CloseDecision.Fail("pairing token rejected — scan the QR again")
        httpCode == 404 -> CloseDecision.Fail("not a KlaiSen gateway at this address")
        closeCode == REPLACED -> CloseDecision.Fail("another phone took over this session")
        closeCode == PROTOCOL_ERROR -> CloseDecision.Fail("protocol error: ${reason.orEmpty()}")
        else -> CloseDecision.Retry // network drop, server restart (1001), timeouts
    }
}

/** Rolling link statistics for the connection pill. */
class LinkStats(private val windowMs: Long = 1000) {
    private val sent = ArrayDeque<Pair<Long, Int>>() // (time, bytes)
    private val rtts = ArrayDeque<Long>()
    var skipped = 0L
        private set
    var totalSent = 0L
        private set

    @Synchronized fun onSent(now: Long, bytes: Int) {
        sent.addLast(now to bytes)
        totalSent++
        trim(now)
    }

    @Synchronized fun onSkipped() {
        skipped++
    }

    @Synchronized fun onAck(rttMs: Long) {
        rtts.addLast(rttMs)
        while (rtts.size > 30) rtts.removeFirst()
    }

    @Synchronized fun fps(now: Long): Double {
        trim(now)
        return sent.size * 1000.0 / windowMs
    }

    @Synchronized fun mbps(now: Long): Double {
        trim(now)
        return sent.sumOf { it.second } * 8.0 / 1e6 * (1000.0 / windowMs)
    }

    @Synchronized fun rttMedianMs(): Long? = rtts.sorted().let { if (it.isEmpty()) null else it[it.size / 2] }

    @Synchronized fun reset() {
        sent.clear()
        rtts.clear()
        skipped = 0
        totalSent = 0
    }

    private fun trim(now: Long) {
        while (sent.isNotEmpty() && now - sent.first().first > windowMs) sent.removeFirst()
    }
}

/** A validated `ws://host:port/v1/stream?token=<32 hex>` pairing URL. */
data class PairingUrl(val scheme: String, val host: String, val port: Int, val token: String) {
    override fun toString() = "$scheme://$host:$port$PATH?token=$token"

    /** Same server over USB: `adb reverse tcp:<port> tcp:<port>` maps it to loopback. */
    fun viaUsb() = copy(host = "127.0.0.1")

    val isUsb get() = host == "127.0.0.1" || host == "localhost"

    companion object {
        const val PATH = "/v1/stream"
        private val TOKEN = Regex("^[0-9a-fA-F]{32}$")

        fun parse(raw: String): Result<PairingUrl> = runCatching {
            val uri = URI(raw.trim())
            val scheme = uri.scheme?.lowercase()
            require(scheme == "ws" || scheme == "wss") { "URL must start with ws:// (scan the QR on the dashboard)" }
            val host = requireNotNull(uri.host) { "missing host" }
            val port = if (uri.port > 0) uri.port else if (scheme == "wss") 443 else 80
            require(uri.path.trimEnd('/') == PATH) { "path must be $PATH" }
            val token = uri.rawQuery.orEmpty().split('&')
                .map { it.split('=', limit = 2) }
                .firstOrNull { it[0] == "token" }?.getOrNull(1).orEmpty()
            require(TOKEN.matches(token)) { "missing or malformed pairing token" }
            PairingUrl(scheme, host, port, token)
        }
    }
}

/**
 * Phone-side cost per stats window: how many frames the camera delivered and
 * the mean time to pack (YUV → NV21) and JPEG-encode the ones that were sent.
 * The server sees only what arrives; these say whether the PHONE is the limit.
 */
class EncodeTimings {
    data class Window(val cameraFps: Double, val encoded: Int, val packMs: Double, val jpegMs: Double)

    private var seen = 0
    private var encoded = 0
    private var packNs = 0L
    private var jpegNs = 0L

    @Synchronized fun onSeen() {
        seen++
    }

    @Synchronized fun onEncoded(packNs: Long, jpegNs: Long) {
        encoded++
        this.packNs += packNs
        this.jpegNs += jpegNs
    }

    /** Returns the window's numbers and starts a new window. */
    @Synchronized fun drain(windowMs: Long): Window {
        val w = Window(
            cameraFps = if (windowMs > 0) seen * 1000.0 / windowMs else 0.0,
            encoded = encoded,
            packMs = if (encoded > 0) packNs / 1e6 / encoded else 0.0,
            jpegMs = if (encoded > 0) jpegNs / 1e6 / encoded else 0.0,
        )
        seen = 0
        encoded = 0
        packNs = 0
        jpegNs = 0
        return w
    }
}

/** One `KlaiSen/stats` logcat line (parsed by the Mac-side device checks). */
fun statsLine(link: LinkState, w: EncodeTimings.Window, width: Int, height: Int, rotation: Int): String =
    String.format(
        java.util.Locale.ROOT,
        "fps=%.1f mbps=%.1f rtt=%s skipped=%d sent=%d cam_fps=%.1f pack_ms=%.1f jpeg_ms=%.1f size=%dx%d rot=%d",
        link.fps, link.mbps, link.rttMs?.toString() ?: "-", link.skipped, link.sent,
        w.cameraFps, w.packMs, w.jpegMs, width, height, rotation,
    )
