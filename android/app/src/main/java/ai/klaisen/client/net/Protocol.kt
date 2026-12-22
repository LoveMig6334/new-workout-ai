package ai.klaisen.client.net

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive

/**
 * Wire protocol v1 — the Kotlin mirror of `src/mobile/protocol.py`.
 * Spec: docs/superpowers/specs/2026-11-09-android-thin-client-design.md.
 *
 * Uplink binary = 24-byte little-endian [FrameHeader] + one JPEG.
 * Uplink text   = JSON hello (first, required) | control | ping.
 * Downlink text = JSON welcome | ack | pong | state | pose | event | error.
 * Downlink binary = 16-byte little-endian [AudioHeader] + one clip (WAV), only
 *                   when hello said `"audio": true`.
 */
object Protocol {
    const val VERSION = 1
    const val TYPE_VIDEO_FRAME = 0x01
    const val FLAG_FRONT_CAMERA = 0x01
    const val HEADER_SIZE = 24
    const val TYPE_AUDIO_CLIP = 0x02
    const val AUDIO_HEADER_SIZE = 16
    const val AUDIO_FORMAT_WAV = 1
    const val AUDIO_FORMAT_MP3 = 2
    const val AUDIO_KIND_CUE = 0
    const val AUDIO_KIND_COACH = 1
    val VALID_ROTATIONS = setOf(0, 90, 180, 270)

    val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
        explicitNulls = false
    }
}

class ProtocolException(message: String) : IllegalArgumentException(message)

/** u32 / u64 / u16 fields are carried in Long / Int and range-checked on pack. */
data class FrameHeader(
    val seq: Long,
    val captureTsUs: Long,
    val width: Int,
    val height: Int,
    val rotation: Int = 0,
    val flags: Int = 0,
) {
    val frontCamera: Boolean get() = flags and Protocol.FLAG_FRONT_CAMERA != 0

    fun pack(): ByteArray {
        if (rotation !in Protocol.VALID_ROTATIONS) throw ProtocolException("rotation $rotation")
        if (seq !in 0..0xFFFF_FFFFL) throw ProtocolException("seq out of range")
        if (captureTsUs < 0) throw ProtocolException("capture_ts_us out of range")
        if (width !in 1..0xFFFF || height !in 1..0xFFFF) throw ProtocolException("size out of range")
        if (flags !in 0..0xFF) throw ProtocolException("flags out of range")
        return ByteBuffer.allocate(Protocol.HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN)
            .put('K'.code.toByte())
            .put('S'.code.toByte())
            .put(Protocol.VERSION.toByte())
            .put(Protocol.TYPE_VIDEO_FRAME.toByte())
            .putInt(seq.toInt())
            .putLong(captureTsUs)
            .putShort(width.toShort())
            .putShort(height.toShort())
            .putShort(rotation.toShort())
            .put(flags.toByte())
            .put(0)
            .array()
    }

    companion object {
        fun unpack(data: ByteArray): FrameHeader {
            if (data.size < Protocol.HEADER_SIZE) throw ProtocolException("short header: ${data.size} bytes")
            val b = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
            if (b.get() != 'K'.code.toByte() || b.get() != 'S'.code.toByte()) throw ProtocolException("bad magic")
            val version = b.get().toInt() and 0xFF
            if (version != Protocol.VERSION) throw ProtocolException("unsupported version $version")
            val type = b.get().toInt() and 0xFF
            if (type != Protocol.TYPE_VIDEO_FRAME) throw ProtocolException("unknown type $type")
            val seq = b.int.toLong() and 0xFFFF_FFFFL
            val ts = b.long
            val w = b.short.toInt() and 0xFFFF
            val h = b.short.toInt() and 0xFFFF
            val rot = b.short.toInt() and 0xFFFF
            val flags = b.get().toInt() and 0xFF
            if (rot !in Protocol.VALID_ROTATIONS) throw ProtocolException("rotation $rot")
            return FrameHeader(seq, ts, w, h, rot, flags)
        }
    }
}

/** Downlink binary type 0x02 (mirror of `AudioHeader` in protocol.py). */
data class AudioHeader(val seq: Long, val durationMs: Long, val format: Int, val kind: Int) {
    companion object {
        fun unpack(data: ByteArray): AudioHeader {
            if (data.size < Protocol.AUDIO_HEADER_SIZE) throw ProtocolException("short audio header: ${data.size} bytes")
            val b = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
            if (b.get() != 'K'.code.toByte() || b.get() != 'S'.code.toByte()) throw ProtocolException("bad magic")
            val version = b.get().toInt() and 0xFF
            if (version != Protocol.VERSION) throw ProtocolException("unsupported version $version")
            val type = b.get().toInt() and 0xFF
            if (type != Protocol.TYPE_AUDIO_CLIP) throw ProtocolException("not an audio clip (type $type)")
            val seq = b.int.toLong() and 0xFFFF_FFFFL
            val dur = b.int.toLong() and 0xFFFF_FFFFL
            val format = b.get().toInt() and 0xFF
            val kind = b.get().toInt() and 0xFF
            if (format != Protocol.AUDIO_FORMAT_WAV && format != Protocol.AUDIO_FORMAT_MP3) {
                throw ProtocolException("unknown audio format $format")
            }
            return AudioHeader(seq, dur, format, kind)
        }
    }
}

class AudioClip(val header: AudioHeader, val data: ByteArray) {
    companion object {
        fun parse(message: ByteArray): AudioClip {
            val header = AudioHeader.unpack(message)
            if (message.size <= Protocol.AUDIO_HEADER_SIZE) throw ProtocolException("empty audio clip")
            return AudioClip(header, message.copyOfRange(Protocol.AUDIO_HEADER_SIZE, message.size))
        }
    }
}

/** Header + JPEG as one binary WebSocket message. */
fun encodeFrame(header: FrameHeader, jpeg: ByteArray, jpegLength: Int = jpeg.size): ByteArray {
    if (jpegLength <= 0) throw ProtocolException("empty JPEG payload")
    val out = ByteArray(Protocol.HEADER_SIZE + jpegLength)
    header.pack().copyInto(out)
    jpeg.copyInto(out, Protocol.HEADER_SIZE, 0, jpegLength)
    return out
}

// ── uplink JSON ────────────────────────────────────────────────────────────────

@Serializable
data class CameraInfo(val facing: String, val w: Int, val h: Int, val fps: Int)

@Serializable
data class HelloMessage(
    val t: String = "hello",
    val v: Int = Protocol.VERSION,
    val device: String,
    val app: String,
    val camera: CameraInfo,
    /** Ask the server to send the coach's voice here (binary type 0x02). */
    val audio: Boolean = false,
)

@Serializable
data class ControlMessage(
    val t: String = "control",
    val action: String,
    /** Only with action "language". */
    val language: String? = null,
)

@Serializable
data class PingMessage(val t: String = "ping", val id: Long, @SerialName("ts_us") val tsUs: Long)

enum class ControlAction(val wire: String) { START("start"), PAUSE("pause"), RESUME("resume"), LANGUAGE("language") }

// ── downlink JSON ──────────────────────────────────────────────────────────────

/** Projection of the engine snapshot (see `state_message` in protocol.py). */
@Serializable
data class StateMessage(
    val seq: Long = 0,
    val status: String = "",
    val error: String? = null,
    val phase: String = "",
    val paused: Boolean = false,
    @SerialName("set_index") val setIndex: Int = 0,
    @SerialName("sets_total") val setsTotal: Int = 0,
    val side: String? = null,
    @SerialName("next_side") val nextSide: String? = null,
    val countdown: Int = 0,
    @SerialName("position_progress") val positionProgress: Double? = null,
    @SerialName("hold_elapsed_s") val holdElapsedS: Double? = null,
    @SerialName("hold_remaining_s") val holdRemainingS: Double? = null,
    val view: String = "",
    @SerialName("view_ok") val viewOk: Boolean = false,
    @SerialName("exercise_th") val exerciseTh: String = "",
    /** "th" / "en"; null from an older server. */
    val language: String? = null,
    @SerialName("in_target") val inTarget: Boolean = false,
    @SerialName("measured_deg") val measuredDeg: Double? = null,
    @SerialName("target_deg") val targetDeg: Double? = null,
    @SerialName("tolerance_deg") val toleranceDeg: Double? = null,
    @SerialName("live_score") val liveScore: Int = 0,
    @SerialName("set_scores") val setScores: List<Int> = emptyList(),
    @SerialName("coach_text") val coachText: String = "",
    @SerialName("summary_text") val summaryText: String = "",
    @SerialName("frame_seq") val frameSeq: Long = 0,
    @SerialName("capture_ts_us") val captureTsUs: Long? = null,
)

@Serializable
data class EventMessage(
    val seq: Long = 0,
    val kind: String = "",
    val stage: String = "",
    val message: String = "",
    @SerialName("elapsed_s") val elapsedS: Double? = null,
)

/**
 * Neck-stretch target line, in the same space as [PoseMessage.kps]: `lo`/`hi`
 * bound the tolerance band, `goodLo`/`goodHi` the inner "on the line" band,
 * `current` is the head line the engine measured. `level` grades it
 * ("good" / "near" / "off" — `guide_level` in rig.py); the newer fields are
 * optional so an older server still parses.
 */
@Serializable
data class Guide(
    val origin: List<Double>,
    val tip: List<Double>,
    val lo: List<Double>,
    val hi: List<Double>,
    @SerialName("good_lo") val goodLo: List<Double>? = null,
    @SerialName("good_hi") val goodHi: List<Double>? = null,
    val current: List<Double>? = null,
    val level: String? = null,
    @SerialName("error_deg") val errorDeg: Double? = null,
    @SerialName("target_deg") val targetDeg: Double? = null,
    @SerialName("tolerance_deg") val toleranceDeg: Double? = null,
    @SerialName("good_deg") val goodDeg: Double? = null,
    @SerialName("in_target") val inTarget: Boolean = false,
)

/** Keypoints in normalized coords of the upright, unmirrored uplink frame (`pose_message` in rig.py). */
@Serializable
data class PoseMessage(
    val seq: Long = 0,
    val space: String = "",
    val kps: List<List<Double>?> = emptyList(),
    val scores: List<Double?> = emptyList(),
    val guide: Guide? = null,
)

sealed interface ServerMessage {
    data class Welcome(val session: String) : ServerMessage
    data class Ack(val seq: Long) : ServerMessage
    data class Pong(val id: Long, val tsUs: Long?) : ServerMessage
    data class State(val state: StateMessage) : ServerMessage
    data class Event(val event: EventMessage) : ServerMessage
    data class Pose(val pose: PoseMessage) : ServerMessage
    data class Error(val message: String) : ServerMessage
    data class Unknown(val type: String?) : ServerMessage

    companion object {
        /** Never throws on an unknown/extra field: the server may grow. */
        fun parse(text: String): ServerMessage {
            val obj = try {
                Protocol.json.parseToJsonElement(text) as? JsonObject
            } catch (e: Exception) {
                null
            } ?: return Unknown(null)
            fun str(key: String) = obj[key]?.jsonPrimitive?.contentOrNull
            return try {
                when (val t = str("t")) {
                    "welcome" -> Welcome(str("session") ?: "")
                    "ack" -> Ack(str("seq")?.toLong() ?: -1)
                    "pong" -> Pong(str("id")?.toLong() ?: -1, str("ts_us")?.toLongOrNull())
                    "state" -> State(Protocol.json.decodeFromJsonElement(StateMessage.serializer(), obj))
                    "event" -> Event(Protocol.json.decodeFromJsonElement(EventMessage.serializer(), obj))
                    "pose" -> Pose(Protocol.json.decodeFromJsonElement(PoseMessage.serializer(), obj))
                    "error" -> Error(str("message") ?: "")
                    else -> Unknown(t)
                }
            } catch (e: Exception) {
                Unknown(str("t"))
            }
        }
    }
}
