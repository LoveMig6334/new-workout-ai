"""Wire protocol v1 between the Android thin client and `MobileGateway`.

Pure: no sockets, no OpenCV, no engine imports (snapshots and events are read by
duck typing), so the same rules can be unit-tested here and mirrored in Kotlin.
Spec: docs/superpowers/specs/2026-11-09-android-thin-client-design.md
("Wire protocol v1").

Uplink (phone -> server)
    binary  = 24-byte little-endian `FrameHeader` + one JPEG
    text    = JSON: hello (first message, required) | control | ping
Downlink (server -> phone)
    text    = JSON: welcome | ack | pong | state | pose | event | error
    binary  = 16-byte little-endian `AudioHeader` + one clip (WAV/MP3), sent
              only to a phone whose hello said `"audio": true`
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from typing import Any, Optional, Union

PROTOCOL_VERSION = 1
MAGIC = b"KS"
TYPE_VIDEO_FRAME = 0x01
TYPE_AUDIO_CLIP = 0x02
AUDIO_FORMAT_WAV = 1
AUDIO_FORMAT_MP3 = 2
AUDIO_FORMATS = (AUDIO_FORMAT_WAV, AUDIO_FORMAT_MP3)
AUDIO_KIND_CUE = 0
AUDIO_KIND_COACH = 1
FLAG_FRONT_CAMERA = 0x01
VALID_ROTATIONS = (0, 90, 180, 270)
# How the app closes the socket when the user taps Disconnect
# (`StreamClient.disconnect` in the Android client).
GOODBYE = (1000, "bye")

CONTROL_ACTIONS = ("start", "pause", "resume", "language")
# What `{"t":"control","action":"language","language":…}` may ask for.
LANGUAGES = ("th", "en")

# magic(2s) version(B) type(B) seq(I) capture_ts_us(Q) width(H) height(H)
# rotation(H) flags(B) reserved(B)  ->  24 bytes, little-endian, no padding.
_HEADER = struct.Struct("<2sBBIQHHHBB")
HEADER_SIZE = _HEADER.size
assert HEADER_SIZE == 24

# Engine event kinds worth pushing to the phone (cues the HUD reacts to). Kept as
# plain strings so this module stays free of engine imports.
FORWARDED_EVENT_KINDS = frozenset(
    {
        "phase_change",
        "position_ok",
        "calibrated",
        "calibration_failed",
        "countdown",
        "set_started",
        "set_complete",
        "switch_sides",
        "routine_complete",
        "drift",
        "view_invalid",
        "view_ok",
        "llm_result",
        "tts_cue",
        "tts_speak",
        "error",
    }
)


class ProtocolError(ValueError):
    """A message that violates protocol v1. The gateway closes the connection
    with code 4400 and this message as the reason."""


# ── binary frames ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class FrameHeader:
    seq: int
    capture_ts_us: int
    width: int
    height: int
    rotation: int = 0
    flags: int = 0
    version: int = PROTOCOL_VERSION
    type: int = TYPE_VIDEO_FRAME

    @property
    def front_camera(self) -> bool:
        return bool(self.flags & FLAG_FRONT_CAMERA)

    def pack(self) -> bytes:
        if self.rotation not in VALID_ROTATIONS:
            raise ProtocolError(f"rotation must be one of {VALID_ROTATIONS}")
        try:
            return _HEADER.pack(
                MAGIC,
                self.version,
                self.type,
                self.seq,
                self.capture_ts_us,
                self.width,
                self.height,
                self.rotation,
                self.flags,
                0,
            )
        except struct.error as exc:  # a field out of its integer range
            raise ProtocolError(f"header field out of range: {exc}") from exc

    @classmethod
    def unpack(cls, data: bytes) -> "FrameHeader":
        if len(data) < HEADER_SIZE:
            raise ProtocolError(
                f"frame shorter than the {HEADER_SIZE}-byte header ({len(data)} bytes)"
            )
        (magic, version, type_, seq, ts, w, h, rot, flags, _) = _HEADER.unpack_from(
            data
        )
        if magic != MAGIC:
            raise ProtocolError(f"bad magic {magic!r}, expected {MAGIC!r}")
        if version != PROTOCOL_VERSION:
            raise ProtocolError(
                f"unsupported protocol version {version} (server speaks {PROTOCOL_VERSION})"
            )
        if type_ != TYPE_VIDEO_FRAME:
            raise ProtocolError(f"unknown binary message type 0x{type_:02x}")
        if rot not in VALID_ROTATIONS:
            raise ProtocolError(f"rotation {rot} not in {VALID_ROTATIONS}")
        if w == 0 or h == 0:
            raise ProtocolError("frame width/height must be non-zero")
        return cls(
            seq=seq,
            capture_ts_us=ts,
            width=w,
            height=h,
            rotation=rot,
            flags=flags,
            version=version,
            type=type_,
        )


# magic(2s) version(B) type(B) seq(I) duration_ms(I) format(B) kind(B)
# reserved(H)  ->  16 bytes, little-endian, no padding.
_AUDIO_HEADER = struct.Struct("<2sBBIIBBH")
AUDIO_HEADER_SIZE = _AUDIO_HEADER.size
assert AUDIO_HEADER_SIZE == 16


@dataclass(frozen=True)
class AudioHeader:
    """Downlink binary type 0x02: one spoken clip for the phone to play.
    `duration_ms` lets the phone pace/queue without decoding; `kind` is
    AUDIO_KIND_CUE (fixed cue phrase) or AUDIO_KIND_COACH (LLM feedback)."""

    seq: int
    duration_ms: int
    format: int = AUDIO_FORMAT_WAV
    kind: int = AUDIO_KIND_CUE
    version: int = PROTOCOL_VERSION

    def pack(self) -> bytes:
        if self.format not in AUDIO_FORMATS:
            raise ProtocolError(f"audio format must be one of {AUDIO_FORMATS}")
        try:
            return _AUDIO_HEADER.pack(
                MAGIC,
                self.version,
                TYPE_AUDIO_CLIP,
                self.seq,
                self.duration_ms,
                self.format,
                self.kind,
                0,
            )
        except struct.error as exc:
            raise ProtocolError(f"audio header field out of range: {exc}") from exc

    @classmethod
    def unpack(cls, data: bytes) -> "AudioHeader":
        if len(data) < AUDIO_HEADER_SIZE:
            raise ProtocolError(f"audio message shorter than {AUDIO_HEADER_SIZE} bytes")
        magic, version, type_, seq, dur, fmt, kind, _ = _AUDIO_HEADER.unpack_from(data)
        if magic != MAGIC:
            raise ProtocolError(f"bad magic {magic!r}, expected {MAGIC!r}")
        if version != PROTOCOL_VERSION:
            raise ProtocolError(f"unsupported protocol version {version}")
        if type_ != TYPE_AUDIO_CLIP:
            raise ProtocolError(f"not an audio clip (type 0x{type_:02x})")
        if fmt not in AUDIO_FORMATS:
            raise ProtocolError(f"unknown audio format {fmt}")
        return cls(seq=seq, duration_ms=dur, format=fmt, kind=kind, version=version)


def encode_audio(header: AudioHeader, clip: bytes) -> bytes:
    """One downlink binary audio message: header + clip bytes."""
    if not clip:
        raise ProtocolError("empty audio clip")
    return header.pack() + clip


def encode_frame(header: FrameHeader, jpeg: bytes) -> bytes:
    """One uplink binary message: header + JPEG payload."""
    if not jpeg:
        raise ProtocolError("empty JPEG payload")
    return header.pack() + jpeg


def decode_frame(message: bytes) -> tuple[FrameHeader, bytes]:
    """Split an uplink binary message into (header, jpeg). Validates the header
    and that a payload follows; does not decode the JPEG (that is lazy, done by
    `StreamCapture` only for frames the engine actually reads)."""
    header = FrameHeader.unpack(message)
    payload = bytes(message[HEADER_SIZE:])
    if not payload:
        raise ProtocolError("frame has a header but no JPEG payload")
    return header, payload


# ── uplink JSON ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Hello:
    version: int
    device: str
    app: str = ""
    camera: dict = field(default_factory=dict)
    audio: bool = False  # the phone plays the coach's voice (binary type 0x02)


@dataclass(frozen=True)
class Control:
    action: str
    language: Optional[str] = None  # only with action "language"


@dataclass(frozen=True)
class Ping:
    id: int
    ts_us: Optional[int] = None


ClientMessage = Union[Hello, Control, Ping]


def parse_client_message(text: str) -> ClientMessage:
    """Parse one uplink text message. Raises ProtocolError on anything that is
    not valid protocol v1 (bad JSON, unknown type, missing/invalid fields)."""
    try:
        msg = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ProtocolError(f"invalid JSON: {exc}") from exc
    if not isinstance(msg, dict):
        raise ProtocolError("message must be a JSON object")
    kind = msg.get("t")
    if kind == "hello":
        version = msg.get("v")
        if version != PROTOCOL_VERSION:
            raise ProtocolError(
                f"unsupported protocol version {version!r} (server speaks {PROTOCOL_VERSION})"
            )
        device = msg.get("device")
        if not isinstance(device, str) or not device.strip():
            raise ProtocolError("hello needs a non-empty 'device'")
        camera = msg.get("camera") or {}
        if not isinstance(camera, dict):
            raise ProtocolError("hello 'camera' must be an object")
        audio = msg.get("audio", False)
        if not isinstance(audio, bool):
            raise ProtocolError("hello 'audio' must be a boolean")
        return Hello(
            version=version,
            device=device.strip(),
            app=str(msg.get("app", "")),
            camera=camera,
            audio=audio,
        )
    if kind == "control":
        action = msg.get("action")
        if action not in CONTROL_ACTIONS:
            raise ProtocolError(f"control action must be one of {CONTROL_ACTIONS}")
        if action != "language":
            return Control(action=action)
        language = msg.get("language")
        if language not in LANGUAGES:
            raise ProtocolError(f"language must be one of {LANGUAGES}")
        return Control(action=action, language=language)
    if kind == "ping":
        pid = msg.get("id")
        if not isinstance(pid, int) or isinstance(pid, bool):
            raise ProtocolError("ping needs an integer 'id'")
        ts = msg.get("ts_us")
        return Ping(id=pid, ts_us=ts if isinstance(ts, int) else None)
    raise ProtocolError(f"unknown message type {kind!r}")


def hello_message(device: str, *, app: str = "", camera: Optional[dict] = None) -> dict:
    """Client-side builder (used by the Python phone simulator)."""
    return {
        "t": "hello",
        "v": PROTOCOL_VERSION,
        "device": device,
        "app": app,
        "camera": camera or {},
    }


def control_message(action: str, language: Optional[str] = None) -> dict:
    if action not in CONTROL_ACTIONS:
        raise ProtocolError(f"control action must be one of {CONTROL_ACTIONS}")
    if action != "language":
        return {"t": "control", "action": action}
    if language not in LANGUAGES:
        raise ProtocolError(f"language must be one of {LANGUAGES}")
    return {"t": "control", "action": action, "language": language}


def ping_message(pid: int, ts_us: Optional[int] = None) -> dict:
    msg: dict[str, Any] = {"t": "ping", "id": pid}
    if ts_us is not None:
        msg["ts_us"] = ts_us
    return msg


# ── downlink JSON ──────────────────────────────────────────────────────────────


def welcome_message(session: str, *, server: str = "klaisen") -> dict:
    return {"t": "welcome", "v": PROTOCOL_VERSION, "server": server, "session": session}


def ack_message(seq: int) -> dict:
    return {"t": "ack", "seq": seq}


def pong_message(pid: int, ts_us: Optional[int] = None) -> dict:
    msg: dict[str, Any] = {"t": "pong", "id": pid}
    if ts_us is not None:
        msg["ts_us"] = ts_us
    return msg


def error_message(message: str) -> dict:
    return {"t": "error", "message": message}


def _num(value: Any, ndigits: int = 2) -> Optional[float]:
    """JSON-safe float: NaN/inf/None -> null (strict parsers such as
    kotlinx.serialization reject the bare NaN token Python would emit)."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, ndigits)


def state_message(snapshot: Any, *, capture_ts_us: Optional[int] = None) -> dict:
    """Project an `EngineSnapshot` onto the compact HUD state the phone renders.

    `capture_ts_us` is the phone-clock timestamp (from the uplink header) of the
    frame the engine most recently read; echoing it lets the phone compute
    glass-to-score latency on its own clock, with no clock sync."""
    r = snapshot.routine
    s = snapshot.scoring
    p = snapshot.pose
    return {
        "t": "state",
        "seq": snapshot.seq,
        "status": snapshot.status,
        "error": snapshot.error,
        "phase": r.phase,
        "paused": bool(r.paused),
        "set_index": r.set_index,
        "sets_total": r.sets_total,
        "side": r.side,
        "next_side": r.next_side,
        "countdown": r.countdown_value,
        "position_progress": _num(r.position_progress, 3),
        "hold_elapsed_s": _num(r.hold_elapsed_s),
        "hold_remaining_s": _num(r.hold_remaining_s),
        "view": p.view,
        "view_ok": bool(p.view_ok),
        "exercise_th": s.exercise_th,
        "language": snapshot.voice.language,  # the coach speaks and writes this
        "in_target": bool(s.in_target),
        "measured_deg": _num(s.measured_deg, 1),
        "target_deg": _num(s.target_deg, 1),
        "tolerance_deg": _num(s.tolerance_deg, 1),
        "live_score": int(s.live_score),
        "set_scores": list(s.set_scores),
        # A failed request is a presenter's problem, not something to coach with.
        "coach_text": (
            ""
            if snapshot.llm.last_text.startswith("[LLM error")
            else snapshot.llm.last_text
        ),
        "summary_text": r.summary_text,
        "frame_seq": snapshot.camera.frame_seq,
        "capture_ts_us": capture_ts_us,
    }


def _json_safe(data: Any) -> dict:
    if not isinstance(data, dict):
        return {}
    try:
        json.dumps(data, allow_nan=False)
    except (TypeError, ValueError):
        return {}
    return data


def event_message(event: Any) -> dict:
    """Project a `PipelineEvent` for the phone. Non-JSON-safe `data` is dropped
    rather than failing the whole message."""
    return {
        "t": "event",
        "seq": event.seq,
        "kind": str(getattr(event.kind, "value", event.kind)),
        "stage": event.stage,
        "message": event.message,
        "elapsed_s": _num(event.elapsed_s, 3),
        "data": _json_safe(event.data),
    }


def dumps(message: dict) -> str:
    """Serialize a protocol message. `allow_nan=False` turns any NaN that slipped
    past `_num` into a loud error instead of invalid JSON on the wire."""
    return json.dumps(
        message, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
