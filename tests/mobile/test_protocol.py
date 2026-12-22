import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from engine.events import EventKind, PipelineEvent
from engine.state import (
    EngineSnapshot,
    LLMStage,
    PoseStage,
    RoutineStage,
    ScoringStage,
)
from mobile.protocol import (
    FORWARDED_EVENT_KINDS,
    HEADER_SIZE,
    Control,
    FrameHeader,
    Hello,
    Ping,
    ProtocolError,
    ack_message,
    control_message,
    decode_frame,
    dumps,
    encode_frame,
    event_message,
    hello_message,
    parse_client_message,
    ping_message,
    pong_message,
    state_message,
    welcome_message,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "mobile_protocol"


def _golden():
    spec = json.loads((FIXTURES / "frame_header_v1.json").read_text())
    blob = (FIXTURES / "frame_header_v1.bin").read_bytes()
    return spec, blob


# ── binary header ──────────────────────────────────────────────────────────────


def test_header_is_24_bytes():
    assert HEADER_SIZE == 24


def test_golden_bytes_unpack_to_the_documented_fields():
    spec, blob = _golden()
    assert len(blob) == spec["size"] == HEADER_SIZE
    h = FrameHeader.unpack(blob)
    assert (h.seq, h.capture_ts_us, h.width, h.height, h.rotation, h.flags) == (
        spec["seq"],
        spec["capture_ts_us"],
        spec["width"],
        spec["height"],
        spec["rotation"],
        spec["flags"],
    )
    assert h.version == spec["version"] and h.type == spec["type"]
    assert h.front_camera is True


def test_pack_reproduces_the_golden_bytes():
    spec, blob = _golden()
    h = FrameHeader(
        seq=spec["seq"],
        capture_ts_us=spec["capture_ts_us"],
        width=spec["width"],
        height=spec["height"],
        rotation=spec["rotation"],
        flags=spec["flags"],
    )
    assert h.pack() == blob


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_round_trip(rotation):
    h = FrameHeader(
        seq=7, capture_ts_us=123_456, width=640, height=480, rotation=rotation
    )
    assert FrameHeader.unpack(h.pack()) == h


def test_bad_magic_rejected():
    _, blob = _golden()
    with pytest.raises(ProtocolError, match="magic"):
        FrameHeader.unpack(b"XX" + blob[2:])


def test_bad_version_rejected():
    _, blob = _golden()
    with pytest.raises(ProtocolError, match="version"):
        FrameHeader.unpack(blob[:2] + b"\x02" + blob[3:])


def test_unknown_type_rejected():
    _, blob = _golden()
    with pytest.raises(ProtocolError, match="type"):
        FrameHeader.unpack(blob[:3] + b"\x02" + blob[4:])


def test_truncated_header_rejected():
    _, blob = _golden()
    with pytest.raises(ProtocolError, match="shorter"):
        FrameHeader.unpack(blob[:23])


def test_invalid_rotation_rejected_both_ways():
    _, blob = _golden()
    bad = bytearray(blob)
    bad[20:22] = (45).to_bytes(2, "little")
    with pytest.raises(ProtocolError, match="rotation"):
        FrameHeader.unpack(bytes(bad))
    with pytest.raises(ProtocolError, match="rotation"):
        FrameHeader(seq=1, capture_ts_us=0, width=1, height=1, rotation=45).pack()


def test_zero_size_rejected():
    h = FrameHeader(seq=1, capture_ts_us=0, width=0, height=480)
    with pytest.raises(ProtocolError, match="non-zero"):
        FrameHeader.unpack(h.pack())


def test_out_of_range_field_is_a_protocol_error():
    with pytest.raises(ProtocolError, match="range"):
        FrameHeader(seq=2**32, capture_ts_us=0, width=1, height=1).pack()


def test_encode_decode_frame_splits_header_and_payload():
    h = FrameHeader(seq=3, capture_ts_us=99, width=8, height=8, rotation=90)
    msg = encode_frame(h, b"\xff\xd8jpeg\xff\xd9")
    header, payload = decode_frame(msg)
    assert header == h
    assert payload == b"\xff\xd8jpeg\xff\xd9"


def test_frame_without_payload_rejected():
    h = FrameHeader(seq=3, capture_ts_us=99, width=8, height=8)
    with pytest.raises(ProtocolError, match="payload"):
        decode_frame(h.pack())
    with pytest.raises(ProtocolError, match="payload"):
        encode_frame(h, b"")


# ── uplink JSON ────────────────────────────────────────────────────────────────


def test_parse_hello():
    msg = parse_client_message(
        json.dumps(hello_message("Pixel 8", app="0.1.0", camera={"facing": "back"}))
    )
    assert msg == Hello(
        version=1, device="Pixel 8", app="0.1.0", camera={"facing": "back"}
    )


@pytest.mark.parametrize(
    "payload,match",
    [
        ({"t": "hello", "v": 2, "device": "x"}, "version"),
        ({"t": "hello", "v": 1}, "device"),
        ({"t": "hello", "v": 1, "device": "  "}, "device"),
        ({"t": "hello", "v": 1, "device": "x", "camera": [1]}, "camera"),
        ({"t": "control", "action": "explode"}, "action"),
        ({"t": "ping"}, "id"),
        ({"t": "ping", "id": True}, "id"),
        ({"t": "nope"}, "unknown"),
        ([1, 2], "object"),
    ],
)
def test_parse_rejects_invalid(payload, match):
    with pytest.raises(ProtocolError, match=match):
        parse_client_message(json.dumps(payload))


def test_parse_rejects_non_json():
    with pytest.raises(ProtocolError, match="JSON"):
        parse_client_message("{not json")


def test_parse_control_and_ping():
    assert parse_client_message(json.dumps(control_message("pause"))) == Control(
        "pause"
    )
    assert parse_client_message(json.dumps(ping_message(5, 42))) == Ping(id=5, ts_us=42)
    with pytest.raises(ProtocolError):
        control_message("explode")


def test_downlink_builders():
    assert welcome_message("abc") == {
        "t": "welcome",
        "v": 1,
        "server": "klaisen",
        "session": "abc",
    }
    assert ack_message(9) == {"t": "ack", "seq": 9}
    assert pong_message(5, 42) == {"t": "pong", "id": 5, "ts_us": 42}


# ── state / event projection ───────────────────────────────────────────────────


def test_state_message_from_empty_snapshot_is_strict_json():
    msg = state_message(EngineSnapshot.empty())
    text = dumps(msg)  # allow_nan=False: would raise on a leaked NaN
    back = json.loads(text)
    assert back["t"] == "state"
    assert back["phase"] == "setup"
    assert back["measured_deg"] is None  # NaN -> null
    assert back["capture_ts_us"] is None


def test_state_message_from_populated_snapshot():
    snap = replace(
        EngineSnapshot.empty(),
        status="running",
        seq=41,
        routine=RoutineStage(
            phase="hold",
            set_index=2,
            side="left",
            hold_remaining_s=12.345,
            paused=True,
        ),
        scoring=ScoringStage(
            exercise_th="ยืดคอ",
            measured_deg=-31.26,
            target_deg=-35.0,
            tolerance_deg=8.0,
            in_target=True,
            live_score=87,
            set_scores=(90, 85),
        ),
        pose=PoseStage(
            ok=True, view="front", view_ok=True, keypoints=np.zeros((17, 2))
        ),
        llm=LLMStage(last_text="เอียงคออีกนิดค่ะ"),
    )
    msg = state_message(snap, capture_ts_us=777)
    assert msg["status"] == "running" and msg["seq"] == 41
    assert msg["phase"] == "hold" and msg["paused"] is True
    assert msg["side"] == "left" and msg["set_index"] == 2
    assert msg["hold_remaining_s"] == 12.35
    assert msg["measured_deg"] == -31.3
    assert msg["in_target"] is True and msg["live_score"] == 87
    assert msg["set_scores"] == [90, 85]
    assert msg["view_ok"] is True
    assert msg["coach_text"] == "เอียงคออีกนิดค่ะ"
    assert msg["capture_ts_us"] == 777
    assert "ยืดคอ" in dumps(msg)  # Thai stays readable (ensure_ascii=False)


def test_event_message_and_unsafe_data_dropped():
    ev = PipelineEvent(
        seq=3,
        ts=0.0,
        elapsed_s=1.23456,
        kind=EventKind.COUNTDOWN.value,
        stage="routine",
        message="3",
        data={"value": 3},
    )
    assert event_message(ev) == {
        "t": "event",
        "seq": 3,
        "kind": "countdown",
        "stage": "routine",
        "message": "3",
        "elapsed_s": 1.235,
        "data": {"value": 3},
    }
    weird = replace(ev, data={"arr": np.zeros(2), "nan": math.nan})
    assert event_message(weird)["data"] == {}


def test_forwarded_event_kinds_are_real_engine_kinds():
    engine_kinds = {k.value for k in EventKind}
    assert FORWARDED_EVENT_KINDS <= engine_kinds


# ── downlink audio clip (binary type 0x02) ─────────────────────────────────────


def _golden_audio():
    spec = json.loads((FIXTURES / "audio_header_v1.json").read_text())
    blob = (FIXTURES / "audio_header_v1.bin").read_bytes()
    return spec, blob


def test_audio_golden_bytes_unpack_to_the_documented_fields():
    from mobile.protocol import AUDIO_HEADER_SIZE, AudioHeader

    spec, blob = _golden_audio()
    assert len(blob) == spec["size"] == AUDIO_HEADER_SIZE == 16
    h = AudioHeader.unpack(blob)
    assert (h.seq, h.duration_ms, h.format, h.kind) == (
        spec["seq"],
        spec["duration_ms"],
        spec["format"],
        spec["kind"],
    )


def test_audio_pack_reproduces_the_golden_bytes():
    from mobile.protocol import AudioHeader

    spec, blob = _golden_audio()
    h = AudioHeader(
        seq=spec["seq"],
        duration_ms=spec["duration_ms"],
        format=spec["format"],
        kind=spec["kind"],
    )
    assert h.pack() == blob


def test_audio_message_is_header_plus_clip_and_rejects_bad_input():
    from mobile.protocol import (
        AUDIO_FORMAT_WAV,
        AUDIO_HEADER_SIZE,
        AudioHeader,
        encode_audio,
    )

    msg = encode_audio(
        AudioHeader(seq=3, duration_ms=900, format=AUDIO_FORMAT_WAV, kind=0),
        b"RIFFdata",
    )
    assert msg[AUDIO_HEADER_SIZE:] == b"RIFFdata"
    assert AudioHeader.unpack(msg).seq == 3
    with pytest.raises(ProtocolError):
        encode_audio(
            AudioHeader(seq=3, duration_ms=900, format=AUDIO_FORMAT_WAV, kind=0), b""
        )
    with pytest.raises(ProtocolError):
        AudioHeader(seq=1, duration_ms=1, format=9, kind=0).pack()
    with pytest.raises(ProtocolError):
        AudioHeader.unpack(b"KS\x01\x01" + bytes(12))  # a video type byte


def test_hello_audio_flag_defaults_off():
    h = parse_client_message(json.dumps({"t": "hello", "v": 1, "device": "P"}))
    assert h.audio is False
    h = parse_client_message(
        json.dumps({"t": "hello", "v": 1, "device": "P", "audio": True})
    )
    assert h.audio is True
    with pytest.raises(ProtocolError):
        parse_client_message(
            json.dumps({"t": "hello", "v": 1, "device": "P", "audio": "yes"})
        )


def test_a_failed_llm_request_is_never_shown_on_the_phone():
    snap = EngineSnapshot(llm=LLMStage(last_text="[LLM error: endpoint unreachable]"))
    assert state_message(snap, capture_ts_us=None)["coach_text"] == ""


def test_language_control_round_trip_and_state():
    msg = control_message("language", "en")
    assert parse_client_message(json.dumps(msg)) == Control("language", "en")
    for bad in ({"action": "language"}, {"action": "language", "language": "fr"}):
        with pytest.raises(ProtocolError):
            parse_client_message(json.dumps({"t": "control", **bad}))
    with pytest.raises(ProtocolError):
        control_message("language", "fr")
    assert state_message(EngineSnapshot())["language"] == "th"
