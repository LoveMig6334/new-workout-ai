"""MobileGateway against a real socket on an ephemeral port, driven by the
synchronous `websockets` client (no phone, no engine)."""

import json
import socket
import threading
import time
from dataclasses import replace

import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from engine.events import PipelineEvent
from engine.state import EngineSnapshot
from mobile import gateway as gateway_mod
from mobile.gateway import CLOSE_PROTOCOL_ERROR, CLOSE_REPLACED, MobileGateway
from mobile.protocol import FrameHeader, encode_frame, hello_message

TOKEN = "a" * 32


@pytest.fixture
def gw():
    g = MobileGateway(
        0,
        host="127.0.0.1",
        token=TOKEN,
        advertise_host="127.0.0.1",
        downlink_hz=50.0,
        hello_timeout_s=0.5,
    ).start()
    yield g
    g.close()


def _url(gw, token=TOKEN, path="/v1/stream"):
    return f"ws://127.0.0.1:{gw.port}{path}?token={token}"


def _open(gw, device="Pixel 8"):
    ws = connect(_url(gw), proxy=None, open_timeout=3)
    ws.send(json.dumps(hello_message(device, app="test")))
    welcome = _recv(ws, "welcome")
    assert welcome["session"] == gw.session
    return ws


def _recv(ws, kind, timeout=2.0):
    """Next message of type `kind`, skipping others (state/event chatter)."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(f"no {kind!r} message within {timeout}s")
        msg = json.loads(ws.recv(timeout=remaining))
        if msg["t"] == kind:
            return msg


def _drain(ws, seconds):
    out = []
    deadline = time.monotonic() + seconds
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            out.append(json.loads(ws.recv(timeout=remaining)))
        except TimeoutError:
            break
    return out


def _frame(seq, payload=b"\xff\xd8fake\xff\xd9", rotation=0):
    h = FrameHeader(
        seq=seq, capture_ts_us=1000 + seq, width=8, height=8, rotation=rotation
    )
    return encode_frame(h, payload)


def _wait_until(pred, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def _close_code(ws):
    with pytest.raises(ConnectionClosed):
        while True:
            ws.recv(timeout=2.0)
    return ws.close_code


# ── handshake ──────────────────────────────────────────────────────────────────


def test_bad_token_is_rejected_with_401(gw):
    with pytest.raises(InvalidStatus) as exc:
        connect(_url(gw, token="wrong"), proxy=None, open_timeout=3)
    assert exc.value.response.status_code == 401


def test_unknown_path_is_rejected_with_404(gw):
    with pytest.raises(InvalidStatus) as exc:
        connect(_url(gw, path="/nope"), proxy=None, open_timeout=3)
    assert exc.value.response.status_code == 404


def test_hello_handshake_registers_the_client(gw):
    assert not gw.connected
    ws = _open(gw, device="Pixel 8")
    try:
        assert _wait_until(lambda: gw.connected)
        assert gw.client.device == "Pixel 8"
        assert gw.client.app == "test"
    finally:
        ws.close()


def test_frame_before_hello_closes_4400(gw):
    ws = connect(_url(gw), proxy=None, open_timeout=3)
    ws.send(_frame(1))
    assert _close_code(ws) == CLOSE_PROTOCOL_ERROR
    assert not gw.connected


def test_missing_hello_times_out_with_4400(gw):
    ws = connect(_url(gw), proxy=None, open_timeout=3)
    assert _close_code(ws) == CLOSE_PROTOCOL_ERROR
    assert "hello" in ws.close_reason


def test_invalid_hello_closes_4400(gw):
    ws = connect(_url(gw), proxy=None, open_timeout=3)
    ws.send(json.dumps({"t": "hello", "v": 99, "device": "x"}))
    assert _close_code(ws) == CLOSE_PROTOCOL_ERROR
    assert "version" in ws.close_reason


# ── uplink frames ──────────────────────────────────────────────────────────────


def test_frame_is_stored_and_acked(gw):
    ws = _open(gw)
    try:
        ws.send(_frame(7, rotation=90))
        assert _recv(ws, "ack")["seq"] == 7
        frame = gw.latest()
        assert frame.header.seq == 7 and frame.header.rotation == 90
        assert frame.jpeg == b"\xff\xd8fake\xff\xd9"
        assert gw.wait_frame(0, timeout=0.1) is frame
        assert gw.wait_frame(frame.recv_seq, timeout=0.05) is None  # nothing newer
    finally:
        ws.close()


def test_newer_frame_overwrites_unread_one(gw):
    ws = _open(gw)
    try:
        ws.send(_frame(1))
        _recv(ws, "ack")
        gw.note_delivered(gw.latest())  # the engine is reading
        ws.send(_frame(2))
        _recv(ws, "ack")
        ws.send(_frame(3))
        _recv(ws, "ack")
        assert gw.latest().header.seq == 3
        assert gw.stats()["overwritten"] == 1  # frame 2 was never read
        gw.note_delivered(gw.latest())
        ws.send(_frame(4))
        _recv(ws, "ack")
        assert gw.stats()["overwritten"] == 1  # frame 3 was read: not a drop
        assert gw.stats()["frames"] == 4
    finally:
        ws.close()


def test_frames_piling_up_with_no_reader_are_not_drops(gw):
    ws = _open(gw)
    try:
        for i in range(5):  # e.g. the engine is still loading its models
            ws.send(_frame(i + 1))
            _recv(ws, "ack")
        assert gw.stats()["overwritten"] == 0
        assert gw.latest().header.seq == 5
    finally:
        ws.close()


def test_wait_frame_wakes_on_arrival(gw):
    ws = _open(gw)
    got = {}

    def waiter():
        got["frame"] = gw.wait_frame(0, timeout=2.0)

    t = threading.Thread(target=waiter)
    t.start()
    try:
        time.sleep(0.1)
        ws.send(_frame(5))
        t.join(timeout=2.0)
        assert got["frame"] is not None and got["frame"].header.seq == 5
    finally:
        ws.close()


def test_malformed_frame_closes_4400(gw):
    ws = _open(gw)
    ws.send(b"XX" + _frame(1)[2:])
    assert _close_code(ws) == CLOSE_PROTOCOL_ERROR
    assert "magic" in ws.close_reason
    assert _wait_until(lambda: not gw.connected)


def test_disconnect_clears_client_and_frame(gw):
    ws = _open(gw)
    ws.send(_frame(1))
    _recv(ws, "ack")
    ws.close()
    assert _wait_until(lambda: not gw.connected)
    assert gw.latest() is None


def test_second_client_replaces_first(gw):
    first = _open(gw, device="old phone")
    second = _open(gw, device="new phone")
    try:
        assert _close_code(first) == CLOSE_REPLACED
        assert _wait_until(
            lambda: gw.client is not None and gw.client.device == "new phone"
        )
        time.sleep(0.1)  # first's cleanup must not clear the second
        assert gw.connected and gw.client.device == "new phone"
        second.send(_frame(1))
        assert _recv(second, "ack")["seq"] == 1
    finally:
        second.close()


def test_ping_pong(gw):
    ws = _open(gw)
    try:
        ws.send(json.dumps({"t": "ping", "id": 4, "ts_us": 99}))
        assert _recv(ws, "pong") == {"t": "pong", "id": 4, "ts_us": 99}
    finally:
        ws.close()


def test_stats_report_link(gw):
    ws = _open(gw)
    try:
        for i in range(5):
            ws.send(_frame(i + 1))
            _recv(ws, "ack")
        s = gw.stats()
        assert s["connected"] and s["device"] == "Pixel 8"
        assert s["uplink_fps"] >= 5 and s["kbps"] > 0
        assert s["last_frame_age_s"] is not None and s["rtt_ms"] is not None
    finally:
        ws.close()


# ── controls + downlink ────────────────────────────────────────────────────────


class _Controls:
    def __init__(self):
        self.calls = []

    def begin_routine(self):
        self.calls.append("start")

    def pause(self):
        self.calls.append("pause")

    def resume(self):
        self.calls.append("resume")

    def set_language(self, code):
        self.calls.append(code)


def test_control_without_engine_returns_error(gw):
    ws = _open(gw)
    try:
        ws.send(json.dumps({"t": "control", "action": "start"}))
        assert "no engine" in _recv(ws, "error")["message"]
    finally:
        ws.close()


def test_controls_reach_the_attached_engine(gw):
    controls = _Controls()
    gw.attach(EngineSnapshot.empty, controls=controls)
    ws = _open(gw)
    try:
        for action in ("start", "pause", "resume"):
            ws.send(json.dumps({"t": "control", "action": action}))
        assert _wait_until(lambda: controls.calls == ["start", "pause", "resume"])
        ws.send(json.dumps({"t": "control", "action": "language", "language": "en"}))
        assert _wait_until(lambda: controls.calls[-1] == "en")
    finally:
        ws.close()


def test_state_is_pushed_only_when_snapshot_seq_changes(gw):
    box = {"snap": replace(EngineSnapshot.empty(), seq=1, status="ready")}
    gw.attach(lambda: box["snap"])
    ws = _open(gw)
    try:
        states = [m for m in _drain(ws, 0.4) if m["t"] == "state"]
        assert len(states) == 1 and states[0]["seq"] == 1  # ~20 polls, one push
        box["snap"] = replace(box["snap"], seq=2, status="running")
        state = _recv(ws, "state")
        assert state["seq"] == 2 and state["status"] == "running"
    finally:
        ws.close()


def test_state_echoes_capture_ts_of_the_delivered_frame(gw):
    box = {"snap": replace(EngineSnapshot.empty(), seq=1)}
    gw.attach(lambda: box["snap"])
    ws = _open(gw)
    try:
        ws.send(_frame(9))
        _recv(ws, "ack")
        gw.note_delivered(gw.latest())
        box["snap"] = replace(box["snap"], seq=2)
        while (state := _recv(ws, "state"))["seq"] != 2:
            pass
        assert state["capture_ts_us"] == 1009
    finally:
        ws.close()


def test_only_new_cue_events_are_forwarded(gw):
    def ev(seq, kind):
        return PipelineEvent(
            seq=seq, ts=0.0, elapsed_s=0.0, kind=kind, stage="routine", message=kind
        )

    events = [ev(1, "countdown")]  # happened before the phone attached
    snap = replace(EngineSnapshot.empty(), seq=1, last_event_seq=1)
    gw.attach(
        lambda: snap, events_fn=lambda after: [e for e in events if e.seq > after]
    )
    ws = _open(gw)
    try:
        _recv(ws, "state")
        events += [ev(2, "countdown"), ev(3, "llm_submit"), ev(4, "set_started")]
        got = [m for m in _drain(ws, 0.4) if m["t"] == "event"]
        assert [m["seq"] for m in got] == [2, 4]  # no replay, llm_submit filtered
    finally:
        ws.close()


def test_detach_stops_state_and_controls(gw):
    controls = _Controls()
    gw.attach(EngineSnapshot.empty, controls=controls)
    gw.detach()
    assert not gw.attached
    ws = _open(gw)
    try:
        assert [m for m in _drain(ws, 0.2) if m["t"] == "state"] == []
        ws.send(json.dumps({"t": "control", "action": "pause"}))
        _recv(ws, "error")
        assert controls.calls == []
    finally:
        ws.close()


# ── lifecycle ──────────────────────────────────────────────────────────────────


def test_wait_for_client_times_out_and_honours_abort(gw):
    t0 = time.monotonic()
    assert gw.wait_for_client(0.2) is False
    assert gw.wait_for_client(5.0, abort=lambda: True) is False
    assert time.monotonic() - t0 < 1.0
    ws = _open(gw)
    try:
        assert gw.wait_for_client(1.0) is True
    finally:
        ws.close()


def test_port_in_use_raises():
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen()
    try:
        with pytest.raises(RuntimeError, match="could not listen"):
            MobileGateway(blocker.getsockname()[1], host="127.0.0.1").start()
    finally:
        blocker.close()


def test_start_and_close_are_idempotent(gw):
    assert gw.start() is gw
    gw.close()
    gw.close()
    assert not gw.running


def test_get_gateway_is_a_process_singleton(monkeypatch):
    monkeypatch.setattr(gateway_mod, "_GATEWAY", None)
    try:
        a = gateway_mod.get_gateway(0)
        assert gateway_mod.get_gateway(0) is a and a.running
        assert a.pair_url.startswith("ws://") and a.token in a.pair_url
        assert a.usb_pair_url.startswith("ws://127.0.0.1:")
    finally:
        gateway_mod.shutdown_gateway()
    assert gateway_mod._GATEWAY is None


# ── pose downlink + audio clips ────────────────────────────────────────────────


def _pose_snap(seq):
    import numpy as np

    from engine.state import CameraStage, PoseStage

    kps = np.zeros((17, 2), dtype=np.float32)
    kps[0], kps[5], kps[6] = (4.0, 2.0), (2.0, 6.0), (6.0, 6.0)
    return replace(
        EngineSnapshot.empty(),
        seq=seq,
        camera=CameraStage(frame_w=8, frame_h=8),
        pose=PoseStage(ok=True, keypoints=kps, scores=np.ones(17)),
    )


def test_pose_is_pushed_in_uplink_space_once_a_frame_was_delivered(gw):
    box = {"snap": _pose_snap(1)}
    gw.attach(lambda: box["snap"])
    ws = _open(gw)
    try:
        assert not [m for m in _drain(ws, 0.2) if m["t"] == "pose"]  # no frame yet
        ws.send(_frame(1))
        _recv(ws, "ack")
        gw.note_delivered(gw.latest())
        box["snap"] = _pose_snap(2)
        pose = _recv(ws, "pose")
        assert pose["space"] == "upright_norm"
        assert pose["kps"][0] == [0.5, 0.25]
    finally:
        ws.close()


def _wav(seconds=0.5, rate=16000):
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def _recv_binary(ws, timeout=2.0):
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        msg = ws.recv(timeout=remaining)
        if isinstance(msg, bytes):
            return msg
    raise AssertionError("no binary message")


def test_audio_goes_only_to_a_phone_that_asked_for_it(gw):
    from mobile.protocol import AUDIO_HEADER_SIZE, AudioHeader

    assert gw.send_audio(_wav(), ".wav", "cue") is None  # nobody connected
    ws = _open(gw)  # hello without "audio"
    try:
        assert gw.send_audio(_wav(), ".wav", "cue") is None
    finally:
        ws.close()
    _wait_until(lambda: not gw.connected)

    ws = connect(_url(gw), proxy=None, open_timeout=3)
    try:
        ws.send(json.dumps({**hello_message("Pixel 8", app="test"), "audio": True}))
        _recv(ws, "welcome")
        clip = _wav(0.5)
        assert gw.send_audio(clip, ".wav", "coach") == pytest.approx(0.5)
        msg = _recv_binary(ws)
        h = AudioHeader.unpack(msg)
        assert (h.duration_ms, h.kind) == (500, 1)
        assert msg[AUDIO_HEADER_SIZE:] == clip
        assert (
            gw.send_audio(b"not audio", ".ogg", "cue") is None
        )  # unplayable -> Mac plays
    finally:
        ws.close()
