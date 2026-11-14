"""PipelineEngine with source="phone": wait-for-client during load, pairing info
in the snapshot, and survivable stream gaps (auto-pause, no error)."""

import threading
import time
from dataclasses import replace

import pytest

from engine.engine import EngineConfig, PipelineEngine, default_deps
from engine.events import EventKind
from tests.engine.test_engine import _deps, _FakeCapture, _fast_config

PAIR = "ws://10.0.0.2:8765/v1/stream?token=" + "t" * 32


class _FakePhoneCapture(_FakeCapture):
    """Stands in for mobile.capture.StreamCapture: frames only flow while a
    phone is connected and not `lost`."""

    reconnectable = True

    def __init__(self, connected=True):
        super().__init__()
        self.phone = threading.Event()
        if connected:
            self.phone.set()
        self.lost = threading.Event()

    def wait_for_client(self, timeout, abort=None):
        return self.phone.wait(timeout)

    def read_latest_with_ts(self, timeout=1.0):
        if not self.phone.is_set() or self.lost.is_set():
            time.sleep(min(timeout, 0.05))  # a real read blocks up to `timeout`
            return None
        return super().read_latest_with_ts(timeout)

    def status(self):
        up = self.phone.is_set() and not self.lost.is_set()
        return {
            "connected": up,
            "device": "Pixel 8" if self.phone.is_set() else None,
            "pair_url": PAIR,
            "usb_pair_url": PAIR.replace("10.0.0.2", "127.0.0.1"),
            "uplink_fps": 30.0 if up else 0.0,
            "kbps": 2100.0,
            "rtt_ms": 12.5,
            "overwritten": 0,
            "last_frame_age_s": 0.01,
        }


def _phone_engine(tmp_path, cap, **cfg_kw):
    cfg = replace(_fast_config(tmp_path), source="phone", **cfg_kw)
    return PipelineEngine(cfg, deps=_deps(make_capture=lambda c: cap))


def _wait(pred, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def _step(snap, name):
    return next(s for s in snap.loading if s.name == name)


# ── config ─────────────────────────────────────────────────────────────────────


def test_config_accepts_phone_and_rejects_unknown_sources():
    assert EngineConfig(source="phone").validate().stream_port == 8765
    with pytest.raises(ValueError, match="source"):
        EngineConfig(source="carrier-pigeon").validate()


def test_default_deps_builds_a_stream_capture_on_the_configured_port():
    from mobile.capture import StreamCapture

    cap = default_deps().make_capture(EngineConfig(source="phone", stream_port=0))
    assert isinstance(cap, StreamCapture)
    assert cap._port == 0 and cap._gw is None  # no server until start()


# ── load: wait for the phone ───────────────────────────────────────────────────


def test_models_load_while_waiting_and_ready_follows_the_phone(tmp_path):
    cap = _FakePhoneCapture(connected=False)
    engine = _phone_engine(tmp_path, cap)
    engine.start()
    try:
        # Every model stage finishes while the camera step still waits.
        assert _wait(lambda: _step(engine.snapshot(), "tts").status == "ok")
        time.sleep(0.2)
        snap = engine.snapshot()
        assert snap.status == "loading"
        cam = _step(snap, "camera")
        assert cam.status == "loading" and "waiting for phone" in cam.detail
        assert snap.camera.source == "phone"
        assert snap.camera.pair_url == PAIR  # the dashboard can draw the QR
        assert snap.camera.usb_pair_url.startswith("ws://127.0.0.1:")
        assert snap.camera.connected is False

        cap.phone.set()
        assert _wait(lambda: engine.snapshot().status == "ready")
        snap = engine.snapshot()
        cam = _step(snap, "camera")
        assert cam.status == "ok" and "Pixel 8" in cam.detail
        assert snap.camera.connected is True and snap.camera.client == "Pixel 8"
        kinds = [e.kind for e in engine.events_since(0)]
        assert EventKind.CAMERA_CONNECTED.value in kinds
    finally:
        engine.stop()


def test_no_phone_within_timeout_is_an_actionable_error(tmp_path):
    cap = _FakePhoneCapture(connected=False)
    engine = _phone_engine(tmp_path, cap, phone_connect_timeout_s=0.3)
    engine.start()
    try:
        assert _wait(lambda: engine.snapshot().status == "error")
        snap = engine.snapshot()
        assert "no phone connected" in snap.error and "adb reverse" in snap.error
        assert _step(snap, "camera").status == "failed"
    finally:
        engine.stop()


def test_stop_while_waiting_for_the_phone_is_prompt(tmp_path):
    cap = _FakePhoneCapture(connected=False)
    engine = _phone_engine(tmp_path, cap)
    engine.start()
    assert _wait(lambda: _step(engine.snapshot(), "tts").status == "ok")
    t0 = time.monotonic()
    engine.stop()
    assert time.monotonic() - t0 < 2.0
    assert engine.snapshot().status == "stopped"


# ── stream gaps ────────────────────────────────────────────────────────────────


def test_phone_drop_mid_hold_pauses_instead_of_failing(tmp_path):
    cap = _FakePhoneCapture()
    engine = _phone_engine(
        tmp_path, cap, routine=replace(_fast_config(tmp_path).routine, hold_s=1.5)
    )
    engine.start()
    try:
        assert _wait(lambda: engine.snapshot().status == "ready")
        engine.begin_routine()
        assert _wait(lambda: engine.snapshot().routine.phase == "hold")
        time.sleep(0.2)

        cap.lost.set()
        assert _wait(lambda: not engine.snapshot().camera.connected)
        lost = engine.snapshot()
        assert lost.status == "running"  # not "error": a phone gap is survivable
        assert lost.routine.paused is True and engine.paused
        assert lost.camera.fps == 0.0
        kinds = [e.kind for e in engine.events_since(0)]
        assert EventKind.CAMERA_LOST.value in kinds

        time.sleep(0.5)  # a real outage; the routine clock must not move
        cap.lost.clear()
        assert _wait(lambda: engine.snapshot().camera.connected)
        back = engine.snapshot()
        assert back.routine.phase == "hold" and back.routine.paused is True
        # The detection delay + outage were not counted as hold time.
        assert abs(back.routine.hold_elapsed_s - lost.routine.hold_elapsed_s) < 0.15
        msgs = [e.message for e in engine.events_since(0)]
        assert any("press ▶ to resume" in m for m in msgs)

        engine.resume()
        assert _wait(lambda: engine.snapshot().status == "finished", timeout=10)
        kinds = [e.kind for e in engine.events_since(0)]
        assert kinds.count(EventKind.SET_COMPLETE.value) == 2
    finally:
        engine.stop()


def test_phone_drop_before_the_routine_does_not_pause(tmp_path):
    cap = _FakePhoneCapture()
    engine = _phone_engine(tmp_path, cap)
    engine.start()
    try:
        assert _wait(lambda: engine.snapshot().status == "ready")
        cap.lost.set()
        assert _wait(lambda: not engine.snapshot().camera.connected)
        assert engine.paused is False  # nothing to pause in SETUP
        cap.lost.clear()
        assert _wait(lambda: engine.snapshot().camera.connected)
        engine.begin_routine()
        assert _wait(lambda: engine.snapshot().status == "finished", timeout=10)
    finally:
        engine.stop()


def test_running_snapshot_carries_link_stats(tmp_path):
    cap = _FakePhoneCapture()
    engine = _phone_engine(tmp_path, cap)
    engine.start()
    try:
        assert _wait(lambda: engine.snapshot().status == "ready")
        assert _wait(lambda: engine.snapshot().camera.frame_seq > 3)
        cam = engine.snapshot().camera
        assert cam.client == "Pixel 8" and cam.pair_url == PAIR
        assert cam.link["uplink_fps"] == 30.0 and cam.link["rtt_ms"] == 12.5
    finally:
        engine.stop()
