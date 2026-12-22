"""PipelineEngine with source="phone": wait-for-client during load, pairing info
in the snapshot, and survivable stream gaps (auto-pause, no error)."""

import threading
import time
from dataclasses import replace

import pytest

from engine.engine import EngineConfig, PipelineEngine, default_deps
from engine.events import EventKind
from tests.engine.test_engine import _deps, _FakeCapture, _FakeLLM, _fast_config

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
        self.left = threading.Event()

    def disconnect(self):
        """The user taps Disconnect in the app."""
        self.phone.clear()
        self.left.set()

    def take_departure(self):
        left = self.left.is_set()
        self.left.clear()
        return left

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


# ── the user disconnects the phone: back to the pairing screen ─────────────────


def _assert_pairing_screen(engine):
    assert _wait(lambda: engine.snapshot().status == "loading")
    snap = engine.snapshot()
    cam = _step(snap, "camera")
    assert cam.status == "loading" and "waiting for phone" in cam.detail
    assert all(s.status in ("ok", "skipped") for s in snap.loading if s is not cam)
    assert snap.camera.connected is False and snap.camera.client is None
    assert snap.camera.pair_url == PAIR
    assert snap.camera.frame_seq == 0 and snap.camera.jpeg is None
    assert snap.pose.overlay_jpeg is None
    assert snap.routine.t0 is None and snap.routine.paused is False
    assert snap.scoring.set_scores == () and snap.llm.last_text == ""


def test_disconnect_before_the_routine_shows_the_qr_and_pairs_again(tmp_path):
    cap = _FakePhoneCapture()
    engine = _phone_engine(tmp_path, cap)
    engine.start()
    try:
        assert _wait(lambda: engine.snapshot().camera.frame_seq > 0)
        session = engine.session().session_id
        cap.disconnect()
        _assert_pairing_screen(engine)
        assert engine.session().session_id == session  # nothing was recorded
        cap.phone.set()
        assert _wait(lambda: engine.snapshot().status == "ready")
        assert _wait(lambda: engine.snapshot().camera.frame_seq > 0)
    finally:
        engine.stop()


def test_disconnect_mid_hold_ends_the_session_and_the_next_one_is_clean(tmp_path):
    cap = _FakePhoneCapture()
    routine = replace(_fast_config(tmp_path).routine, hold_s=1.0)
    engine = _phone_engine(tmp_path, cap, routine=routine)
    engine.start()
    try:
        assert _wait(lambda: engine.snapshot().status == "ready")
        engine.set_language("en")
        engine.begin_routine()
        assert _wait(lambda: engine.snapshot().routine.phase == "hold")
        engine.pause()
        old, last_seq = engine.session(), engine.events_since(0)[-1].seq
        cap.disconnect()
        _assert_pairing_screen(engine)

        new = engine.session()
        assert new.session_id != old.session_id
        assert (
            old.metrics_path.exists() and "disconnected" in old.events_path.read_text()
        )
        assert not engine.metrics().rows()
        assert engine.language == "en"  # a setting, not part of the session
        # The cue clips stay replayable from the new session's folder.
        assert engine.clips() and {c.kind for c in engine.clips()} == {"cue"}
        assert all(c.resolve(new.audio_dir).exists() for c in engine.clips())

        cap.phone.set()
        assert _wait(lambda: engine.snapshot().status == "ready")
        time.sleep(0.1)
        assert engine.snapshot().routine.phase == "setup"  # waits for ▶ again
        engine.begin_routine()
        assert _wait(lambda: engine.snapshot().status == "finished", timeout=10)
        events = engine.events_since(0)
        assert all(e.seq > last_seq for e in events)  # seq never goes back
        assert [e.kind for e in events].count(EventKind.SET_COMPLETE.value) == 2
        assert new.manifest_path.exists() and not old.manifest_path.exists()
    finally:
        engine.stop()


def test_disconnect_after_the_results_shows_the_qr(tmp_path):
    cap = _FakePhoneCapture()
    engine = _phone_engine(tmp_path, cap)
    engine.start()
    try:
        assert _wait(lambda: engine.snapshot().status == "ready")
        engine.begin_routine()
        assert _wait(lambda: engine.snapshot().status == "finished", timeout=10)
        time.sleep(0.3)
        assert engine.snapshot().status == "finished"  # results stay up meanwhile
        assert len(engine.snapshot().scoring.set_scores) == 2
        old = engine.session()
        cap.disconnect()
        _assert_pairing_screen(engine)
        assert old.manifest_path.exists()
    finally:
        engine.stop()


def test_a_finished_routine_survives_a_blip_but_not_a_phone_that_is_gone(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("engine.engine._FINISHED_GONE_S", 0.8)
    cap = _FakePhoneCapture()
    engine = _phone_engine(tmp_path, cap)
    engine.start()
    try:
        assert _wait(lambda: engine.snapshot().status == "ready")
        engine.begin_routine()
        assert _wait(lambda: engine.snapshot().status == "finished", timeout=10)
        cap.phone.clear()  # dropped, no goodbye
        assert _wait(lambda: not engine.snapshot().camera.connected)
        cap.phone.set()
        assert _wait(lambda: engine.snapshot().camera.connected)
        assert engine.snapshot().status == "finished"
        cap.phone.clear()
        _assert_pairing_screen(engine)
    finally:
        engine.stop()


def test_disconnect_and_instant_reconnect_still_starts_a_new_session(tmp_path):
    cap = _FakePhoneCapture()
    engine = _phone_engine(tmp_path, cap)
    engine.start()
    try:
        assert _wait(lambda: engine.snapshot().status == "ready")
        engine.begin_routine()
        assert _wait(lambda: engine.snapshot().routine.phase == "hold")
        old = engine.session().session_id
        cap.left.set()  # left and came back between two frames
        assert _wait(lambda: engine.session().session_id != old)
        assert _wait(lambda: engine.snapshot().status == "ready")
        assert engine.snapshot().routine.t0 is None
    finally:
        engine.stop()


def test_stop_on_the_pairing_screen_after_a_disconnect_is_prompt(tmp_path):
    cap = _FakePhoneCapture()
    engine = _phone_engine(tmp_path, cap)
    engine.start()
    assert _wait(lambda: engine.snapshot().status == "ready")
    cap.disconnect()
    _assert_pairing_screen(engine)
    t0 = time.monotonic()
    engine.stop()
    assert time.monotonic() - t0 < 2.0
    assert engine.snapshot().status == "stopped"


def test_a_coach_reply_for_the_old_session_is_ignored(tmp_path):
    release = threading.Event()

    class _SlowLLM(_FakeLLM):
        def generate(self, payload, **kwargs):
            release.wait(5.0)
            return "ดีมากค่ะ"

    cap = _FakePhoneCapture()
    cfg = replace(_fast_config(tmp_path), source="phone", live_first_delay_s=0.0)
    deps = _deps(make_capture=lambda c: cap, make_llm=lambda: _SlowLLM())
    engine = PipelineEngine(cfg, deps=deps)
    engine.start()
    try:
        assert _wait(lambda: engine.snapshot().status == "ready")
        engine.begin_routine()
        assert _wait(lambda: engine.snapshot().llm.submits > 0)
        cap.disconnect()
        _assert_pairing_screen(engine)
        release.set()
        time.sleep(0.3)
        assert engine.snapshot().llm.last_text == ""
        kinds = [e.kind for e in engine.events_since(0)]
        assert EventKind.LLM_RESULT.value not in kinds
    finally:
        release.set()
        engine.stop()
