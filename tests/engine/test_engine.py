import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from engine.engine import ALL_CUES, CUES, EngineConfig, EngineDeps, PipelineEngine
from engine.events import EventKind
from engine.session import SessionPaths
from routine import RoutineConfig


class _FakeCapture:
    """Emits a synthetic frame on every read. Every OTHER read repeats the
    previous timestamp (the loop runs faster than a real camera), so the
    engine's frame-dedup branch — "same ts, reuse last kps, skip inference" —
    is exercised rather than silently bypassed."""

    def __init__(self):
        self.started = False
        self.reads = 0
        self._ts = 0.0

    def start(self):
        self.started = True

    def read_latest_with_ts(self, timeout=1.0):
        self.reads += 1
        if self.reads % 2 == 1:
            self._ts = time.monotonic()  # fresh camera frame
        frame = np.full((240, 320, 3), 40, dtype=np.uint8)
        return frame, self._ts  # duplicate ts on even reads

    def stop(self):
        self.started = False


class _LosingCapture(_FakeCapture):
    """Like _FakeCapture, but starts returning None (as a real capture does on
    a 2s read timeout) once `lose` is set — simulating a camera unplugged or a
    dropped IP-webcam connection mid-routine."""

    def __init__(self):
        super().__init__()
        self.lose = threading.Event()

    def read_latest_with_ts(self, timeout=1.0):
        if self.lose.is_set():
            return None
        return super().read_latest_with_ts(timeout=timeout)


class _FakePose2D:
    """Returns a front-facing, well-scored pose tilted to the LEFT target.

    Nose at x=110 against shoulders at x=120/200 gives
    head_lateral_tilt_2d ≈ -35.5°, inside NeckStretchLeft's -35 ± 10 window
    (x=130 would be -23.2°, outside it, and the in-target / drift paths would
    never run). The same static pose is also fed to the calibration window; in
    the fast test config POSITIONING lasts 0.1 s, so only a handful of samples
    (< 30) arrive and `calibrate_from_samples` raises `CalibrationError` — the
    engine then falls back to a zero baseline (absolute-angle mode). That is
    deliberate: with a real calibration this static pose would be subtracted as
    the user's neutral and the measured delta would be 0°.
    """

    def __init__(self):
        self.calls = 0

    def infer(self, frame):
        self.calls += 1
        kps = np.zeros((17, 2), dtype=np.float32)
        scores = np.full((17,), 0.9, dtype=np.float32)
        kps[0] = (110, 60)  # nose, offset left of mid-shoulder -> ~-35.5 deg
        kps[3] = (90, 70)  # l_ear
        kps[4] = (170, 70)  # r_ear
        kps[5] = (120, 130)  # l_shoulder
        kps[6] = (200, 130)  # r_shoulder
        kps[11] = (130, 220)  # l_hip
        kps[12] = (190, 220)  # r_hip
        return kps, scores


class _FakeLLM:
    def generate(self, payload, **kwargs):
        return "ทำได้ดีมาก ค้างไว้แบบนี้"

    def warmup(self):
        return None


class _RaisingLLM(_FakeLLM):
    def generate(self, payload, **kwargs):
        raise RuntimeError("boom")


class _FakeTTS:
    def synthesize(self, text):
        return b"RIFFfake", ".wav"


def _deps(**overrides):
    kw = dict(
        make_capture=lambda cfg: _FakeCapture(),
        make_pose2d=lambda: _FakePose2D(),
        make_pose3d=lambda: (None, None, None),
        make_llm=lambda: _FakeLLM(),
        make_tts=lambda cfg: _FakeTTS(),
        audio_player=lambda audio, suffix: None,
        encoder=lambda src, dst, bitrate="96k": False,  # keep wav, skip ffmpeg
    )
    kw.update(overrides)
    return EngineDeps(**kw)


def _wait_ready(engine, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and engine.snapshot().status != "ready":
        time.sleep(0.02)
    assert engine.snapshot().status == "ready", engine.snapshot().error


def _fast_config(tmp_path):
    return EngineConfig(
        runs_dir=tmp_path,
        tts_cue_cache_dir=tmp_path / "cues",
        enable_3d=False,
        live_submit_interval_s=0.05,
        routine=RoutineConfig(
            hold_s=0.3,
            order=("left", "right"),
            position_hold_s=0.1,
            countdown_s=1,
            transition_s=0.1,
            summary_s=0.1,
        ),
    )


def _run_to_completion(engine, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if engine.snapshot().status in ("finished", "error"):
            return engine.snapshot()
        time.sleep(0.02)
    raise AssertionError(f"engine never finished; status={engine.snapshot().status}")


def test_config_rejects_ip_source_without_url():
    try:
        EngineConfig(source="ip", url=None).validate()
    except ValueError as exc:
        assert "url" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError")


def test_engine_reaches_ready_and_reports_load_steps(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().status != "ready":
            time.sleep(0.02)
        snap = engine.snapshot()
        assert snap.status == "ready"
        assert [s.name for s in snap.loading] == [
            "camera",
            "pose2d",
            "pose3d",
            "llm",
            "tts",
        ]
        assert all(s.status in ("ok", "skipped") for s in snap.loading)
    finally:
        engine.stop()


def test_loaded_model_graph_is_frozen_out_of_gc(tmp_path):
    # Once the weights are loaded the engine moves them into the GC's permanent
    # generation so a full collection (Streamlit's, or an automatic gen-2 one)
    # no longer walks ~8 GB of parameter trees while holding the GIL.
    import gc

    before = gc.get_freeze_count()
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        assert gc.get_freeze_count() > before
    finally:
        engine.stop()


def test_full_routine_emits_the_expected_event_sequence(tmp_path):
    captures, poses = [], []
    deps = _deps(
        make_capture=lambda cfg: captures.append(_FakeCapture()) or captures[-1],
        make_pose2d=lambda: poses.append(_FakePose2D()) or poses[-1],
    )
    engine = PipelineEngine(_fast_config(tmp_path), deps=deps)
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        snap = _run_to_completion(engine)
        kinds = [e.kind for e in engine.events_since(0)]
        assert EventKind.POSITION_OK.value in kinds
        assert kinds.count(EventKind.SET_STARTED.value) == 2
        assert kinds.count(EventKind.SET_COMPLETE.value) == 2
        assert EventKind.SWITCH_SIDES.value in kinds
        assert EventKind.ROUTINE_COMPLETE.value in kinds
        assert len(snap.scoring.set_scores) == 2
        # The fake pose sits inside the LEFT target, so set 0 must have
        # accumulated in-target time (fix 7: -35.5 deg vs -35 +/- 10).
        metrics = engine.metrics()
        assert any(r.in_target and r.set_index == 0 for r in metrics.rows()), (
            "no in-target frame was ever recorded for set 0"
        )
        set0 = [
            e
            for e in engine.events_since(0)
            if e.kind == EventKind.SET_COMPLETE.value and e.data["set_index"] == 0
        ]
        assert set0 and set0[0].data["in_target_ms"] > 0
        # Smoothstep scoring: -35.5 deg is 0.5 deg off the LEFT target (inside
        # the 5 deg dead zone) -> every scored frame is x1.0 -> 100/100. The
        # RIGHT set (+35 target) is 70 deg off -> x0.0 -> 0/100.
        assert set0[0].data["score"] == 100
        assert set0[0].data["mean_multiplier"] == 1.0
        assert snap.scoring.set_scores == (100, 0)
        # The curve bounds ride on the snapshot so the phone guide can match them.
        assert (snap.scoring.dead_zone_deg, snap.scoring.max_error_deg) == (5.0, 25.0)
        # Frame dedup: every other capture read repeats its timestamp, so
        # inference must run on strictly fewer frames than were read.
        assert poses[0].calls < captures[0].reads
        assert poses[0].calls > 0
    finally:
        engine.stop()


def test_snapshot_carries_jpeg_frames_and_pose_state(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().camera.jpeg is None:
            time.sleep(0.02)
        snap = engine.snapshot()
        assert snap.camera.jpeg[:2] == b"\xff\xd8"
        assert snap.pose.overlay_jpeg[:2] == b"\xff\xd8"
        assert snap.pose.ok is True
        assert snap.pose.view in ("front", "three_quarter")
    finally:
        engine.stop()


def test_session_artifacts_are_written(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        _run_to_completion(engine)
    finally:
        engine.stop()
    session = engine.session()
    assert session.events_path.stat().st_size > 0
    assert session.metrics_path.exists()
    assert session.read_manifest()["exercise_key"] == "neck_stretch"
    assert (session.audio_dir / "index.json").exists()
    assert len(SessionPaths.list_sessions(tmp_path)) == 1


def test_voice_clips_are_archived_for_cues_and_coaching(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        _run_to_completion(engine)
        kinds = {c.kind for c in engine.snapshot().voice.clips}
    finally:
        engine.stop()
    assert "cue" in kinds


def test_stop_is_idempotent_and_releases_the_capture(tmp_path):
    deps = _deps()
    captures = []
    deps = EngineDeps(
        make_capture=lambda cfg: captures.append(_FakeCapture()) or captures[-1],
        make_pose2d=deps.make_pose2d,
        make_pose3d=deps.make_pose3d,
        make_llm=deps.make_llm,
        make_tts=deps.make_tts,
        audio_player=deps.audio_player,
        encoder=deps.encoder,
    )
    engine = PipelineEngine(_fast_config(tmp_path), deps=deps)
    engine.start()
    _wait_ready(engine)
    engine.stop()
    engine.stop()
    assert captures[0].started is False
    # A stopped engine must never spawn a second pipeline.
    engine.start()
    assert engine.snapshot().status != "loading"
    assert engine._thread is None or not engine._thread.is_alive()


def test_stop_during_load_does_not_leak_workers(tmp_path):
    """stop() while a dep loader is still blocking must (a) wait for _load to
    unwind and (b) leave no LLM/TTS worker threads behind — _load() checks
    _running between steps and bails out."""
    release = threading.Event()
    entered = threading.Event()

    def _slow_pose2d():
        entered.set()
        release.wait(timeout=5.0)
        return _FakePose2D()

    llm_made = []
    deps = _deps(
        make_pose2d=_slow_pose2d,
        make_llm=lambda: llm_made.append(_FakeLLM()) or llm_made[-1],
    )
    engine = PipelineEngine(_fast_config(tmp_path), deps=deps)
    engine.start()
    assert entered.wait(timeout=5.0)
    assert engine.snapshot().status == "loading"

    stopper = threading.Thread(target=engine.stop)
    stopper.start()
    time.sleep(0.1)
    assert stopper.is_alive()  # stop() blocks while the loader is stuck
    release.set()
    stopper.join(timeout=5.0)
    assert not stopper.is_alive()

    assert llm_made == []  # load aborted before the LLM step
    assert engine._llm_worker is None
    assert engine._tts_worker is None
    assert engine.snapshot().status == "stopped"
    assert not (engine._thread and engine._thread.is_alive())


def test_llm_exception_clears_busy_and_emits_a_result(tmp_path):
    cfg = _fast_config(tmp_path)
    engine = PipelineEngine(cfg, deps=_deps(make_llm=lambda: _RaisingLLM()))
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().llm.results == 0:
            time.sleep(0.02)
        snap = engine.snapshot()
        assert snap.llm.results >= 1
        assert snap.llm.busy is False
        assert snap.llm.last_text.startswith("[LLM error")
        results = [
            e for e in engine.events_since(0) if e.kind == EventKind.LLM_RESULT.value
        ]
        assert results and results[0].message.startswith("[LLM error")
    finally:
        engine.stop()


def test_tts_events_are_emitted_at_play_time_not_precache_time(tmp_path):
    """Cues are synthesized before t0; the TTS_CUE event must carry the play
    time (elapsed_s >= 0) and the cue key, not the precache time."""
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        # Nothing has been *spoken* yet — only archived.
        kinds = [e.kind for e in engine.events_since(0)]
        assert EventKind.AUDIO_SAVED.value in kinds
        assert EventKind.TTS_CUE.value not in kinds
        engine.begin_routine()
        _run_to_completion(engine)
    finally:
        engine.stop()
    cues = [e for e in engine.events_since(0) if e.kind == EventKind.TTS_CUE.value]
    assert cues
    assert all(c.elapsed_s >= 0 for c in cues)
    # countdown_s=1 in the fast config, so only count_1 is ever spoken.
    assert {c.data["key"] for c in cues} >= {"count_1", "start_left", "done"}
    saved = [e for e in engine.events_since(0) if e.kind == EventKind.AUDIO_SAVED.value]
    cue_paths = [e.data["path"] for e in saved if e.data["kind"] == "cue"]
    assert any(p.endswith("_cue_count_3.wav") for p in cue_paths), cue_paths


def test_a_failed_model_load_lands_in_error_with_an_actionable_message(tmp_path):
    deps = _deps()
    broken = EngineDeps(
        make_capture=deps.make_capture,
        make_pose2d=lambda: (_ for _ in ()).throw(RuntimeError("no ONNX weights")),
        make_pose3d=deps.make_pose3d,
        make_llm=deps.make_llm,
        make_tts=deps.make_tts,
        audio_player=deps.audio_player,
        encoder=deps.encoder,
    )
    engine = PipelineEngine(_fast_config(tmp_path), deps=broken)
    engine.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().status != "error":
            time.sleep(0.02)
        snap = engine.snapshot()
        assert snap.status == "error"
        assert "pose2d" in snap.error
        assert "download_models" in snap.error  # tells the presenter what to do
        step = next(s for s in snap.loading if s.name == "pose2d")
        assert step.status == "failed"
    finally:
        engine.stop()


def test_an_unavailable_3d_lifter_does_not_stop_the_routine(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().status != "ready":
            time.sleep(0.02)
        engine.begin_routine()
        snap = _run_to_completion(engine)
        assert snap.status == "finished"
        assert snap.pose.rig_3d is None
    finally:
        engine.stop()


def test_losing_the_camera_mid_loop_lands_in_error(tmp_path):
    """A camera unplugged (or an IP-webcam feed dropping) mid-routine is a
    realistic on-stage failure. The loop's read_latest_with_ts(timeout=2.0)
    returning None must land the engine in status=error with a CAMERA_LOST
    event, not hang or crash the pipeline thread."""
    cap = _LosingCapture()
    deps = _deps(make_capture=lambda cfg: cap)
    engine = PipelineEngine(_fast_config(tmp_path), deps=deps)
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().status != "running":
            time.sleep(0.02)
        assert engine.snapshot().status == "running"

        cap.lose.set()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().status != "error":
            time.sleep(0.02)
        snap = engine.snapshot()
        assert snap.status == "error"
        assert "camera" in snap.error.lower()
        kinds = [e.kind for e in engine.events_since(0)]
        assert EventKind.CAMERA_LOST.value in kinds
    finally:
        engine.stop()


def test_stop_before_start_is_safe_and_idempotent(tmp_path):
    """A presenter double-clicking ■ Stop (or the UI calling release_engine()
    on an engine that never got to start()) must not raise or hang."""
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.stop()
    engine.stop()
    assert engine.snapshot().status == "stopped"
    assert engine._thread is None


def test_calibration_succeeds_with_enough_clean_frames(tmp_path):
    """`_fast_config`'s position_hold_s=0.1 s never gathers the >= 30 clean
    frames `calibrate_from_samples` requires (the loop is capped at 30 fps, so
    0.1 s of POSITIONING yields only a handful of samples), so the SUCCESSFUL
    calibration branch — where `baseline` becomes a real BaselinePose and
    every subsequent measure() turns baseline-relative — was never exercised
    by any test. position_hold_s=1.5 s here is long enough at 30 fps to clear
    the 30-sample floor and flip the branch.

    Do NOT assert on the resulting score: the fixture's pose is static, so a
    real calibration adopts it as the user's own neutral and the measured
    delta collapses towards 0, which happens to score low (20/100) against
    NeckStretchLeft's target. That is a known artifact of a static synthetic
    pose being used as both the sample and the probe, not a bug — asserting
    on it would pin the artifact instead of the calibration behavior this
    test exists to cover.
    """
    cfg = EngineConfig(
        runs_dir=tmp_path,
        enable_3d=False,
        live_submit_interval_s=0.05,
        routine=RoutineConfig(
            hold_s=0.3,
            order=("left", "right"),
            position_hold_s=1.5,
            countdown_s=1,
            transition_s=0.1,
            summary_s=0.1,
        ),
    )
    engine = PipelineEngine(cfg, deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        deadline = time.monotonic() + 10.0
        while (
            time.monotonic() < deadline
            and EventKind.CALIBRATED.value
            not in [e.kind for e in engine.events_since(0)]
            and EventKind.CALIBRATION_FAILED.value
            not in [e.kind for e in engine.events_since(0)]
        ):
            time.sleep(0.02)
        kinds = [e.kind for e in engine.events_since(0)]
        assert kinds.count(EventKind.CALIBRATED.value) == 1
        assert EventKind.CALIBRATION_FAILED.value not in kinds
        assert engine.snapshot().scoring.baseline_tilt_deg is not None
    finally:
        engine.stop()


def test_pause_freezes_the_routine_clock_and_resume_continues(tmp_path):
    """`pause()` must stop the FSM advancing (and hold scoring accumulating)
    while camera/pose keep publishing; `resume()` picks up where it left off
    so the routine still completes with its full event sequence."""
    cfg = _fast_config(tmp_path)
    engine = PipelineEngine(cfg, deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and engine.snapshot().routine.phase != "hold":
            time.sleep(0.01)
        assert engine.snapshot().routine.phase == "hold"

        engine.pause()
        time.sleep(0.05)
        frozen = engine.snapshot()
        assert frozen.routine.paused is True
        seq_before = frozen.camera.frame_seq
        time.sleep(cfg.routine.hold_s + 0.3)  # longer than the whole hold
        snap = engine.snapshot()
        assert snap.routine.phase == "hold", "phase advanced while paused"
        assert abs(snap.routine.hold_elapsed_s - frozen.routine.hold_elapsed_s) < 0.05
        assert snap.camera.frame_seq > seq_before, "camera stalled while paused"

        engine.resume()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and engine.snapshot().status != "finished":
            time.sleep(0.02)
        assert engine.snapshot().status == "finished"
        assert engine.snapshot().routine.paused is False
        kinds = [e.kind for e in engine.events_since(0)]
        assert kinds.count(EventKind.SET_COMPLETE.value) == 2
    finally:
        engine.stop()


def test_tts_load_step_reports_cue_cache_hits(tmp_path):
    """First launch synthesizes every cue (0 hits); the next engine built with
    the same cache dir loads them all from disk without touching the TTS."""
    cfg = _fast_config(tmp_path)
    first = PipelineEngine(cfg, deps=_deps())
    first.start()
    try:
        _wait_ready(first)
        tts_step = next(s for s in first.snapshot().loading if s.name == "tts")
        assert "0/" in tts_step.detail and "cues from cache" in tts_step.detail
    finally:
        first.stop()

    calls = []

    class _CountingTTS(_FakeTTS):
        # Same voice identity as `_FakeTTS` (the cache is keyed on `cache_id`,
        # falling back to the class name) — only the call counting differs.
        cache_id = "_FakeTTS"

        def synthesize(self, text):
            calls.append(text)
            return super().synthesize(text)

    second = PipelineEngine(cfg, deps=_deps(make_tts=lambda cfg: _CountingTTS()))
    second.start()
    try:
        _wait_ready(second)
        tts_step = next(s for s in second.snapshot().loading if s.name == "tts")
        assert f"{len(ALL_CUES)}/{len(ALL_CUES)} cues from cache" in tts_step.detail
        assert calls == []  # every cue came from the disk cache
    finally:
        second.stop()


def test_config_rejects_a_bad_rotation():
    import pytest

    with pytest.raises(ValueError):
        EngineConfig(source="ip", url="http://x:8080", rotate=45).validate()
    assert EngineConfig(source="ip", url="http://x:8080", rotate=270).validate()


def test_tilt_is_measured_live_on_every_frame_not_only_during_hold(tmp_path):
    """The angle panel is a real-time readout: the engine measures the head
    tilt as soon as frames arrive (SETUP, before ▶ Start), and keeps measuring
    outside HOLD. Only pass/fail scoring is confined to the hold window, so
    `in_target` stays False and no violations are raised here."""
    import math

    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and math.isnan(
            engine.snapshot().scoring.measured_deg
        ):
            time.sleep(0.02)
        snap = engine.snapshot()
        assert snap.routine.phase == "setup"
        s = snap.scoring
        assert abs(s.measured_deg - (-35.5)) < 2.0  # the _FakePose2D fixture
        assert s.raw_tilt_deg == s.measured_deg  # no baseline yet
        assert s.in_target is False
        assert s.violations == ()
    finally:
        engine.stop()


# ── audio sink (coach voice on the phone) ──────────────────────────────────────


def test_audio_goes_to_the_sink_when_it_takes_the_clip(tmp_path):
    played, sunk = [], []
    engine = PipelineEngine(
        _fast_config(tmp_path),
        deps=_deps(audio_player=lambda audio, suffix: played.append(suffix)),
    )
    try:
        engine._play_audio(b"a", ".wav")  # no sink: the Mac plays it
        assert played == [".wav"]

        engine.set_audio_sink(lambda audio, suffix, kind: sunk.append(kind) or 0.01)
        engine._on_play("coach", "ดีมาก", None, True)
        engine._play_audio(b"b", ".wav")
        assert sunk == ["coach"] and played == [".wav"]  # phone played it, Mac silent

        engine.set_audio_sink(lambda audio, suffix, kind: None)  # phone declined
        engine._play_audio(b"c", ".aiff")
        assert played == [".wav", ".aiff"]

        engine.set_audio_sink(None)
        engine._play_audio(b"d", ".wav")
        assert played[-1] == ".wav" and len(played) == 3
    finally:
        engine.stop()


def test_audio_sink_failure_falls_back_to_the_mac(tmp_path):
    played = []
    engine = PipelineEngine(
        _fast_config(tmp_path),
        deps=_deps(audio_player=lambda audio, suffix: played.append(suffix)),
    )
    try:

        def boom(audio, suffix, kind):
            raise RuntimeError("socket gone")

        engine.set_audio_sink(boom)
        engine._play_audio(b"a", ".wav")
        assert played == [".wav"]
    finally:
        engine.stop()


def test_live_line_is_spoken_and_cleared_before_the_other_side_starts(tmp_path):
    """The phone and dashboard show `llm.last_text`; the left side's advice must
    not still be up when the right hold begins."""
    left_line = "ดีมากค่ะ ค้างไว้แบบนี้นะคะ"

    class _LeftOnlyLLM(_FakeLLM):
        def generate(self, payload, **kwargs):
            if payload.exercise_name.endswith("right"):
                time.sleep(0.5)  # no reply yet while the right side is held
            return left_line

    cfg = replace(_fast_config(tmp_path), live_first_delay_s=0.0)
    engine = PipelineEngine(cfg, deps=_deps(make_llm=lambda: _LeftOnlyLLM()))
    engine.start()
    shown = {0: set(), 1: set()}
    try:
        _wait_ready(engine)
        engine.begin_routine()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and engine.snapshot().status != "finished":
            snap = engine.snapshot()
            if snap.routine.phase == "hold":
                shown[snap.routine.set_index].add(snap.llm.last_text)
            time.sleep(0.005)
        spoken = [
            e.message
            for e in engine.events_since(0)
            if e.kind == EventKind.TTS_SPEAK.value
        ]
    finally:
        engine.stop()
    assert left_line in shown[0]
    assert shown[1] == {""}
    assert left_line in spoken


def test_both_languages_have_the_same_cues():
    assert CUES["th"].keys() == CUES["en"].keys()


def test_english_routine_speaks_and_prompts_in_english(tmp_path):
    asked = []

    class _LLM(_FakeLLM):
        def generate(self, payload, **kwargs):
            asked.append(payload.language)
            return "Great, hold it just like that."

    cfg = replace(_fast_config(tmp_path), live_first_delay_s=0.0, language="en")
    engine = PipelineEngine(cfg, deps=_deps(make_llm=lambda: _LLM()))
    engine.start()
    try:
        _wait_ready(engine)
        assert engine.snapshot().voice.language == "en"
        engine.begin_routine()
        _run_to_completion(engine)
        events = engine.events_since(0)
    finally:
        engine.stop()
    assert set(asked) == {"en"}
    spoken = [e.message for e in events if e.kind in ("tts_cue", "tts_speak")]
    assert CUES["en"]["start_left"] in spoken and CUES["en"]["done"] in spoken
    results = [e.message for e in events if e.kind == "set_complete"]
    assert results == ["Set 1: 100/100", "Set 2: 0/100"]
    assert not any("\u0e00" <= c <= "\u0e7f" for c in "".join(spoken + results))


def test_language_can_be_switched_while_the_engine_runs(tmp_path):
    engine = PipelineEngine(_fast_config(tmp_path), deps=_deps())
    engine.start()
    try:
        _wait_ready(engine)
        assert engine.language == "th"
        seq = engine.snapshot().seq
        engine.set_language("en")
        snap = engine.snapshot()  # visible at once, not on the next frame
        assert (engine.language, snap.voice.language) == ("en", "en")
        assert snap.seq > seq  # the phone is only sent snapshots with a new seq
        engine.set_language("en")  # idempotent: announced once
        engine.begin_routine()
        _run_to_completion(engine)
        engine.set_language("th")  # after the end there is no frame loop
        assert engine.snapshot().voice.language == "th"
        with pytest.raises(ValueError):
            engine.set_language("fr")
        cues = [e.message for e in engine.events_since(0) if e.kind == "tts_cue"]
    finally:
        engine.stop()
    assert cues.count(CUES["en"]["language"]) == 1
    assert CUES["en"]["start_left"] in cues and CUES["th"]["start_left"] not in cues


def test_a_late_reply_in_the_old_language_is_not_shown(tmp_path):
    release = threading.Event()

    class _SlowLLM(_FakeLLM):
        def generate(self, payload, **kwargs):
            release.wait(5.0)
            return "ดีมากค่ะ"

    cfg = replace(_fast_config(tmp_path), live_first_delay_s=0.0)
    engine = PipelineEngine(cfg, deps=_deps(make_llm=lambda: _SlowLLM()))
    engine.start()
    try:
        _wait_ready(engine)
        engine.begin_routine()
        deadline = time.monotonic() + 5.0
        while engine.snapshot().llm.submits == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        engine.set_language("en")
        release.set()
        while engine.snapshot().llm.results == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert engine.snapshot().llm.results >= 1
        first = next(e for e in engine.events_since(0) if e.kind == "llm_result")
        assert first.message == "ดีมากค่ะ"  # still in the log
        spoken = [e.message for e in engine.events_since(0) if e.kind == "tts_speak"]
        assert "ดีมากค่ะ" not in spoken
    finally:
        engine.stop()
