from pathlib import Path

from engine.engine import EngineConfig
from engine.events import EventKind
from engine.fake import FakeEngine
from routine import RoutineConfig


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def _engine(tmp_path):
    clock = _Clock()
    cfg = EngineConfig(
        runs_dir=tmp_path,
        routine=RoutineConfig(hold_s=10.0, order=("left", "right"), countdown_s=3),
    )
    return FakeEngine(config=cfg, clock=clock), clock


def test_starts_idle_then_ready(tmp_path):
    engine, _ = _engine(tmp_path)
    assert engine.snapshot().status == "idle"
    engine.start()
    assert engine.snapshot().status == "ready"
    steps = {s.name: s.status for s in engine.snapshot().loading}
    assert steps.pop("pose3d") == "skipped"  # MotionBERT is out of the demo
    assert all(v == "ok" for v in steps.values())


def test_session_dir_is_created_lazily_under_runs_dir(tmp_path):
    engine, _ = _engine(tmp_path)
    assert list(tmp_path.iterdir()) == []  # constructing touches no disk
    engine.start()
    assert engine.session().root.parent == tmp_path
    assert engine.session().audio_dir.is_dir()


def test_default_runs_dir_is_a_tempdir_not_the_repo():
    engine = FakeEngine(clock=_Clock())
    engine.start()
    root = engine.session().root
    assert "fake-session-" in str(root)
    assert not str(root.resolve()).startswith(str(Path("runs").resolve()))


def test_produces_jpeg_frames(tmp_path):
    engine, _ = _engine(tmp_path)
    engine.start()
    snap = engine.snapshot()
    assert snap.camera.jpeg[:2] == b"\xff\xd8"
    assert snap.pose.overlay_jpeg[:2] == b"\xff\xd8"


def test_walks_the_routine_phases_on_the_injected_clock(tmp_path):
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()
    assert engine.snapshot().routine.phase == "countdown"
    clock.advance(4.0)
    assert engine.snapshot().routine.phase == "hold"
    clock.advance(10.0)
    assert engine.snapshot().routine.phase == "transition"


def test_emits_the_same_event_kinds_as_a_real_run(tmp_path):
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()
    clock.advance(60.0)
    engine.snapshot()
    kinds = {e.kind for e in engine.events_since(0)}
    assert EventKind.SET_STARTED.value in kinds
    assert EventKind.SET_COMPLETE.value in kinds
    assert EventKind.ROUTINE_COMPLETE.value in kinds


def test_reaches_finished_and_reports_set_scores(tmp_path):
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()
    clock.advance(120.0)
    snap = engine.snapshot()
    assert snap.status == "finished"
    assert len(snap.scoring.set_scores) == 2
    assert all(0 <= s <= 100 for s in snap.scoring.set_scores)


def test_metrics_accumulate_during_holds(tmp_path):
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()
    for _ in range(20):
        clock.advance(0.5)
        engine.snapshot()
    assert len(engine.metrics()) > 0


def test_timeline_matches_the_configured_routine(tmp_path):
    engine, _ = _engine(tmp_path)
    assert [e.kind for e in engine.timeline()] == [
        "countdown",
        "hold",
        "transition",
        "countdown",
        "hold",
        "summary",
    ]


def test_wobble_leaves_the_tolerance_band_during_a_hold(tmp_path):
    """The fake's simulated tilt must sometimes drift outside its tolerance
    band during a hold, so `WORKOUT_UI_ENGINE=fake` rehearsal can show the
    amber/violation state the rule base produces — not just green. Pinned
    against the injected clock so it stays deterministic."""
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()
    clock.advance(4.0)  # past countdown_s=3, into the first hold
    assert engine.snapshot().routine.phase == "hold"

    saw_violation = False
    saw_in_target = False
    for _ in range(200):
        clock.advance(0.05)
        snap = engine.snapshot()
        if snap.routine.phase != "hold":
            break
        if snap.scoring.violations:
            saw_violation = True
        if snap.scoring.in_target:
            saw_in_target = True

    assert saw_violation, "fake wobble never left the tolerance band during a hold"
    assert saw_in_target, "fake wobble never re-entered the tolerance band either"


def test_events_are_emitted_exactly_once_across_repeated_snapshots(tmp_path):
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()

    # Advance in small increments across the countdown -> hold boundary
    # (countdown_s=3), re-snapshotting after every step so the same timeline
    # entries are re-scanned many times before and after the boundary.
    for _ in range(20):
        clock.advance(0.5)
        engine.snapshot()

    kinds = [e.kind for e in engine.events_since(0)]
    assert kinds.count(EventKind.SET_STARTED.value) == 1

    count_before = len(engine.events_since(0))
    for _ in range(5):
        engine.snapshot()
    count_after = len(engine.events_since(0))
    assert count_after == count_before


def test_pause_freezes_the_synthetic_routine_and_resume_shifts_t0(tmp_path):
    engine, clock = _engine(tmp_path)
    engine.start()
    engine.begin_routine()
    clock.advance(4.0)  # 3 s countdown -> into the first hold
    before = engine.snapshot()
    assert before.routine.phase == "hold"

    engine.pause()
    clock.advance(30.0)  # would normally finish the hold and switch sides
    paused = engine.snapshot()
    assert paused.routine.paused is True
    assert paused.routine.phase == "hold"
    assert paused.routine.hold_elapsed_s == before.routine.hold_elapsed_s

    engine.resume()
    resumed = engine.snapshot()
    assert resumed.routine.paused is False
    assert resumed.routine.phase == "hold"
    assert abs(resumed.routine.hold_elapsed_s - before.routine.hold_elapsed_s) < 1e-6
    clock.advance(1.0)
    assert engine.snapshot().routine.hold_elapsed_s > before.routine.hold_elapsed_s


def test_phone_mode_shows_pairing_then_a_fake_client():
    from engine.engine import EngineConfig
    from engine.fake import FakeEngine

    clock = {"t": 100.0}
    eng = FakeEngine(
        config=EngineConfig(source="phone"),
        clock=lambda: clock["t"],
        phone_connect_after_s=3.0,
    )
    eng.start()
    snap = eng.snapshot()
    assert snap.status == "loading"
    assert snap.camera.source == "phone" and snap.camera.connected is False
    assert snap.camera.pair_url.startswith("ws://") and snap.camera.jpeg is None
    cam_step = next(s for s in snap.loading if s.name == "camera")
    assert cam_step.status == "loading" and "waiting for phone" in cam_step.detail

    clock["t"] += 3.5
    snap = eng.snapshot()
    assert snap.status == "ready"
    assert snap.camera.connected and snap.camera.client == "Pixel 8 (fake)"
    assert snap.camera.link["uplink_fps"] == 30.0 and snap.camera.jpeg


def test_default_mode_is_unchanged_by_phone_support():
    from engine.fake import FakeEngine

    eng = FakeEngine()
    eng.start()
    snap = eng.snapshot()
    assert snap.status == "ready" and snap.camera.source == "fake"
    assert snap.camera.pair_url is None and snap.camera.connected
