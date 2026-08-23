from engine.events import STAGE_VOICE, EventKind, PipelineEvent
from engine.timeline import (
    merge_timeline,
    plan_timeline,
    timeline_duration_s,
)
from routine import RoutineConfig


def test_plan_has_countdown_and_hold_per_set_plus_transitions_and_summary():
    entries = plan_timeline(RoutineConfig())
    kinds = [e.kind for e in entries]
    assert kinds == [
        "countdown",
        "hold",
        "transition",
        "countdown",
        "hold",
        "transition",
        "countdown",
        "hold",
        "transition",
        "countdown",
        "hold",
        "summary",
    ]


def test_offsets_accumulate_from_zero():
    entries = plan_timeline(RoutineConfig())
    by_key = {e.key: e for e in entries}
    assert by_key["set0_countdown"].offset_s == 0.0
    assert by_key["set0_hold"].offset_s == 3.0
    assert by_key["set0_transition"].offset_s == 28.0
    assert by_key["set1_countdown"].offset_s == 31.0
    assert by_key["summary"].offset_s == 121.0


def test_total_duration_matches_config():
    entries = plan_timeline(RoutineConfig())
    assert timeline_duration_s(entries) == 131.0


def test_sides_alternate_and_are_carried_on_hold_entries():
    holds = [e for e in plan_timeline(RoutineConfig()) if e.kind == "hold"]
    assert [h.side for h in holds] == ["left", "right", "left", "right"]


def test_shorter_config_shrinks_the_plan():
    cfg = RoutineConfig(hold_s=5.0, order=("left", "right"), countdown_s=1)
    entries = plan_timeline(cfg)
    assert [e.kind for e in entries] == [
        "countdown",
        "hold",
        "transition",
        "countdown",
        "hold",
        "summary",
    ]
    assert timeline_duration_s(entries) == 1 + 5 + 3 + 1 + 5 + cfg.summary_s


def test_merge_marks_done_active_and_pending():
    entries = plan_timeline(RoutineConfig())
    rows = merge_timeline(entries, [], t0=1000.0, now=1010.0)
    by_key = {r.entry.key: r for r in rows}
    assert by_key["set0_countdown"].status == "done"
    assert by_key["set0_hold"].status == "active"
    assert by_key["set1_hold"].status == "pending"


def test_active_row_reports_progress():
    entries = plan_timeline(RoutineConfig())
    rows = merge_timeline(entries, [], t0=0.0, now=3.0 + 12.5)
    hold = next(r for r in rows if r.entry.key == "set0_hold")
    assert hold.status == "active"
    assert abs(hold.progress - 0.5) < 1e-6


def test_markers_attach_to_the_segment_containing_them():
    entries = plan_timeline(RoutineConfig())
    ev = PipelineEvent(
        seq=1,
        ts=1010.0,
        elapsed_s=10.0,
        kind=EventKind.TTS_SPEAK.value,
        stage=STAGE_VOICE,
        message="เอียงคอเพิ่มอีกนิด",
        data={},
    )
    rows = merge_timeline(entries, [ev], t0=1000.0, now=1010.0)
    hold = next(r for r in rows if r.entry.key == "set0_hold")
    assert len(hold.markers) == 1
    assert hold.markers[0].offset_s == 10.0
    assert hold.markers[0].label == "เอียงคอเพิ่มอีกนิด"


def test_non_marker_events_are_ignored():
    entries = plan_timeline(RoutineConfig())
    ev = PipelineEvent(
        seq=1,
        ts=1010.0,
        elapsed_s=10.0,
        kind=EventKind.PHASE_CHANGE.value,
        stage="routine",
        message="hold",
        data={},
    )
    rows = merge_timeline(entries, [ev], t0=1000.0, now=1010.0)
    assert all(not r.markers for r in rows)
