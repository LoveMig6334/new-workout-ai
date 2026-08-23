import pytest

from engine.events import STAGE_VOICE, EventKind, PipelineEvent
from engine.timeline import merge_timeline, plan_timeline, timeline_duration_s
from routine import RoutineConfig
from webui.components.timeline import marker_symbol, timeline_figure, upcoming

CFG = RoutineConfig(hold_s=10.0, order=("left", "right"), countdown_s=3)


def _rows(now=0.0, events=()):
    entries = plan_timeline(CFG)
    return merge_timeline(entries, events, t0=0.0, now=now), entries


def _n_bars(rows):
    # done/pending -> 1 bar, active -> filled + remainder
    return sum(2 if r.status == "active" else 1 for r in rows)


def test_figure_has_one_bar_per_segment_and_two_for_the_active_one():
    rows, entries = _rows(now=5.0)
    fig = timeline_figure(rows, timeline_duration_s(entries))
    assert sum(1 for r in rows if r.status == "active") == 1
    assert len(fig.data) == _n_bars(rows) == len(entries) + 1


def test_active_segment_bar_is_scaled_by_progress():
    rows, entries = _rows(now=5.0)
    active = next(r for r in rows if r.status == "active")
    fig = timeline_figure(rows, timeline_duration_s(entries))
    filled = next(t for t in fig.data if t.name == active.entry.key)
    remainder = next(t for t in fig.data if t.name == f"{active.entry.key}_remaining")
    expected = active.entry.duration_s * active.progress
    assert filled.x[0] == pytest.approx(expected)
    assert filled.base[0] == pytest.approx(active.entry.offset_s)
    assert remainder.base[0] == pytest.approx(active.entry.offset_s + expected)
    assert filled.x[0] + remainder.x[0] == pytest.approx(active.entry.duration_s)


def test_markers_add_a_single_scatter_trace():
    ev = PipelineEvent(
        seq=1,
        ts=6.0,
        elapsed_s=6.0,
        kind=EventKind.TTS_SPEAK.value,
        stage=STAGE_VOICE,
        message="ดีมาก",
        data={},
    )
    rows, entries = _rows(now=8.0, events=[ev])
    fig = timeline_figure(rows, timeline_duration_s(entries))
    assert len(fig.data) == _n_bars(rows) + 1
    assert fig.data[-1].mode == "markers"


def test_done_active_and_pending_segments_get_distinct_colors():
    rows, entries = _rows(now=5.0)
    fig = timeline_figure(rows, timeline_duration_s(entries))
    colors = {trace.marker.color for trace in fig.data}
    assert len(colors) >= 3


def test_x_axis_spans_the_whole_routine():
    rows, entries = _rows(now=0.0)
    total = timeline_duration_s(entries)
    fig = timeline_figure(rows, total)
    assert fig.layout.xaxis.range == (0, total)


def test_upcoming_returns_the_next_pending_rows_in_order():
    rows, _ = _rows(now=5.0)
    nxt = upcoming(rows, limit=2)
    assert [r.entry.key for r in nxt] == ["set0_transition", "set1_countdown"]


def test_upcoming_is_empty_at_the_end():
    rows, _ = _rows(now=10_000.0)
    assert upcoming(rows) == []


def test_marker_symbols_differ_per_event_kind():
    assert marker_symbol(EventKind.TTS_SPEAK.value) != marker_symbol(
        EventKind.DRIFT.value
    )
    assert marker_symbol("unknown_kind")  # never empty
