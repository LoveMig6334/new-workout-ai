import json

from engine.events import STAGE_LLM, STAGE_ROUTINE, EventKind, PipelineEvent
from engine.session import SessionPaths
from engine.state import MetricSeries
from webui.logdata import event_rows, filter_rows, load_session, metrics_frame


def _ev(seq, kind, stage, message, elapsed=1.0):
    return PipelineEvent(
        seq=seq,
        ts=100.0 + elapsed,
        elapsed_s=elapsed,
        kind=kind,
        stage=stage,
        message=message,
        data={"x": seq},
    )


def _events():
    return [
        _ev(1, EventKind.SET_STARTED.value, STAGE_ROUTINE, "set 1 · left", 0.5),
        _ev(2, EventKind.LLM_RESULT.value, STAGE_LLM, "ดีมากค่ะ", 12.25),
    ]


def test_event_rows_expose_seq_time_stage_kind_message():
    rows = event_rows(_events())
    assert rows[0]["seq"] == 1
    assert rows[0]["stage"] == "routine"
    assert rows[1]["kind"] == "llm_result"
    assert rows[1]["time"] == "00:12"


def test_filter_by_stage():
    rows = filter_rows(event_rows(_events()), stages=["llm"], kinds=[], query="")
    assert [r["seq"] for r in rows] == [2]


def test_filter_by_kind():
    rows = filter_rows(
        event_rows(_events()), stages=[], kinds=["set_started"], query=""
    )
    assert [r["seq"] for r in rows] == [1]


def test_filter_by_free_text_is_case_insensitive():
    rows = filter_rows(event_rows(_events()), stages=[], kinds=[], query="SET 1")
    assert [r["seq"] for r in rows] == [1]


def test_empty_filters_return_everything():
    assert len(filter_rows(event_rows(_events()), [], [], "")) == 2


def test_metrics_frame_adds_the_tolerance_band_columns():
    series = MetricSeries()
    series.append(0.0, -30.0, -35.0, 10.0, True, 0, 60)
    frame = metrics_frame(series.rows())
    assert list(frame.columns) == [
        "t",
        "tilt_deg",
        "target_deg",
        "upper",
        "lower",
        "in_target",
        "set_index",
        "score",
    ]
    assert frame["upper"][0] == -25.0
    assert frame["lower"][0] == -45.0


def test_metrics_frame_on_no_rows_is_empty_but_typed():
    frame = metrics_frame([])
    assert frame.empty
    assert "tilt_deg" in frame.columns


def test_load_session_reads_a_finished_run_from_disk(tmp_path):
    session = SessionPaths.create(tmp_path, session_id="run1")
    session.events_path.write_text(
        json.dumps(
            {
                "seq": 1,
                "ts": 1.0,
                "elapsed_s": 1.0,
                "kind": "set_started",
                "stage": "routine",
                "message": "set 1",
                "data": {},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    session.metrics_path.write_text(
        "t,tilt_deg,target_deg,tolerance_deg,in_target,set_index,score\n"
        "0.0,-30.0,-35.0,10.0,True,0,60\n",
        encoding="utf-8",
    )
    session.write_manifest({"overall": 84})
    loaded = load_session(session)
    assert loaded["manifest"]["overall"] == 84
    assert loaded["events"][0]["kind"] == "set_started"
    assert loaded["metrics"]["upper"][0] == -25.0
    assert loaded["clips"] == ()


def test_load_session_tolerates_a_run_with_no_artifacts(tmp_path):
    session = SessionPaths.create(tmp_path, session_id="empty")
    loaded = load_session(session)
    assert loaded["events"] == []
    assert loaded["metrics"].empty
    assert loaded["manifest"] == {}
