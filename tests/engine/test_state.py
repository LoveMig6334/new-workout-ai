import csv
import dataclasses

import pytest

from analysis.types import RuleViolation
from engine.state import (
    CameraStage,
    EngineSnapshot,
    LoadStep,
    MetricSeries,
    ScoringStage,
)


def test_empty_snapshot_is_idle_and_fully_populated():
    snap = EngineSnapshot.empty()
    assert snap.status == "idle"
    assert snap.camera.connected is False
    assert snap.pose.ok is False
    assert snap.scoring.in_target is False
    assert snap.llm.submits == 0
    assert snap.voice.clips == ()
    assert snap.routine.phase == "setup"


def test_snapshots_are_immutable():
    snap = EngineSnapshot.empty()
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.status = "running"  # type: ignore[misc]


def test_camera_stage_carries_jpeg_bytes_not_arrays():
    cam = CameraStage(source="webcam", connected=True, jpeg=b"\xff\xd8ff")
    assert isinstance(cam.jpeg, bytes)


def test_scoring_stage_holds_violations():
    s = ScoringStage(violations=(RuleViolation("head_lateral_tilt", 0.4, "เอียงคอเพิ่ม"),))
    assert s.violations[0].detail_th == "เอียงคอเพิ่ม"


def test_load_step_defaults_to_pending():
    assert LoadStep(name="pose2d").status == "pending"


def test_metric_series_appends_and_reports_rows():
    m = MetricSeries()
    m.append(0.0, -12.0, -35.0, 10.0, False, 0, 40)
    m.append(0.5, -34.0, -35.0, 10.0, True, 0, 55)
    assert len(m) == 2
    assert m.rows()[-1].in_target is True
    assert m.rows()[-1].tilt_deg == -34.0


def test_metric_series_is_bounded():
    m = MetricSeries(maxlen=3)
    for i in range(10):
        m.append(float(i), 0.0, -35.0, 10.0, False, 0, 0)
    assert len(m) == 3
    assert m.rows()[0].t == 7.0


def test_metric_series_writes_csv(tmp_path):
    m = MetricSeries()
    m.append(1.25, -34.0, -35.0, 10.0, True, 1, 72)
    path = tmp_path / "metrics.csv"
    m.to_csv(path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows[0]["tilt_deg"] == "-34.0"
    assert rows[0]["in_target"] == "True"
    assert rows[0]["set_index"] == "1"
