from webui.components.scoring import budget_line, score_rows, tilt_gauge


def test_gauge_places_the_needle_at_the_measured_angle():
    fig = tilt_gauge(-31.2, -35.0, 10.0)
    assert fig.data[0].value == -31.2


def test_gauge_axis_spans_target_plus_minus_three_tolerances():
    fig = tilt_gauge(-31.2, -35.0, 10.0)
    assert fig.data[0].gauge.axis.range == (-65.0, -5.0)


def test_gauge_marks_the_in_target_band():
    steps = tilt_gauge(-31.2, -35.0, 10.0).data[0].gauge.steps
    in_band = [s for s in steps if s.range == (-45.0, -25.0)]
    assert len(in_band) == 1


def test_gauge_handles_a_nan_measurement():
    fig = tilt_gauge(float("nan"), -35.0, 10.0)
    assert fig.data[0].value == -35.0  # parks the needle on target
    assert fig.layout.annotations


def test_score_rows_are_thai_labelled_with_their_budgets():
    rows = score_rows({"duration": 42, "precision": 24, "stability": 18})
    assert rows == [
        ("ระยะเวลา", 42, 50),
        ("ความแม่นยำ", 24, 30),
        ("ความนิ่ง", 18, 20),
    ]


def test_score_rows_default_missing_components_to_zero():
    assert score_rows({}) == [
        ("ระยะเวลา", 0, 50),
        ("ความแม่นยำ", 0, 30),
        ("ความนิ่ง", 0, 20),
    ]


def test_budget_line_joins_the_three_components_on_one_line():
    line = budget_line({"duration": 42, "precision": 24, "stability": 18})
    assert line == "ระยะเวลา 42/50 · ความแม่นยำ 24/30 · ความนิ่ง 18/20"


def test_measurement_line_shows_the_detected_tilt_before_calibration():
    from engine.state import ScoringStage
    from webui.components.scoring import measurement_line

    line = measurement_line(
        ScoringStage(
            measured_deg=-31.2, raw_tilt_deg=-31.2, target_deg=-35.0, tolerance_deg=10.0
        )
    )
    assert "detected -31.2°" in line
    assert "vs neutral" not in line  # no baseline yet: detected == scored
    assert "target -35.0° ±10°" in line
    assert "baseline —" in line


def test_measurement_line_shows_raw_and_baseline_relative_tilt_after_calibration():
    from engine.state import ScoringStage
    from webui.components.scoring import measurement_line

    line = measurement_line(
        ScoringStage(
            measured_deg=-33.0,
            raw_tilt_deg=-29.5,
            target_deg=-35.0,
            tolerance_deg=10.0,
            baseline_tilt_deg=3.5,
        )
    )
    assert "detected -29.5°" in line
    assert "vs neutral -33.0°" in line
    assert "baseline +3.5°" in line


def test_measurement_line_reports_a_missing_measurement_as_a_dash():
    from engine.state import ScoringStage
    from webui.components.scoring import measurement_line

    assert "detected —" in measurement_line(ScoringStage(target_deg=-35.0))


def test_target_state_only_passes_or_fails_during_a_hold():
    from webui.components.scoring import target_state_line

    assert "🟢" in target_state_line(True, "hold")
    assert "🟠" in target_state_line(False, "hold")
    for phase in ("setup", "positioning", "countdown", "transition", "summary"):
        assert "⚪" in target_state_line(False, phase)
