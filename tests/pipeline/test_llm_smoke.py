import pytest

# Smoke tests for hold/live payloads against the real local-mtp endpoint
# (Qwen3.5-9B on port 8001). Skips when nothing is serving — `local-mtp 9b`
# to run them; never starts the server itself.


def _endpoint_up() -> bool:
    from feedback.llm import server_healthy

    return server_healthy(timeout=1.0)


@pytest.mark.skipif(not _endpoint_up(), reason="local-mtp endpoint not running")
def test_generate_accepts_hold_analysis():
    from analysis.types import HoldAnalysis
    from exercises.neck_stretch import NeckStretchLeft
    from feedback.llm import ThaiCoachLLM

    llm = ThaiCoachLLM(autostart=False)
    ex = NeckStretchLeft()
    a = HoldAnalysis(
        exercise_name=ex.name,
        score=88,
        components={"duration": 50, "precision": 25, "stability": 13},
        violations=[],
        in_target_ms=20_000,
        drift_count=1,
    )
    text = llm.generate(a, max_tokens=64, exercise=ex)
    assert text
    assert "<think>" not in text


@pytest.mark.skipif(not _endpoint_up(), reason="local-mtp endpoint not running")
def test_generate_accepts_live_snapshot():
    from analysis.types import HoldState, LiveSnapshot, RuleViolation
    from exercises.neck_stretch import NeckStretchLeft
    from feedback.llm import ThaiCoachLLM

    llm = ThaiCoachLLM(autostart=False)
    ex = NeckStretchLeft()
    snap = LiveSnapshot(
        exercise_name=ex.name,
        state=HoldState.HOLDING,
        progress_ratio=0.4,
        current_violations=[RuleViolation("head_lateral_tilt", 0.5, "เอียงคอเพิ่ม")],
    )
    text = llm.generate(snap, max_tokens=64, exercise=ex)
    assert text
