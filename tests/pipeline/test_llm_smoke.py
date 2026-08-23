from pathlib import Path
import pytest

QWEN_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "qwen3_5_4b_mxfp4"


# Smoke tests for hold/live payloads. Requires the Qwen weights.


@pytest.mark.skipif(not QWEN_DIR.exists(), reason="Qwen weights not downloaded")
def test_generate_accepts_hold_analysis():
    from analysis.types import HoldAnalysis
    from exercises.neck_stretch import NeckStretchLeft
    from feedback.llm import ThaiCoachLLM

    llm = ThaiCoachLLM()
    ex = NeckStretchLeft()
    a = HoldAnalysis(
        exercise_name=ex.name,
        score=88,
        components={"duration": 50, "precision": 25, "stability": 13},
        violations=[],
        in_target_ms=20_000,
        drift_count=1,
    )
    text = llm.generate(a, max_tokens=32, exercise=ex)
    assert text
