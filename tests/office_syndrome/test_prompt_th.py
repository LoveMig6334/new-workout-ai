import pytest

from analysis.types import HoldAnalysis, HoldState, LiveSnapshot, RuleViolation
from exercises.neck_stretch import NeckStretchLeft
from feedback.prompt_th import build_hold_summary_prompt, build_live_prompt


def test_build_live_prompt_uses_exercise_template():
    ex = NeckStretchLeft()
    snap = LiveSnapshot(
        exercise_name=ex.name,
        state=HoldState.HOLDING,
        progress_ratio=0.5,
        current_violations=[RuleViolation("head_lateral_tilt", 0.3, "เอียงเพิ่ม")],
    )
    text = build_live_prompt(snap, ex)
    assert ex.display_th in text
    assert "50%" in text
    assert "เอียงเพิ่ม" in text


def test_build_summary_prompt_uses_exercise_template():
    ex = NeckStretchLeft()
    analysis = HoldAnalysis(
        exercise_name=ex.name,
        score=82,
        components={"duration": 50, "precision": 22, "stability": 10},
        violations=[],
        in_target_ms=20_000,
        drift_count=1,
    )
    text = build_hold_summary_prompt(analysis, ex)
    assert ex.display_th in text
    assert "82" in text
    assert "50/50" in text


def test_build_live_prompt_handles_no_violations():
    ex = NeckStretchLeft()
    snap = LiveSnapshot(ex.name, HoldState.HOLDING, 0.1, [])
    text = build_live_prompt(snap, ex)
    assert text  # renders without KeyError or empty-list crash


# ── female coach voice: polite particles must be ค่ะ/คะ, never ครับ ─────────────


def test_system_prompt_sets_a_female_coach_who_ends_with_ka():
    from feedback.prompt_th import SYSTEM_TH_HOLD

    assert "ผู้หญิง" in SYSTEM_TH_HOLD
    assert "ค่ะ" in SYSTEM_TH_HOLD and "นะคะ" in SYSTEM_TH_HOLD
    assert "ห้ามใช้คำว่าครับ" in SYSTEM_TH_HOLD


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ดึงศีรษะกลับมาให้ตรงครับ", "ดึงศีรษะกลับมาให้ตรงค่ะ"),
        ("ค้างไว้อีกนิดนะครับ", "ค้างไว้อีกนิดนะคะ"),
        ("รู้สึกตึงไหมครับ", "รู้สึกตึงไหมคะ"),
        ("พร้อมหรือยังครับ", "พร้อมหรือยังคะ"),
        ("เจ็บหรือเปล่าครับ", "เจ็บหรือเปล่าคะ"),
        ("ดีมากครับผม เก่งมากครับ!", "ดีมากค่ะ เก่งมากค่ะ!"),
        ("ทำได้ดีครับ, ต่อไปเอียงขวานะครับ", "ทำได้ดีค่ะ, ต่อไปเอียงขวานะคะ"),
        ("หายใจเข้าลึก ๆ ค่ะ", "หายใจเข้าลึก ๆ ค่ะ"),  # already right: untouched
        ("ระวังผมบังหน้านะคะ", "ระวังผมบังหน้านะคะ"),  # ผม = hair here: never touched
        ("", ""),
    ],
)
def test_male_particles_become_female(text, expected):
    from feedback.prompt_th import to_female_particles

    assert to_female_particles(text) == expected
