"""What the coach may say: direction, side, body part and length rules. Several
rejected lines are verbatim from recorded runs (runs/2026-11..12)."""

import pytest

from analysis.rules_hold import HoldAccumulator, score_frame, score_hold
from analysis.types import HoldAnalysis, HoldState, LiveSnapshot
from exercises.neck_stretch import NeckStretchLeft, NeckStretchRight
from feedback.coach_rules import (
    LIVE_MAX_CHARS,
    SUMMARY_MAX_CHARS,
    fallback_line,
    line_problem,
    live_instruction,
    thai_number,
    tidy_line,
)

LEFT, RIGHT = NeckStretchLeft(), NeckStretchRight()


def _snap(ex, measured, remaining_s=18.0, turn=0):
    ok, violations = score_frame(ex.target, {"head_lateral_tilt": measured})
    state = HoldState.HOLDING if ok else HoldState.DRIFTED
    return LiveSnapshot(ex.name, state, 0.3, violations, remaining_s, turn)


def _analysis(score, off_deg=None, ex=LEFT):
    acc = HoldAccumulator()
    directions, sev = {}, {}
    if off_deg is not None:
        _, (v,) = score_frame(ex.target, {"head_lateral_tilt": off_deg})
        directions, sev = {v.name: v.direction}, {v.name: v.severity}
    a = score_hold(ex.name, ex.target, acc, 0, 0, sev, directions)
    return HoldAnalysis(a.exercise_name, score, a.violations, 0, 0)


@pytest.mark.parametrize("ex,sign,side", [(LEFT, -1, "ซ้าย"), (RIGHT, 1, "ขวา")])
def test_the_hint_follows_the_direction_of_the_error(ex, sign, side):
    short = live_instruction(_snap(ex, 15.0 * sign), ex)
    over = live_instruction(_snap(ex, 50.0 * sign), ex)
    assert side in short and "อีกนิด" in short
    assert "ผ่อนศีรษะกลับ" in over and "อีกนิด" not in over


def test_on_target_lines_rotate_and_announce_the_end():
    lines = [live_instruction(_snap(LEFT, -35, turn=t), LEFT) for t in range(3)]
    assert len(set(lines)) == 3
    assert "อีกนิดเดียว" in live_instruction(_snap(LEFT, -35, remaining_s=5), LEFT)


@pytest.mark.parametrize(
    "text",
    [
        "ดึงเข่าขวาเข้าหาอกให้ลึกขึ้นอีกนิดค่ะ",
        "กรุณากลับศีรษะมาให้อยู่ในแนวกลางค่ะ",  # not far enough, told to go back
        "ลองเอียงศีรษะไปทางขวาอีกนิดนะคะ",  # wrong side
        "请把您的头保持中立",
        "เอียงซ้ายอีกนิดค่ะ ตอนนี้ 40% แล้ว",
        "อย่าลืมดึง подборค กลับเข้ามาค่ะ",
        "ค่อย ๆ เอียงศีรษะไปทางซ้ายอีกนิดนะคะ" * 2,
        "เอียงศีรษะไปทางซ้ายทันทีนะคะ",
        "",
    ],
)
def test_bad_lines_are_rejected_while_short_of_the_target(text):
    assert line_problem(text, _snap(LEFT, -15), LEFT)


def test_more_tilt_is_rejected_when_already_past_the_target():
    snap = _snap(LEFT, -50)
    assert line_problem("เอียงศีรษะไปทางซ้ายอีกนิดนะคะ", snap, LEFT)
    assert line_problem("ผ่อนศีรษะกลับมาเล็กน้อยนะคะ", snap, LEFT) is None


def test_corrections_are_rejected_while_on_target():
    snap = _snap(LEFT, -35)
    assert line_problem("เอียงศีรษะอีกนิดเดียวนะคะ", snap, LEFT)
    assert line_problem("ดีมากค่ะ ค้างไว้แบบนี้นะคะ", snap, LEFT) is None


@pytest.mark.parametrize("ex,sign", [(LEFT, -1), (RIGHT, 1)])
def test_every_fallback_line_passes_its_own_rules(ex, sign):
    payloads = [
        _snap(ex, m * sign, r, t)
        for m in (0, 15, 35, 50, 70)
        for r in (20, 4)
        for t in range(3)
    ]
    payloads += [
        _analysis(s, off and off * sign, ex)
        for s in (0, 48, 74, 100)
        for off in (None, 10, 55)
    ]
    for p in payloads:
        line = fallback_line(p, ex)
        assert line_problem(line, p, ex) is None, line
        limit = LIVE_MAX_CHARS if isinstance(p, LiveSnapshot) else SUMMARY_MAX_CHARS
        assert len(line) <= limit


def test_a_high_score_is_not_followed_by_a_correction():
    assert "เอียง" not in fallback_line(_analysis(95, -10), LEFT)
    assert "ทางซ้ายอีกนิด" in fallback_line(_analysis(74, -10), LEFT)


def test_the_summary_does_not_overpraise_a_middling_score():
    text = "คุณค้างท่าได้ตรงเป้าเกือบตลอดเลยค่ะ"
    assert line_problem(text, _analysis(74, -10), LEFT)
    assert line_problem(text, _analysis(95), LEFT) is None


def test_tidy_line_and_thai_numbers():
    assert tidy_line("ผ่อนไหล่นะคะ ค่ะ") == "ผ่อนไหล่นะคะ"
    assert tidy_line("ค้างไว้\nอีกนิด.") == "ค้างไว้ อีกนิดนะคะ"
    assert [thai_number(n) for n in (0, 10, 11, 21, 74, 100)] == [
        "ศูนย์", "สิบ", "สิบเอ็ด", "ยี่สิบเอ็ด", "เจ็ดสิบสี่", "หนึ่งร้อย",
    ]  # fmt: skip
