"""The English coach: same rules as the Thai one (test_coach_rules)."""

import pytest

from analysis.rules_hold import score_frame
from analysis.types import HoldAnalysis, HoldState, LiveSnapshot, RuleViolation
from exercises.neck_stretch import NeckStretchLeft, NeckStretchRight
from feedback.coach_en import number_words, tidy_line
from feedback.languages import (
    build_prompt,
    check_language,
    clean_reply,
    fallback_line,
    hint,
    system_prompt,
)

LEFT, RIGHT = NeckStretchLeft(), NeckStretchRight()


def _snap(ex, measured, remaining_s=18.0, turn=0, language="en"):
    ok, violations = score_frame(ex.target, {"head_lateral_tilt": measured})
    state = HoldState.HOLDING if ok else HoldState.DRIFTED
    return LiveSnapshot(ex.name, state, 0.3, violations, remaining_s, turn, language)


def _analysis(score, direction=None, language="en"):
    v = RuleViolation("head_lateral_tilt", 0.8, "ไทย", direction) if direction else None
    return HoldAnalysis("n", score, [v] if v else [], 0, 0, language=language)


def _problem(text, payload, ex=LEFT):
    return clean_reply(text, payload, ex)[1]


@pytest.mark.parametrize("ex,sign,side", [(LEFT, -1, "left"), (RIGHT, 1, "right")])
def test_the_line_follows_the_direction_of_the_error(ex, sign, side):
    assert side in fallback_line(_snap(ex, 15.0 * sign), ex)
    assert "back up" in fallback_line(_snap(ex, 50.0 * sign), ex)


@pytest.mark.parametrize("ex,sign", [(LEFT, -1), (RIGHT, 1)])
def test_every_fallback_line_and_prompt_is_english_and_passes_the_rules(ex, sign):
    payloads = [
        _snap(ex, m * sign, r, t)
        for m in (0, 15, 35, 50, 70)
        for r in (20, 4)
        for t in range(3)
    ] + [_analysis(s, d) for s in (0, 48, 74, 100) for d in (None, "short", "over")]
    for p in payloads:
        line = fallback_line(p, ex)
        assert clean_reply(line, p, ex) == (line, None)
        text = system_prompt(p) + build_prompt(p, ex)
        assert not any("\u0e00" <= c <= "\u0e7f" for c in text)


@pytest.mark.parametrize(
    "text",
    [
        "Bend your knees a little to the left.",
        "Bring your head back to the center.",
        "Tilt your head a little more to the right.",
        "Tilt your head to the left quickly.",
        "Tilt your head to the left, 40% done.",
        "เอียงศีรษะไปทางซ้ายอีกนิดนะคะ",
        "Tilt your head a little more to the left. " * 3,
        "",
    ],
)
def test_bad_lines_are_rejected_while_short_of_the_target(text):
    assert _problem(text, _snap(LEFT, -15))


def test_direction_and_on_target_rules():
    assert _problem("Tilt a little more to the left.", _snap(LEFT, -50))
    assert _problem("Gently ease your head back up.", _snap(LEFT, -50)) is None
    assert _problem("Tilt a little more to the left.", _snap(LEFT, -35))
    assert _problem("Lovely, keep holding it like that.", _snap(LEFT, -35)) is None


def test_summary_rules():
    assert _problem("You were on target almost the whole time.", _analysis(60))
    assert _problem("Great job on your hard work today!", _analysis(60)) is None
    assert "Next time" not in fallback_line(_analysis(95, "short"), LEFT)


def test_the_payload_language_picks_the_coach():
    assert fallback_line(_snap(LEFT, -15, language="th"), LEFT).endswith("นะคะ")
    v = RuleViolation("head_lateral_tilt", 0.5, "ผ่อนศีรษะกลับ", "over")
    assert hint(v, LEFT, "en") == "Bring your head back up a little"
    assert hint(v, LEFT, "th") == "ผ่อนศีรษะกลับ"
    with pytest.raises(ValueError):
        check_language("fr")


def test_number_words_and_tidy_line():
    assert [number_words(n) for n in (0, 13, 40, 74, 100)] == [
        "zero", "thirteen", "forty", "seventy-four", "one hundred",
    ]  # fmt: skip
    assert tidy_line('"Hold it\n there"') == "Hold it there."
