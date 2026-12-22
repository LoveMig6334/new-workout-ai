"""The English coach: prompts, standard lines and the rules for LLM replies.

Mirrors the Thai coach (`coach_rules.py` + `prompt_th.py`): the rules pick the
content of a line, the LLM only rewords it, and `line_problem` rejects a reply
that says something else. Use it through `feedback.languages`.
"""

from __future__ import annotations

import re
from typing import Optional

from analysis.types import HoldAnalysis, LiveSnapshot, RuleViolation
from exercises.base import Exercise
from feedback.coach_rules import NEARLY_DONE_S, correction, summary_focus

LIVE_MAX_CHARS = 70  # ~4.5 s of speech
SUMMARY_MAX_CHARS = 170

SYSTEM_HOLD = (
    "You are a friendly, upbeat stretching coach speaking out loud to the user. "
    "Use short, simple, natural spoken English. "
    "Reply in English only, with 1-2 sentences, no Markdown, no emoji, no digits."
)

_FOREIGN = re.compile(r"[^A-Za-z\s.,!?'’\-–—:;]")
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
# A neck stretch is never hurried or forced.
_RUSHED = {"quickly", "fast", "faster", "hard", "harder", "immediately", "force",
           "push", "pull", "yank"}  # fmt: skip
_BACK_OFF = {"ease", "easing", "back", "less", "return", "raise", "lift", "reduce"}
_SHORT_WRONG = {"ease", "less", "reduce", "straight", "straighten", "upright",
                "center", "centre", "middle", "opposite"}  # fmt: skip
_OVER_WRONG = {"more", "further", "farther", "deeper", "opposite"}
_ON_TARGET_WRONG = _OVER_WRONG | _SHORT_WRONG | {"left", "right", "tilt", "tilting"}
_OVERPRAISE = {"nearly", "almost", "perfect", "perfectly", "excellent", "flawless"}
_OPPOSITE = {"left": "right", "right": "left"}

_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
         "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
         "sixteen", "seventeen", "eighteen", "nineteen")  # fmt: skip
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety")  # fmt: skip


def number_words(n: int) -> str:
    """0..100 in words, so the TTS never has to guess how to read digits."""
    if n >= 100:
        return "one hundred"
    n = max(0, n)
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")


def hint(violation: RuleViolation, exercise: Exercise) -> str:
    """The English counterpart of `violation.detail_th`, without a full stop."""
    for joint in exercise.target.joints:
        if joint.name == violation.name:
            if violation.direction == "over" and joint.over_detail_en:
                return joint.over_detail_en
            return joint.detail_en
    return ""


def praise(score: int) -> str:
    if score >= 85:
        return "You stayed on target almost the whole time."
    if score >= 65:
        return "You stayed on target most of the time."
    return "Well done for finishing every set."


def fallback_line(payload: LiveSnapshot | HoldAnalysis, exercise: Exercise) -> str:
    """The exact line that fits this moment, ready to speak."""
    prompt = exercise.prompt_en
    if isinstance(payload, LiveSnapshot):
        fix = correction(payload)
        if fix is not None:
            return f"{hint(fix, exercise)}."
        if payload.remaining_s is not None and payload.remaining_s <= NEARLY_DONE_S:
            return prompt.nearly_done_line
        return prompt.good_lines[payload.turn % len(prompt.good_lines)]
    focus = summary_focus(payload)
    if focus:
        text = hint(focus, exercise)
        advice = f"Next time, {text[:1].lower()}{text[1:]}."
    else:
        advice = "Let's stretch together again soon."
    score = number_words(payload.score)
    return f"You scored {score}. {praise(payload.score)} {advice}"


def build_prompt(payload: LiveSnapshot | HoldAnalysis, exercise: Exercise) -> str:
    draft = fallback_line(payload, exercise)
    if isinstance(payload, LiveSnapshot):
        return exercise.prompt_en.live.format(instruction=draft)
    note = (
        ""
        if payload.measurable
        else " Part of the session could not be measured, so the score is approximate."
    )
    return exercise.prompt_en.summary.format(draft=draft, measure_note=note)


def tidy_line(text: str) -> str:
    """One line of speech, unquoted, that ends with punctuation."""
    text = " ".join(text.split()).strip('"“”* ')
    return text if not text or text[-1] in ".!?" else f"{text.rstrip(',;:')}."


def line_problem(
    text: str, payload: LiveSnapshot | HoldAnalysis, exercise: Exercise
) -> Optional[str]:
    """Why `text` must not be spoken, or None when it is fine."""
    live = isinstance(payload, LiveSnapshot)
    if not text.strip():
        return "empty"
    limit = LIVE_MAX_CHARS if live else SUMMARY_MAX_CHARS
    if len(text) > limit:
        return f"too long: {len(text)} > {limit}"
    m = _FOREIGN.search(text)
    if m:
        return f"non-English text: {m.group()}"
    words = set(_WORD.findall(text.lower().replace("’", "'")))

    def found(bad: set[str]) -> str:
        return ", ".join(sorted(words & bad))

    rushed = _RUSHED if live else set()  # "your hard work" is fine in a summary
    if hit := found(rushed | set(exercise.prompt_en.forbidden_words)):
        return f"off-exercise: {hit}"
    if live:
        fix = correction(payload)
        if fix is None:
            hit = found(_ON_TARGET_WRONG)
            return f"correction while on target: {hit}" if hit else None
        side = exercise.target.side
        if fix.direction == "short" and side in _OPPOSITE and side not in words:
            return "correction without a side"
        if side in _OPPOSITE and _OPPOSITE[side] in words:
            return f"wrong side: {_OPPOSITE[side]}"
    else:
        if payload.score < 85 and (hit := found(_OVERPRAISE)):
            return f"overpraise: {hit}"
        fix = summary_focus(payload)
        if fix is None:
            return None
    if fix.direction == "over" and not words & _BACK_OFF:
        return "correction does not say to ease back"
    wrong = {"short": _SHORT_WRONG, "over": _OVER_WRONG}.get(fix.direction, set())
    hit = found(wrong)
    return f"contradicts '{fix.direction}': {hit}" if hit else None
