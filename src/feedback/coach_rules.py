"""What the coach is allowed to say. Pure text rules, no model, no I/O.

The rules decide the *content* of every line from the measured angle; the LLM
only rephrases it. Recorded runs showed why: with a free-form prompt the 9B
model told people doing a neck stretch to bend their knees or pull their arms
back, and told them to straighten up when they had not tilted far enough.
`line_problem` rejects such replies and `fallback_line` is the safe line spoken
instead.
"""

from __future__ import annotations

import re
from typing import Optional

from analysis.types import HoldAnalysis, HoldState, LiveSnapshot, RuleViolation
from exercises.base import Exercise

LIVE_MAX_CHARS = 60  # ~4 s of speech
SUMMARY_MAX_CHARS = 130
NEARLY_DONE_S = 9.0
# At or above this score a momentary slip isn't worth correcting in the summary.
CLEAN_SCORE = 90

# Digits too: scores are spoken as words (`thai_number`), and the model likes to
# read out percentages nobody asked for.
_FOREIGN = re.compile(r"[^\u0E01-\u0E4E\s.,!?()\-–—\"'“”…:;]")
_PARTICLES = ("ค่ะ", "คะ")
_DOUBLE_PARTICLE = re.compile(r"(นะคะ|ค่ะ)(?:\s*(?:นะคะ|ค่ะ))+")
_RUSHED = ("ทันที", "แรง ๆ", "แรงๆ", "ให้สุด")  # a neck stretch is never hurried
_SIDE_TH = {"left": "ซ้าย", "right": "ขวา"}
_OPPOSITE = {"left": "ขวา", "right": "ซ้าย"}


def correction(snapshot: LiveSnapshot) -> Optional[RuleViolation]:
    """The one thing to fix now, or None while the pose is on target."""
    if snapshot.state is HoldState.HOLDING or not snapshot.current_violations:
        return None
    return max(snapshot.current_violations, key=lambda v: v.severity)


def live_instruction(snapshot: LiveSnapshot, exercise: Exercise) -> str:
    """The exact line that fits this moment (already polite, ready to speak)."""
    fix = correction(snapshot)
    if fix is not None:
        return f"{fix.detail_th}นะคะ"
    prompt = exercise.prompt
    if snapshot.remaining_s is not None and snapshot.remaining_s <= NEARLY_DONE_S:
        return prompt.nearly_done_line
    return prompt.good_lines[snapshot.turn % len(prompt.good_lines)]


def summary_focus(analysis: HoldAnalysis) -> Optional[RuleViolation]:
    if analysis.score >= CLEAN_SCORE or not analysis.violations:
        return None
    return max(analysis.violations, key=lambda v: v.severity)


_DIGITS = ("ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า")


def thai_number(n: int) -> str:
    """0..100 in words, so the TTS never has to guess how to read digits."""
    if n >= 100:
        return "หนึ่งร้อย"
    tens, ones = divmod(max(0, n), 10)
    if tens == 0:
        return _DIGITS[ones]
    head = {1: "", 2: "ยี่"}.get(tens, _DIGITS[tens])
    return f"{head}สิบ" + {0: "", 1: "เอ็ด"}.get(ones, _DIGITS[ones])


def praise(score: int) -> str:
    if score >= 85:
        return "ค้างท่าได้ตรงเป้าเกือบตลอด"
    if score >= 65:
        return "ค้างท่าได้ตรงเป้าเป็นส่วนใหญ่"
    return "ตั้งใจทำจนครบ"


def fallback_line(payload: LiveSnapshot | HoldAnalysis, exercise: Exercise) -> str:
    if isinstance(payload, LiveSnapshot):
        return live_instruction(payload, exercise)
    focus = summary_focus(payload)
    advice = f"ครั้งหน้า{focus.detail_th}" if focus else "ไว้มายืดด้วยกันอีก"
    score = thai_number(payload.score)
    return f"ได้{score}คะแนนค่ะ {praise(payload.score)}เลย {advice}นะคะ"


def _direction_problem(text: str, direction: str, side: Optional[str]) -> Optional[str]:
    if direction == "short":
        wrong = ("กลาง", "ตั้งตรง", "ตรงมากขึ้น", "กลับ", "ลด", "มากเกินไป", "น้อยลง")
    elif direction == "over":
        wrong = ("เพิ่ม", "มากขึ้น")
    else:
        return None
    for w in wrong:
        if w in text:
            return f"contradicts '{direction}': {w}"
    if side in _OPPOSITE and _OPPOSITE[side] in text:
        return f"wrong side: {_OPPOSITE[side]}"
    return None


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
        return f"non-Thai text: {m.group()}"
    for w in _RUSHED + exercise.prompt.forbidden_words:
        if w in text:
            return f"off-exercise: {w}"
    if not live:
        if payload.score < 85:
            for w in ("เกือบ", "สมบูรณ์"):  # the model inflates middling scores
                if w in text:
                    return f"overpraise: {w}"
        focus = summary_focus(payload)
        # The session covers both sides, so only the correction itself is checked.
        return _direction_problem(text, focus.direction, None) if focus else None
    fix = correction(payload)
    side = exercise.target.side
    if fix is None:
        for w in ("ซ้าย", "ขวา", "กลาง", "เอียง", "ลด", "เพิ่ม", "มากขึ้น"):
            if w in text:
                return f"correction while on target: {w}"
        return None
    if fix.direction == "short" and side in _SIDE_TH and _SIDE_TH[side] not in text:
        return "correction without a side"
    if fix.direction == "over" and not any(
        w in text for w in ("ผ่อน", "กลับ", "ลด", "น้อยลง")
    ):
        return "correction does not say to ease back"
    return _direction_problem(text, fix.direction, side)


def tidy_line(text: str) -> str:
    """One line of speech that ends politely, exactly once."""
    text = _DOUBLE_PARTICLE.sub(r"\1", " ".join(text.split()))
    text = text.replace("นะนะคะ", "นะคะ")
    bare = text.rstrip(" .!…")
    return text if not bare or bare.endswith(_PARTICLES) else f"{bare}นะคะ"
