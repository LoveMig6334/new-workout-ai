"""Which language the coach speaks. The payload carries it (`payload.language`),
so one request is phrased, checked and spoken in one language even if the user
switches while the LLM is answering.
"""

from __future__ import annotations

from typing import Optional

from analysis.types import HoldAnalysis, LiveSnapshot, RuleViolation
from exercises.base import Exercise
from feedback import coach_en, coach_rules
from feedback.prompt_th import (
    SYSTEM_TH_HOLD,
    build_hold_summary_prompt,
    build_live_prompt,
    to_female_particles,
)

LANGUAGES = ("th", "en")
Payload = LiveSnapshot | HoldAnalysis


def check_language(code: str) -> str:
    if code not in LANGUAGES:
        raise ValueError(
            f"language must be one of {', '.join(LANGUAGES)}, got {code!r}"
        )
    return code


def system_prompt(payload: Payload) -> str:
    return coach_en.SYSTEM_HOLD if payload.language == "en" else SYSTEM_TH_HOLD


def build_prompt(payload: Payload, exercise: Exercise) -> str:
    if payload.language == "en":
        return coach_en.build_prompt(payload, exercise)
    if isinstance(payload, LiveSnapshot):
        return build_live_prompt(payload, exercise)
    return build_hold_summary_prompt(payload, exercise)


def fallback_line(payload: Payload, exercise: Exercise) -> str:
    rules = coach_en if payload.language == "en" else coach_rules
    return rules.fallback_line(payload, exercise)


def clean_reply(
    text: str, payload: Payload, exercise: Exercise
) -> tuple[str, Optional[str]]:
    """The LLM's reply made ready to speak, and why it must not be (or None)."""
    if payload.language == "en":
        text = coach_en.tidy_line(text)
        return text, coach_en.line_problem(text, payload, exercise)
    text = coach_rules.tidy_line(to_female_particles(text))
    return text, coach_rules.line_problem(text, payload, exercise)


def hint(violation: RuleViolation, exercise: Exercise, language: str) -> str:
    """The on-screen hint for a violation in the given language."""
    if language == "en":
        return coach_en.hint(violation, exercise) or violation.detail_th
    return violation.detail_th
